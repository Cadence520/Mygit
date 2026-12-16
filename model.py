"""A 股正常公司未来 12 个月转入 ST 或 *ST。固定论文配置，先排名再评价。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

CODE, FY, DATE = "证券代码", "会计年度", "预测日"
Y, AUDIT = "y_正常进入ST_AB_AD", "审计意见异常(0/1)"
TURN = ["应收账款周转率", "存货周转率"]
FEATURES = [
    "ROA", "EBITDA(元)", "营业毛利率", "总资产增长率", "营业收入增长率",
    "可持续增长率", "流动比率", "速动比率", "现金比率", "经营现金流/流动负债",
    "资产负债率", "全部现金回收率", *TURN, "总资产周转率", "董事会人数",
    "独董占比", "第一大股东持股", AUDIT,
]
EXEMPT = {"EBITDA(元)", "董事会人数", "独董占比", "第一大股东持股", AUDIT}
STAGES = {"train": [2020, 2021], "validation": [2022], "holdout": [2023],
          "fy2024_input": [2024]}


def read(path):
    df = pd.read_csv(path, dtype={CODE: str}, float_precision="round_trip")
    if not df[CODE].str.fullmatch(r"[0-9]{6}").fillna(False).all():
        raise ValueError(f"{path} 需要六位证券代码")
    return df


def label_events(panel, events):
    """输入正常起点、成熟标记和完整状态变动流水。代码 AB 与 AD 表示目标转入。"""
    events["变动日"] = pd.to_datetime(events["变动日"], errors="raise")
    if events[["变动日", "变动代码"]].isna().any().any():
        raise ValueError("状态流水不完整")
    start = pd.to_datetime(panel[DATE])
    if start.isna().any() or not panel["窗口已成熟"].isin([0, 1]).all():
        raise ValueError("请核准预测日与成熟标记")
    joined = panel[[CODE]].assign(start=start, end=start + pd.DateOffset(years=1),
                                   row=panel.index).merge(events[[CODE, "变动日", "变动代码"]], on=CODE)
    inside = joined[(joined["变动日"] > joined.start) & (joined["变动日"] <= joined.end)]
    target = inside.loc[inside["变动代码"].isin(["AB", "AD"]), "row"]
    y = pd.Series(np.nan, index=panel.index)
    mature = panel["窗口已成熟"].eq(1)
    y.loc[mature & ~panel.index.isin(inside.row)] = 0
    y.loc[mature & panel.index.isin(target)] = 1
    return y


def inputs(root):
    if (root / "panel.csv").exists():
        df = read(root / "panel.csv")
        df = df.loc[df["预测日正常资格"].eq(1)].copy()
        df[Y] = label_events(df, read(root / "events.csv"))
        parts = {s: df[df[FY].isin(years)] for s, years in STAGES.items()}
    else:
        parts = {s: read(root / f"{s}.csv") for s in STAGES
                 if s != "fy2024_input" or (root / f"{s}.csv").exists()}
    for s, part in parts.items():
        if part.empty and s == "fy2024_input":
            continue
        if set(part[FY]) != set(STAGES[s]) or part.duplicated([CODE, FY]).any():
            raise ValueError(f"{s} 年份或公司年度主键有误")
        expected = (part[FY] + 1).astype(str) + "-06-30"
        if not part[DATE].eq(expected).all():
            raise ValueError("预测日必须为次年 6 月 30 日")
        if "预测日正常资格" in part and not part["预测日正常资格"].eq(1).all():
            raise ValueError("建模文件仅接受正常起点")
        if not part[Y].dropna().isin([0, 1]).all():
            raise ValueError("标签仅允许 0、1 和空值")
        if not part[AUDIT].isin([0, 1]).all() or (part[TURN] < 0).any().any():
            raise ValueError("审计意见缺失或编码异常，或存在负周转率")
        if np.isinf(part[FEATURES].to_numpy(float)).any():
            raise ValueError("指标中存在无穷值")
    parts["train"] = parts["train"].dropna(subset=[Y])
    return {s: part for s, part in parts.items() if not part.empty}


def preprocess(train, parts):
    """只从真实训练行估计变换参数，保留训练集部分缺失列的标志。"""
    matrices = {s: [] for s in parts}
    flags = {s: [] for s in parts}
    params = []
    for name in FEATURES:
        ref = train[name].dropna().to_numpy(float)
        if not len(ref):
            raise ValueError(f"训练列 {name} 全空")
        lo, hi = (-np.inf, np.inf) if name in EXEMPT else np.quantile(ref, [.01, .99])

        def convert(frame):
            a = np.clip(frame[name].to_numpy(float), lo, hi)
            if name == "EBITDA(元)":
                return np.sign(a) * np.log1p(abs(a) / 1e8)
            return np.log1p(a) if name in TURN else a

        raw = convert(train)
        median = np.nanmedian(raw)
        filled = np.where(np.isnan(raw), median, raw)
        mean, sd = filled.mean(), filled.std()
        if not sd:
            raise ValueError(f"训练列 {name} 为常数，无法复现固定配置")
        params.append(dict(feature=name, low=lo, high=hi, median=median, mean=mean,
                           std=sd, missing_flag=np.isnan(raw).any()))
        for s, frame in parts.items():
            a = convert(frame)
            matrices[s].append((np.where(np.isnan(a), median, a) - mean) / sd)
            if np.isnan(raw).any():
                flags[s].append(np.isnan(a).astype(float))
    return {s: np.column_stack(matrices[s] + flags[s]) for s in parts}, pd.DataFrame(params)


def fit(train, x):
    y = train[Y].to_numpy(int)
    if set(y) != {0, 1}:
        raise ValueError("训练标签须含两类")
    n0, n1 = np.bincount(y)
    if n1 < 4 or int(.1 * n0) <= n1:
        raise ValueError("论文采样要求正例至少 4 个，且少于负例数的 10%（向下取整）")
    weights = {0: len(y) / (1.5 * n0), 1: .5 * len(y) / (1.5 * n1)}
    kernel = dict(C=.1, gamma=.1 / 19, kernel="rbf")
    main = SVC(**kernel, class_weight=weights).fit(x, y)

    # 采样时让二元审计意见按类别生成，采样后沿用原训练均值和标准差。
    j = FEATURES.index(AUDIT)
    a = train[AUDIT].to_numpy(float)
    mixed = x.copy()
    mixed[:, j] = a
    sampler = SMOTENC(categorical_features=[j, *range(len(FEATURES), x.shape[1])],
                      sampling_strategy=.1, k_neighbors=3, random_state=20261022)
    xs, ys = sampler.fit_resample(mixed, y)
    if not np.isin(xs[:, j], [0, 1]).all():
        raise ValueError("审计标记出现非法插值")
    xs[:, j] = (xs[:, j] - a.mean()) / a.std()
    sampled = SVC(**kernel).fit(xs, ys)
    linear = LogisticRegression(C=.1, solver="lbfgs", class_weight="balanced",
                                max_iter=10000, l1_ratio=0).fit(x, y)
    return {"M3": main, "SMOTENC_RBF": sampled, "Balanced_LR": linear}


def ranks(scores, codes):
    order = np.lexsort((codes, -scores))
    rank = np.empty(len(scores), int)
    rank[order] = np.arange(1, len(scores) + 1)
    return rank


def metrics(y, scores, rank, pct):
    k = (len(y) * pct + 99) // 100
    known, chosen = np.isfinite(y), rank <= k
    tp, fp = (int(np.sum(chosen & (y == v))) for v in [1, 0])
    fn, tn = int(sum(y == 1)) - tp, int(sum(y == 0)) - fp
    auc = roc_auc_score(y[known], scores[known]) if (tp + fn) * (tn + fp) else np.nan
    return dict(budget_pct=pct, N=len(y), known=known.sum(), K=k, TP=tp, FP=fp,
                FN=fn, TN=tn, unknown_in_list=k-tp-fp, hit=tp/k,
                recall=tp/(tp+fn) if tp+fn else np.nan,
                accuracy=(tp+tn)/known.sum() if known.any() else np.nan, AUC=auc,
                F3=10*tp/(10*tp+9*fn+fp) if tp+fn+fp else np.nan)


def paired_intervals(y, ranks_by_model):
    """固定训练结果，每轮共享抽样公司。重复副本以其原排名保持并列次序。"""
    rng = np.random.default_rng(20261024)
    n = len(y)
    k = (5*n + 99)//100
    draws = np.empty((2000, len(ranks_by_model)), int)
    for b in range(len(draws)):
        idx = rng.integers(0, n, size=n)
        for j, rank in enumerate(ranks_by_model.values()):
            chosen = idx[np.argpartition(rank[idx], k-1)[:k]]
            draws[b, j] = (y[chosen] == 1).sum()
    rows = []
    for j, name in enumerate(ranks_by_model):
        values = draws[:, 0] - draws[:, j] if j else draws[:, 0]
        lo, hi = np.quantile(values, [.025, .975])
        rows.append(dict(estimate="M3 - " + name if j else "M3", low=lo, high=hi))
    return pd.DataFrame(rows)


def run(root, out):
    parts = inputs(root)
    train = parts["train"]
    matrices, params = preprocess(train, parts)
    models = fit(train, matrices["train"])
    out.mkdir(parents=True, exist_ok=True)
    params.to_csv(out / "preprocessing.csv", index=False)
    rows = []
    for stage, df in parts.items():
        if stage == "train":
            continue
        y, codes = df[Y].to_numpy(float), df[CODE].to_numpy(str)
        ranking = {}
        pred = df[[CODE, FY, DATE, Y]].copy()
        for name, model in models.items():
            if stage == "fy2024_input" and name != "M3":
                continue
            scores = model.decision_function(matrices[stage])
            rank = ranks(scores, codes)
            ranking[name] = rank
            pred[name], pred[name + "_rank"] = scores, rank
            budgets = [4, 5, 6, 10] if (stage, name) == ("holdout", "M3") else [5]
            for pct in budgets:
                rows.append(dict(stage=stage, model=name, **metrics(y, scores, rank, pct)))
        pred.sort_values("M3_rank").to_csv(out / f"{stage}_scores.csv", index=False)
        if stage == "holdout":
            paired_intervals(y, ranking).to_csv(out / "paired_tp.csv", index=False)
    results = pd.DataFrame(rows)
    results.to_csv(out / "metrics.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)
