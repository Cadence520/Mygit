"""首达结构信用风险模型。A 股日频市值、负债及利率，估计一年漂移和未来一年触线概率。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import exp, expm1, log, pi, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr, ndtr, roots_laguerre, roots_legendre

CODE, DATE = "证券代码", "交易日期"
METHODS = ("NMLE", "CMLE", "DebCMLE")


def read_tables(root):
    fin = pd.read_excel(root / "FS_Combas.xlsx", dtype={CODE: str})
    trade = pd.read_excel(root / "TRD_Dalyr.xlsx", dtype={CODE: str})
    rf = pd.read_excel(root / "无风险利率.xlsx")
    for frame in [fin, trade]:
        frame[CODE] = frame[CODE].str.strip().str.zfill(6)
        if not frame[CODE].str.fullmatch("[0-9]{6}").fillna(False).all():
            raise ValueError("无效证券代码")
    fin = fin.loc[fin["报表类型"].eq("A")].copy()
    fin["end"] = pd.to_datetime(fin["统计截止日期"])
    short = pd.to_numeric(fin["流动负债合计"])
    long = pd.to_numeric(fin["非流动负债合计"])
    fin["D"] = short.fillna(0) + .5 * long.fillna(0)
    fin = fin.loc[fin.D > 0].sort_values("end")
    trade[DATE] = pd.to_datetime(trade[DATE])
    trade["S"] = pd.to_numeric(trade["日个股流通市值"]) * 1000
    trade = trade.loc[trade.S > 0].sort_values(DATE)
    if trade.duplicated([CODE, DATE]).any() or fin.duplicated([CODE, "end"]).any():
        raise ValueError("同一代码和日期有重复记录")
    rf["day"] = pd.to_datetime(rf["统计日期"])
    rf = rf.dropna(subset=["day", "月度化无风险利率(%)"]).sort_values("day")
    rf["r"] = 12 * np.log1p(rf["月度化无风险利率(%)"] / 100)
    rates = rf.groupby(rf.day.dt.to_period("M")).r.last()
    if not np.isfinite(rates).all():
        raise ValueError("月度利率超界")
    return fin, trade, rates


def windows(fin, trade, rates, start, end, company=None):
    sample = trade[trade[DATE].between(start, end)]
    ends = sample.groupby(sample[DATE].dt.to_period("M"))[DATE].max()
    debts = {c: g.set_index("end").D for c, g in fin.groupby(CODE)}
    active = set(sample[CODE])
    for code, days in trade.groupby(CODE):
        if code not in active or (company and code != company):
            continue
        equity = days.set_index(DATE).S
        for month, date in ends.items():
            series = equity.loc[date - pd.DateOffset(years=1):date]
            debt = debts[code].asof(date) if code in debts else np.nan
            r = rates.get(month, np.nan)
            reason = ""
            if len(series) < 200:
                reason = "不足200日"
            elif not np.isfinite(debt) or not np.isfinite(r):
                reason = "负债或利率缺失"
            elif series.min() < .5 * debt:
                reason = "最低流通市值不足半数债务"
            yield {CODE: code, "month": str(month), "days": len(series),
                   "D": debt, "r": r, "status": reason}, (
                       None if reason else series.to_numpy(float))


def equity_value(a, sigma, r, t):
    """式 4.1，按 D 归一化，L=D。仅用于 t>0，两个镜像项指数相差 2。"""
    v = sigma * np.sqrt(t)
    eta2 = 1 + 2 * r / sigma**2
    z = np.log(a)
    d = (r + .5 * sigma**2) * t
    b, c = (z + d) / v, (-z + d) / v
    discount = np.exp(-r*t)
    return (a * ndtr(b) - discount * ndtr(b-v)
            - a * np.exp(-eta2*z) * ndtr(c)
            + discount * np.exp((2-eta2)*z) * ndtr(c-v))


def invert_assets(s, debt, r):
    """按交易序号等分一年。向量化二分同时求各日根，到期直接使用 S+D。"""
    s = s / debt
    sigma = np.diff(np.log(s)).std() * sqrt(252)
    t = np.linspace(1, 0, len(s))[:-1]
    for step in range(1, 101):
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("波动率无效")
        lo, hi = np.ones_like(t), 2 + 2 * s[:-1]
        if np.any(equity_value(hi, sigma, r, t) < s[:-1]):
            raise ValueError("资产求根上界不足")
        for _ in range(39):
            mid = (lo + hi) * .5
            below = equity_value(mid, sigma, r, t) < s[:-1]
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        a = np.append((lo + hi) * .5, 1 + s[-1])
        err = np.max(abs(equity_value(a[:-1], sigma, r, t) / s[:-1] - 1))
        if not np.isfinite(err) or err > 1e-7 or np.any(a <= 1):
            raise ValueError("定价残差超限或触线")
        updated = np.diff(np.log(a)).std() * sqrt(252)
        if abs(updated - sigma) < 1e-4:
            return a[0] * debt, a[-1] * debt, updated, step
        sigma = updated
    raise ValueError("迭代不收敛")


# 标准化 x=log(A0/D)/σ, h=ν/σ, y=x+h。y 是无条件终点均值。
NODES, WEIGHTS = roots_legendre(144)
LAG, LW = roots_laguerre(24)


def log_survival(x, h):
    y = x + h
    if y < 0:
        q = log(erfcx((x-h)/sqrt(2))) - log(erfcx(-y/sqrt(2)))
    else:
        q = -2*x*h + log_ndtr(h-x) - log_ndtr(y)
    return log_ndtr(y) + log(-expm1(q))


def mean_end(x, y):
    """幸存条件下的终点均值。极左尾用换元 t=-y*z 避免两个大数相消。"""
    if y < -9:
        z = LAG / (-y)
        weights = LW * np.exp(-.5*z*z) * -np.expm1(-2*x*z)
        return (weights @ z) / weights.sum()
    h = y - x
    q = -2*x*h + log_ndtr(h-x) - log_ndtr(y)
    return y + 2*x * exp(q) / (-expm1(q))


def cmle(x, z):
    # 给定标准化幸存终点，求对数漂移 h，不限于固定的 [-3,3]。
    return brentq(lambda y: mean_end(x, y) - z, -max(3/z, 1), z + 1) - x


def inverse_table(x):
    """论文算法 1。单个公司月只构造一次条件均值的单调逆，用于重复积分。"""
    from scipy.interpolate import PchipInterpolator
    y = np.r_[-np.geomspace(1e7, 9, 2304)[:-1], np.linspace(-9, 12, 3001),
              np.geomspace(12.01, 1e6, 1600)]
    tail = y < -9
    z = LAG[None, :] / (-y[tail, None])
    w = LW * np.exp(-.5*z*z) * -np.expm1(-2*x*z)
    left = (w*z).sum(axis=1) / w.sum(axis=1)
    center = y[~tail]
    q = -2*x*(center-x) + log_ndtr(center-2*x) - log_ndtr(center)
    right = center + 2*x * np.exp(q) / (-np.expm1(q))
    return PchipInterpolator(np.r_[left, right], y-x, extrapolate=False)


def expected_cmle(x, h, inv):
    """式 3.1。正态密度乘以条件桥不触线的概率，再除以全程幸存概率。"""
    y = x + h
    lower = max(0., y-11)
    upper = y + 11 if y >= 0 else 121 / (np.hypot(y, 11) - y)
    z = lower + .5 * (upper-lower) * (NODES+1)
    if y < -9:
        # 分子分母约去 exp(-y²/2)，以缩放后的密度归一。
        f = np.exp(y*z - .5*z*z) * -np.expm1(-2*x*z)
        mass = WEIGHTS * f
        mass /= mass.sum()
    else:
        f = np.exp(-.5*(z-y)**2 - log_survival(x, h)) * -np.expm1(-2*x*z)
        mass = WEIGHTS * f * (.5*(upper-lower) / sqrt(2*pi))
    if abs(mass.sum()-1) > 1e-6 or abs(mass @ z - mean_end(x, y)) > 1e-5:
        raise ValueError("条件积分校验失败")
    value = mass @ inv(z)
    if not np.isfinite(value):
        raise ValueError("积分节点超出逆函数插值范围")
    return value


def estimate(a0, at, debt, sigma):
    if min(a0, at) <= debt or min(debt, sigma) <= 0:
        raise ValueError("资产端点须高于正屏障且波动率须为正")
    x, z = log(a0/debt)/sigma, log(at/debt)/sigma
    naive, conditional = z-x, cmle(x, z)
    inv = inverse_table(x)
    corrected = brentq(lambda h: expected_cmle(x, h, inv)-conditional,
                       conditional-1, max(naive, conditional)+3)
    result = {}
    for method, h in zip(METHODS, [naive, conditional, corrected]):
        result["mu_" + method] = sigma*h + sigma**2/2
        result["pd_" + method] = -expm1(log_survival(z, h))
    return result


def process(pair):
    row, s = pair
    if row["status"]:
        return row
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            a0, at, sigma, steps = invert_assets(s, row["D"], row["r"])
            row.update(A0=a0, AT=at, sigma=sigma, iterations=steps)
            row.update(estimate(a0, at, row["D"], sigma))
            row["status"] = "ok"
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        row["status"] = str(exc)
    return row


def summarize(table, out):
    table.to_csv(out / "windows.csv", index=False)
    print(table.status.value_counts().head(10).to_string())
    good = table[table.status.eq("ok")].copy()
    if good.empty:
        raise ValueError("没有三种估计均成功的窗口，请检查 windows.csv")
    mus, pds = [[prefix + m for m in METHODS] for prefix in ["mu_", "pd_"]]
    # 表 9 先在公司内跨月取中位数，再在公司间取分位数。
    firms = good.groupby(CODE)[mus].median()
    percentiles = firms.quantile([.1, .25, .5, .75, .9])
    percentiles.to_csv(out / "drift_percentiles.csv", index_label="quantile")
    good.groupby("month")[pds].quantile(.9).to_csv(out / "pd_p90.csv")
    good["year"] = good.month.str[:4]
    annual = good.groupby(["year", CODE])[pds].mean()
    rates = []
    for q in [.95, .99]:
        cutoff = good.pd_DebCMLE.quantile(q)
        ratios = (annual > cutoff).groupby(level="year").mean()
        rates.append(ratios.assign(quantile=q, threshold=cutoff))
    pd.concat(rates).to_csv(out / "annual_high_risk.csv")
    print(f"{len(firms)} 家公司，{len(good)} 个有效公司月")
    print(percentiles.to_string())


def run(args):
    frames = read_tables(args.input)
    tasks = windows(*frames, args.start, args.end, args.company)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(process, tasks, chunksize=32))
    if not rows:
        raise ValueError("日期或证券代码未匹配到任何窗口")
    args.output.mkdir(parents=True, exist_ok=True)
    summarize(pd.DataFrame(rows), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2016-12-31")
    parser.add_argument("--company", help="可选，六位代码，仅运行一家")
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
