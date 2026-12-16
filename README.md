# A 股信用风险与风险警示研究

两个项目分别研究**企业资产何时触及违约屏障**，以及**核查资源有限时优先关注哪些上市公司**。前者估计一年期触线概率，后者对未来 12 个月的 ST 或 `*ST` 事件排序。两种风险定义和输出含义不同。

| 项目 | 完整代码 | 按实现步骤阅读 | 论文结论 |
|---|---|---|---|
| 01　首次通过结构信用风险模型的偏差修正 | [model.py](first-passage/model.py) | [数据、资产反推与去偏](first-passage/README.md) | [漂移率与风险分组](first-passage/conclusions.svg) |
| 02　类别加权支持向量机预测 A 股风险警示 | [model.py](st-risk/model.py) | [标签、训练与名单评价](st-risk/README.md) | [命中数与跨期表现](st-risk/conclusions.svg) |

## 01　幸存者偏差会怎样改变违约风险估计？

从 A 股企业日流通市值、负债和无风险利率反推资产价值，在同一窗口比较 NMLE、CMLE 与 DebCMLE。原论文发现，幸存者偏差会改变漂移率、违约概率和高风险公司的分类，经济衰退时差异更大。

[复现步骤与 A 股运行核验](first-passage/README.md)使用 2014—2016 年的公司月数据。下图引用 Amaya 等（2019）原论文的美国样本。

![首次通过模型论文结论](first-passage/conclusions.svg)

## 02　只核查前 5% 的公司，能识别多少风险警示？

从财务、治理和审计信息构建 19 项指标，用类别加权 RBF-SVM 排序。毕业论文主预测期内，249 个名额命中 50 个事件，召回率 43.86%。与两个对照的命中差区间均包含零，适合辅助分配核查资源。

[论文配置与运行核验](st-risk/README.md)涵盖固定名额比较、配对抽样、核查范围变化和后续年度检验。

![A 股风险警示预测论文结论](st-risk/conclusions.svg)

## 运行环境

两个目录各含一个独立 Python 脚本、一份 README 和一张可缩放的结论图。命令在仓库根目录执行。下列版本用于本次复算，建议使用 Python 3.11 的独立环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 pandas==3.0.6 scipy==1.17.1 openpyxl==3.1.5 scikit-learn==1.9.1 imbalanced-learn==0.14.2
python first-passage/model.py --help
python st-risk/model.py --help
```

原始数据及逐公司结果不随仓库公开。按各项目 README 准备输入文件，用 `--input` 和 `--output` 指定本地目录。输出文件用于核对本次运行，SVG 保留论文报告的数值。
