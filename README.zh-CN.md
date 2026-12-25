# Bayes to Beta

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

**民调偏误、大选赔率与美股行业 ETF 收益**

[English](README.md) · [实验复现](#实验复现) · [方法论](METHODS.md) · [Notebook](code/figures.ipynb) · [数据源](#数据源) · [参考文献](#参考文献) · [许可](#许可)

当民调机构改问选民“你认为邻居会投给谁”时，大选预测准确度能提升多少？

在模拟选举实验中，**样本规模比提问措辞更重要**。一旦分析师校准了回答偏误，追加 120 份常规民调样本即可将期望 Brier 损失降低 0.031932；而在同等样本规模下，即便假定“邻居法”问卷完全无偏，其带来的进一步改善也仅为 0.000038。

另一项针对 2024 年美国大选的独立实证研究发现，特朗普胜选赔率的上升与**区域银行板块更高的超额收益、以及全球清洁能源板块更低的超额收益**相关。两项研究均采用对数赔率（Log-odds）尺度，且 ETF 回归完全基于真实市场观测数据。

![特朗普胜选对数赔率每上升 0.10 对应的行业 ETF 超额收益及 95% 置信区间](figures/exposure.png)

*项目说明：* 本仓库为前期论文 *From Gambling to Investing: Valuation of Betting Strategies in Portfolio Management*（2025）的代码实现，并在原有框架基础上对数值仿真与实证分析进行了改进与扩展。[METHODS.md](METHODS.md) 提供了完整的公式推导与诊断说明。

## 大选赔率与行业板块收益

针对每只行业 ETF，我将日频超额收益率对 Polymarket *Yes* 合约价格隐含的特朗普胜选对数赔率日度变化进行回归，模型同时包含截距项及 Fama–French 市场、市值与账面市值三因子。

样本涵盖 2024 年 6 月 4 日至 11 月 5 日共 108 个美股交易日。回归估计值以**对数赔率每上升 0.10** 对应的当日超额收益基点数（bp）表示；若以 50% 为起点，这一变动约将隐含胜选概率推升至 52.5%。

| 行业 ETF | 点估计 (bp) | 95% HAC 置信区间 (bp) | Holm 校正 *p* 值 | ΔR² (百分点) |
|---|---:|---:|---:|---:|
| KRE · 区域银行 | +17.8 | [6.9, 28.6] | 0.0049 | 0.76 |
| XLF · 综合金融 | −1.2 | [−14.1, 11.6] | 0.8493 | 0.01 |
| XLE · 传统能源 | −11.7 | [−38.2, 14.9] | 0.7703 | 0.70 |
| ICLN · 全球清洁能源 | −55.8 | [−85.1, −26.4] | 0.0011 | 11.91 |

在三因子基准模型中引入对数赔率变动项后，ICLN 的样本内 R² 提升了 11.91 个百分点，其余三只基金的增幅均不足 1 个百分点。

- **报价截断时点。** 在纽交所（NYSE）收盘时刻，整点历史归档中最新一条合规报价距收盘接近 1 小时（3,595–3,599 秒）。若将观测截断时点提前 2 小时，KRE 的点估计回落至 +11.5 bp（Holm 校正 *p* = 0.124）。
- **7 月 15 日单日观测的影响。** [2024 年 7 月 13 日宾州巴特勒集会枪击事件](https://www.fbi.gov/news/press-releases/fbi-statement-on-incident-in-butler-pennsylvania)发生后，*Yes* 合约采样价格从 7 月 12 日的 59.5% 跳升至随后首个交易日（7 月 15 日）的 70.5%。[剔除这一高杠杆交易日](results/leave_one_out.csv)后，ICLN 的估计值从 −55.8 bp 收窄至 −39.3 bp。

上述同期相关性仅覆盖单一选举窗口。共同新闻冲击、交易时段差异以及跨市场信息反馈均限制了因果层面的解读；本回归设计亦不足以确立经风险定价的风险溢价或样本外收益率可预测性。

<details>
<summary>回归设定与统计推断</summary>

对于交易日对齐后的 *Yes* 合约价格 $p_t$，基准核心解释变量定义为 $\Delta\theta_t = \operatorname{logit}(p_t) - \operatorname{logit}(p_{t-1})$，其中 $t-1$ 表示前一美股交易日。

[结果表中的 96 组估计](results/exposure.csv)横跨 4 只 ETF、2 种信念变动度量（对数赔率差分与概率差分）、3 个盘前截断时点及 4 组滞后阶数。筛选 `shock == "shock_0"` 且 `hac_lag == 5` 即可提取正文主回归结果。

逐点置信区间基于带小样本修正的 Newey–West HAC 标准误及自由度为 103 的 *t* 分布构造。Holm 多重检验校正覆盖每组设定内部的 4 个 *p* 值；[循环块自举（Circular Block Bootstrap）置信区间](results/bootstrap.csv)提供了独立的稳健性复核。

</details>

## 实验复现

在仓库根目录下执行以下命令。安装 [pyproject.toml 锁定的依赖版本](pyproject.toml)后，即可在纯 CPU 环境下复现全部研究结果：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[figures,data,test]"

python run.py
python run.py --compare
python code/test.py
```

[run.py](run.py) 会在首次运行时构建 `runs/sources/derived.csv`（后续运行直接离线复用），先行完成全套数值计算并执行[绘图 Notebook](code/figures.ipynb)，校验无误后再发布至 `runs/latest/`；若数值校验未通过，程序将保留既有结果不被覆盖。`--compare` 将生成的 8 张 CSV 文件与仓库内置[基准结果表](results/)逐一核对，并仅在文件缺失或存在数值差异时打印清单。

<details>
<summary>环境配置选项与输出路径</summary>

- Windows PowerShell 环境请使用 `py -3.12 -m venv .venv` 与 `.\.venv\Scripts\Activate.ps1`。
- 若 Debian 或 Ubuntu 环境未预装 `ensurepip`，请使用 `python3.12 -m venv --without-pip .venv` 创建虚拟环境，并通过 `python3.12 -m pip --python .venv/bin/python install ".[figures,data,test]"` 安装依赖。
- 如需直接调用 pytest 且不生成字节码缓存，可运行 `python -B -m pytest -q -W error`。
- 如需隔离保存不同配置的实验结果，可使用 `python run.py --out runs/variant` 与 `python run.py --compare --out runs/variant`（目标路径须位于 `runs/` 下或仓库目录之外）。数值比对容差为绝对容差 `1e-10`、相对容差 `1e-8`。

| 输出位置 | 内容说明 |
|---|---|
| `runs/latest/results/` | 8 张核心结果表，以及记录输入摘要与依赖包版本的 `run.json` |
| `runs/latest/figures/` 与 `runs/latest/notebooks/` | 4 张 PNG 图表及已完成内核执行的 Notebook 副本 |
| `runs/latest/diagnostics/` | 价格漂移检验、预测评分、披露延迟、回撤分布与 ETF 配对价差回归诊断 |
| `runs/preview/figures/` | 交互式运行 Notebook 时基于基准表生成的预览图表 |
| `runs/sources/` 与 `runs/cache/` | 重建的源数据缓存与本地开发工具缓存 |

</details>

## 仿真实验

### 二元或有求偿权定价

在零净贴现假设下，二元赔付 $Y$ 的合约价格满足 $P_t = \mathbb{E}^{\mathbb{Q}}[Y \mid \mathcal{F}_t]$。高斯信息信号按对数似然比更新对数赔率：对数赔率具有状态依赖的内生漂移，而合约价格则构成有界鞅——在结果揭晓前严格处于 $(0, 1)$ 开区间内，并在结算步收敛至 $0$ 或 $1$。

仿真对每组先验（20%、50% 与 80%）各追踪 100,000 条路径。跨越 20 步信号更新直至最终结算，[样本均价](results/pricing.csv)与初始先验之间的最大绝对偏差仅为 0.233 个百分点。

![二元合约直至结算的模拟价格轨迹及三种先验下的均价偏差](figures/pricing.png)

### 邻居法民调带来了多少增量？

每组预测均旨在估计候选人在单一州赢得简单多数票的概率。四组预测共享同一批 120 份系统性低估真实支持率的常规民调样本。模型对比假定两类问卷的单份采集成本相同，且邻居法问卷完全无偏。

| 预测方案 | 所用信息集 | 期望 Brier 损失 |
|---|---|---:|
| A · Public（公开基准） | 直接采信常规民调原始结果 | 0.187588 |
| B · Corrected（偏误校准） | 对已知的系统性回答偏误进行校准 | 0.179443 |
| C · Extra conventional（常规扩容） | 在 B 的基础上追加 120 份常规民调并校准同一偏误 | 0.147511 |
| D · Neighbor（邻居法问卷） | 在 B 的基础上追加 120 份关于邻居投票意向的问卷 | 0.147473 |

Brier 损失衡量概率预测的均方误差，数值越低代表预测越精确。在同等调查成本下，精确数值积分给出的损失差值（D − C）为 −0.000038；[配对蒙特卡洛估计值](results/scores.csv)为 −0.000285（标准误 0.000297）。

[信息披露延迟实验](results/trace.csv)设定了 0 步、2 步与 5 步三种滞后窗口。在下图的示例中，分析师于第 7 步获取私有民调，而公开市场直至第 12 步才接收到该信号。

![私有民调的延迟披露过程与四组预测方案的期望 Brier 损失](figures/beliefs.png)

### 仓位管理与回撤控制

知情交易者依据预测方案 D 对 *Yes* 结果赋予主观概率 $q$；基准买入成本 $c$ 设定为公开市场价格（方案 A）加上每 1 美元赔付 1.5 美分的点差成本（以面值 1 美元封顶）。全凯利（Full Kelly）策略在 $q > c$ 时投入当前财富的 $(q-c)/(1-c)$，否则空仓。

在每条包含 100 场独立选举的 4,000 条配对路径上，将仓位从全凯利缩减至半凯利（Half Kelly）使**中位最大回撤从 85.1% 降至 50.1%**，95% 分位数最大回撤从 98.4% 降至 73.6%。

基准情景假定错误定价反复出现且流动性不受限制。若市场报价在交易执行前已吸收 80% 的信念价差，全凯利策略的中位终端财富将从初始本金的 2,385 倍骤降至 1.42 倍。[10 组压力测试情景](results/risk.csv)还涵盖了信号反转与零交易优势等对照设定。

![全凯利与半凯利仓位下的终端财富与最大回撤累积分布](figures/kelly.png)

## 数据源

- **大选赔率数据。** [Polymarket *Yes* 合约](https://polymarket.com/event/presidential-election-winner-2024)在特朗普赢得总统职位时兑付（[市场编号 253591](https://gamma-api.polymarket.com/events?slug=presidential-election-winner-2024)）。Sebastian Stöckl 的 [eventclock 数据集](https://www.sebastianstoeckl.com/eventclock/reference/polymarket2024.html)提供了 3,791 条 UTC 整点观测记录；[归档序列](https://github.com/sstoeckl/eventclock/blob/a71bec058b0dcf3fce4e383290e0c540d3324c71/data/polymarket2024.rda)记录的是[定时采样价格](https://github.com/sstoeckl/eventclock/blob/master/data-raw/01-fetch-polymarket.R)，可能与实际成交价格存在差异。
- **风险因子数据。** [Kenneth French 数据图书馆](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html)提供[日频三因子与无风险利率序列](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip)，基准结果表对应 2026 年 10 月版 CRSP 数据库快照。
- **行业 ETF 收益率。** Yahoo Finance 提供 [KRE](https://finance.yahoo.com/quote/KRE/history/)、[XLF](https://finance.yahoo.com/quote/XLF/history/)、[XLE](https://finance.yahoo.com/quote/XLE/history/) 与 [ICLN](https://finance.yahoo.com/quote/ICLN/history/) 的拆股调整后收盘价和现金分红数据。

### 跨市场价格对齐

代码在每个截断时点（纽交所收盘前 0、60 或 120 分钟）提取不晚于该时刻的最新一条报价，并剔除缺失报价以及在截断时刻滞后超过 65 分钟的陈旧样本。纽交所交易日历显式纳入了 7 月 3 日提前休市及 11 月夏令时结束的时区切换。

先按交易日匹配再做一阶差分，可将周末累积的价格变动归入下一交易日。6 月 3 日至 11 月 5 日的 109 个匹配价格水平共生成 108 个日度差分观测；基准匹配价格介于 44.2% 至 70.5% 之间，未做端点截断。

<details>
<summary>数据字典与源数据校验</summary>

衍生分析面板（`runs/sources/derived.csv`）共 108 行、17 列，字段后缀 `m` 表示距收盘的提前分钟数（`0`、`60` 或 `120`）。

| 字段名 | 定义说明 |
|---|---|
| `date` | 纽约证券交易所交易日期 |
| `Mkt-RF`, `SMB`, `HML` | 小数形式的日频三因子，已在 108 个交易日样本期内做中心化处理 |
| `KRE`, `XLF`, `XLE`, `ICLN` | 按分红调整的 ETF 日收益率减去当日无风险利率（小数形式） |
| `shock_{m}` | 截断时点 `m` 处相邻交易日之间的自然对数赔率变动 |
| `dp_{m}` | 同一截断时点处的隐含概率变动（小数形式） |
| `age_s_{m}` | 所匹配报价时间戳至当日纽交所实际收盘时刻的秒数 |

对控制因子做中心化处理仅平移[回归截距项](METHODS.md#4-cross-market-exposure)，不改变事件冲击斜率、HAC 置信区间及增量 R²。[数据源清单](data/sources.json)记录事件归档、日频因子与无风险利率、ETF 收盘价、分红和研究面板的 SHA-256 哈希值。仓库不包含原始数据和研究面板。

</details>

### 重建数据面板

```bash
python run.py --fetch
python run.py --panel runs/sources/derived.csv --out runs/rebuilt
python run.py --compare --out runs/rebuilt
```

`--fetch` 会复用 `runs/sources/raw/` 中已有的缓存文件并仅下载缺失输入；如需全新拉取，请指定未使用的输出目录执行 `python run.py --fetch --out runs/sources-new`。上游历史数据若随供应商修订而变动，可能会使 3 张实证结果表相对内置[基准结果表](results/)出现细微偏移；其余 5 张仿真表仅依赖固定随机种子。

## 代码结构与方法论

| 文件路径 | 核心职责 |
|---|---|
| [`run.py`](run.py) | 实验运行调度、结果表比对核验与数据面板重建 |
| [`code/belief_shocks.py`](code/belief_shocks.py) | 贝叶斯信念更新、Gauss–Legendre 数值求积、凯利仓位计算、报价时点对齐与多因子回归 |
| [`code/experiments.py`](code/experiments.py) | 仿真驱动、Brier 损失与 HAC 区间的独立复核、块自举法及高杠杆样本影响诊断 |
| [`code/figures.ipynb`](code/figures.ipynb) | 绘图代码及内嵌的 [4 张基准图表](figures/) |
| [`code/test.py`](code/test.py) | 数学恒等式、时序对齐、量纲单位、图表内嵌一致性与异常回滚保护测试 |
| [`config.json`](config.json) | 随机数种子、样本规模、压力情景、HAC 滞后阶数与自举块长参数 |

## 参考文献

- Chen, Y., & Pennock, D. M. (2007). A utility framework for bounded-loss market makers. *Proceedings of the 23rd Conference on Uncertainty in Artificial Intelligence*, 49–56.
- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics, 33*(1), 3–56.
- Groves, R. M., Fowler, F. J., Couper, M. P., Lepkowski, J. M., Singer, E., & Tourangeau, R. (2009). *Survey Methodology* (2nd ed.). Wiley.
- Harrison, J. M., & Kreps, D. M. (1979). Martingales and arbitrage in multiperiod securities markets. *Journal of Economic Theory, 20*(3), 381–408.
- MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (2010). Long-term capital growth: The good and bad properties of the Kelly and fractional Kelly capital growth criteria. *Quantitative Finance, 10*(7), 681–687.
- Tourangeau, R., & Yan, T. (2007). Sensitive questions in surveys. *Psychological Bulletin, 133*(5), 859–883.

## 许可

**Bayes to Beta** 中的所有原创内容（包括源代码、Notebook、文档、图表及结果表）均采用 [MIT 许可证](LICENSE) 授权。

本地构建的 `runs/sources/derived.csv` 面板使用了来自 [`eventclock`](https://www.sebastianstoeckl.com/eventclock/reference/polymarket2024.html) 的 Polymarket 价格、[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) 的因子数据，以及 [Yahoo Finance](https://help.yahoo.com/kb/SLN2352.html) 的 ETF 价格。第三方数据不随本仓库再分发，且仍受其提供方条款的约束。

本项目仅供研究与教学使用，其中任何内容均不构成投资建议。
