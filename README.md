# A 股 Barra 结构化多因子风险模型（个人独立实战项目）

> 参考 Barra CNE5/CNE6 框架与 A 股交易制度特征，从零构建可落盘、可检验、可直接用于**组合风险归因、绩效归因与风格中性组合优化**的 Python 风险模型库。

---

## 1. 文档导航

| 文档 | 内容 | 状态 |
| :--- | :--- | :--- |
| [01_methodology.md](docs/01_methodology.md) | 方法论全案：A 股制度适配、CNE5 风格因子定义、WLS / 协方差 / 特质风险估计器、Bias & QLIKE 检验、归因与优化 | 已就绪 |
| [02_data_and_roadmap.md](docs/02_data_and_roadmap.md) | 免费数据源实测对比（Baostock + AKShare）、零配额/混搭方案、个人单兵 MVP 推进计划 | 已就绪 |
| [hs300_validation_report.md](docs/hs300_validation_report.md) | 沪深 300 实证验证完整报告（含 WLS 显著性、1 日/21 日非重叠消融与组合归因数据） | 已就绪 |

---

## 2. 核心设计原则（个人实战、克制过度工程化）

1. **免费底座为主，不烧商业终端配额**：
   - 实测 **`Baostock`** 100% 免费无额度限制，一次性覆盖日频复权量价、换手率、PE/PB/PCF、逐日 ST/停牌状态、中证 300/500 历史成分以及带真实公告日（`pubDate`）的季频财报。
   - **默认纯免费可复现**：克隆本仓库后不配置任何商业 Token 即可直接按纯 `Baostock` 模式运行；若本地配置了可选环境变量 `BARRA_IFIND_DIR`（参见 `.env.example`），可额外按月低频补全历史动态申万一级行业与一致预期 FY1 EPS（消耗 `< 6%` 月度基础额度，行情额度 `0` 消耗）。
2. **先 CNE5 全闭环 MVP，再做局部精细化**：
   - 先在 **中证 800（沪深 300 + 中证 500）近 3～5 年** 上跑通「数据入库 → 因子计算 → 约束 WLS → 协方差/特质风险 → Bias 检验 → 风险归因与优化」，再视需要扩至全市场 A 股。
3. **一次拉取、本地 DuckDB/Parquet 持久化**：
   - 所有抓取结果落盘本地缓存，支持断点续传与零联网二次回测。

---

## 3. 当前代码结构

```text
量化/
├── README.md
├── pyproject.toml                 # uv 管理（polars, duckdb, numpy, scipy, cvxpy, matplotlib, baostock）
├── docs/
│   ├── 01_methodology.md          # 数学框架、因子定义、三大估计器、检验公式与沪深300实证结论
│   ├── 02_data_and_roadmap.md    # 免费数据源实测、取数方案与单人开发里程碑
│   ├── hs300_validation_report.md # 沪深 300 实证验证报告（Git 追踪展示版）
│   └── assets/                    # 展示用可视化图表（fig1 ~ fig3）
├── scripts/
│   └── run_mvp.py                 # 端到端 MVP 流水线（拉取缓存 -> PIT 清洗 -> CNE5 -> 消融检验 -> 报告）
├── data/                          # 本地缓存（.gitignore 忽略，不入库不外传）
│   ├── raw/                       # Baostock / iFinD 原始 Parquet
│   ├── processed/                 # 清洗后面板、CNE5 暴露、WLS 因子收益与残差
│   └── warehouse.duckdb           # 对齐后的 PIT 面板库
├── src/barra/
│   ├── config.py                  # 路径、样本区间、超参数与配额上限配置
│   ├── data/                      # Baostock 并行拉取、iFinD 低频补数、PIT 对齐与 A 股制度清洗
│   ├── factors/                   # CNE5 10 大风格因子 + 行业哑变量 + 标准化/正交化
│   ├── model/                     # 约束 WLS、EWMA+NW+Eigen+VRA/周度块/混合 LW 协方差、结构化/Bayes 特质风险
│   ├── evaluation/                # 截面 R²、|t| 值、Bias Statistic、QLIKE 消融对比
│   └── apps/                      # 组合风险归因（MCTR/CTR）、GMVP、CVXPY 优化与出版级静态图表（charts.py）
├── tests/
│   └── test_barra_core.py         # PIT 零未来函数、正交化、WLS 约束、VRA/LW/GMVP 单元测试
└── .env.example                   # 可选商业数据源路径配置模板
```

---

## 4. 快速运行与实证摘要

```powershell
uv sync
uv run pytest -v
# 默认纯免费 Baostock 模式；加配 BARRA_IFIND_DIR 可自动启用动态申万行业与一致预期精补
uv run python -u scripts/run_mvp.py --universe hs300 --start 2022-06-01 --end 2026-12-18
```

- **当前验证集（沪深 300，2022-06 ~ 2026-12，451 只历史成分股 / 958 个交易日）**：
  - **截面解释力**：日均估计池 299.4 只，截面加权 $R^2$ 均值 **45.43%**（中位数 **44.76%**）。
  - **样本外 1 日预测（`n_obs=259`）**：`Barra-VRA` 在全部 5 个测试组合上 QLIKE 均优于 `Naive-Sample`（`Equal-Weighted` Bias `0.9729`，`Random-30` Bias `0.9801`）。
  - **样本外 21 日预测（`n_obs=37`）**：采用 5 日周度块 `Barra-Blk5` 后，`Cap-Weighted`（`1.1116`）、`Random-30`（`1.2081`）、`Low-Beta-20%`（`0.9646`）的 Bias 均落入 95% 置信区间 `[0.7675, 1.2325]`，且 4/5 组合 QLIKE 最低；在此基础上引入 **混合周期 Ledoit-Wolf 相关系数收缩（`Barra-Hyb-LW`）** 后，`GMVP-5%Cap` 21 日 Bias 从 `1.2839` 校准至 **`1.1086`**（优于 `Naive-Sample` 的 `1.1583`）。
  - **归因与优化（2026-12-18）**：Top-30 动量等权组合相对基准年化跟踪误差由 **12.03%** 压降至 CVXPY 风格/行业中性后的 **1.32%**（完整数据表见 [hs300_validation_report.md](docs/hs300_validation_report.md)）。

### 核心可视化结果

![截面解释力与纯因子累计收益](docs/assets/hs300_fig1_explanatory_and_factors.png)

![样本外风险预测消融对比](docs/assets/hs300_fig2_oos_ablation.png)

![组合主动风险拆解与优化对比](docs/assets/hs300_fig3_risk_attribution_opt.png)
