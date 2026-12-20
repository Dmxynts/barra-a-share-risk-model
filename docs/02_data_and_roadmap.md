# 免费数据源实测对比、取数方案与单兵开发路线

> 目标：**0 成本（或极低 iFinD 辅助）**在本地搭出机构级 A 股 Barra CNE5 风险模型，全程基于 2026-12-19 实测通过的接口，不靠猜测或易限流爬虫。

---

## 1. 免费数据源实测结果（2026-12-19 本机实测）

| 数据源 / 接口 | 实测状态 | 覆盖的核心 Barra 数据 | 实测限制与避坑点 |
| :--- | :---: | :--- | :--- |
| **`Baostock`**（主力免费底座） | ✅ 极稳、免 Token、0 配额上限 | • **日频量价与估值**：`open/high/low/close/preclose/volume/amount/turn/pctChg/peTTM/pbMRQ/psTTM/pcfNcfTTM`<br>• **逐日制度标记**：`isST`、`tradestatus`（1交易/0停牌）、`adjustflag`（1后复权/2前复权/3不复权）<br>• **PIT 财报（含真实公告日 `pubDate`）**：`query_profit_data`（含 `totalShare` 总股本、`liqaShare` 流通股本、`roeAvg`）、`query_balance_data`（`liabilityToAsset`、`assetToEquity`）、`query_growth_data`（`YOYNI`/`YOYPNI`/`YOYEquity`）、`query_cash_flow_data`<br>• **历史成分池**：`query_hs300_stocks(date)`、`query_zz500_stocks(date)`、`query_all_stock(day)` | ① 行业分类为证监会行业，非申万一级行业；<br>② 缺一致预期盈利 `fore_eps_fy1`；<br>③ 需单线程串行稳步拉取（中证 800 5 年数据约 15–25 分钟一次性落盘） |
| **`AKShare` 申万官网接口**<br>(`index_first_info_sw` / `index_component_sw`) | ✅ 实测通过（仅需 31 次请求） | • 全部 **31 个申万一级行业**及最新成分股清单（带 `计入日期`） | 拿到的是**当前最新申万分类静态快照**（历史个股跨行业改分类无法回溯；未覆盖已退市股） |
| **`AKShare` 中证/腾讯接口**<br>(`index_stock_cons_csindex` / `stock_zh_a_hist_tx`) | ✅ 实测通过 | • 指数当前成分股、腾讯前/后复权日线 | 缺 `peTTM/pbMRQ/isST/tradestatus/pubDate`，作为备用核对源即可 |
| **`AKShare` 东方财富接口**<br>(`stock_board_industry_name_em` 等) | ❌ **实测触发限流** | — | 实测直接报 `Push2RateLimitError`（IP 临时封禁 5~40 分钟），**禁止用于批量拉取** |

### 1.1 免费字段对 Barra CNE5 10 大风格因子的覆盖度

- **100% 免费可算（9 个半因子）**：
  1. `Size`：Baostock 不复权 `close × totalShare`（由 `query_profit_data` 的 `pubDate` 对齐）→ $\ln(\text{总市值})$
  2. `Beta` / `Momentum` / `Residual Volatility` / `Non-Linear Size`：Baostock 后复权收盘价收益率序列直接计算
  3. `Book-to-Price`：$1 / \text{pbMRQ}$
  4. `Liquidity`：Baostock 日频 `turn`（换手率）计算 1M/3M/12M 对数累加
  5. `Leverage`：Baostock `liabilityToAsset`（DTOA）与 `assetToEquity`（权益乘数）组合替代（注：与标准 CNE5 差异为缺长期负债细项，可在报告中坦诚口径说明）
  6. `Growth`：Baostock `YOYPNI`（归母净利同比）+ 季度盈利/净资产复合增速趋势
  7. `Earnings Yield`：$1 / \text{peTTM}$（`ETOP`）+ $1 / \text{pcfNcfTTM}$（`CETOP`）—— **已覆盖现金流口径**，仅缺一致预期 `EPFWD`
- **额外可加的 A 股特色因子**：Baostock 虽无股息率字段，但可通过 `query_dividend_data` 或 CNE6 质量指标（`roeAvg`、`gpMargin`、`npMargin`）扩充 **Quality（盈利质量）**，实战含金量更高。

---

## 2. 两条零压力落地方案（任选其一）

### 方案 A：100% 纯免费方案（0 iFinD 配额，完全独立可复现）
- **核心底座**：`Baostock`（全市场或中证 800 近 3～5 年日频 + PIT 财报 + ST/停牌 + 历史成分）。
- **行业标签**：
  - 优先：`AKShare` 申万官网接口（仅 31 次请求拿全 31 个申万一级行业），并在文档的“局限性说明”中诚实标注“部分个股历史跨行业变更采用当前申万快照，未纳入部分历史退市股申万映射”；
  - 备选严谨版：直接用 `Baostock` 自带的**证监会行业分类**做对照组，对比两种行业体系下的截面 $R^2$。
- **优点**：完全开源免费、他人克隆你的 GitHub 仓库即可一键复现（放到简历/GitHub 上极加分）。

### 方案 B：混合高精方案（96% Baostock 免费底座 + < 4% iFinD 补短板）
- **96% 重数据全走 `Baostock`**：日频量价、ST、停牌、PIT 财报、股本、估值（iFinD 行情额度 `QuotesDataStat` **0 消耗**）。
- **仅用 iFinD 按低频补 2 项免费源缺失的高价值数据**（以中证 800 × 3 年 = 800 股 × 36 个月为例）：
  1. `ths_the_sw_industry_stock`（**历史动态申万一级行业**）：按季拉 12 次 × 800 股 = **9,600 点**（占月限 180 万的 **0.5%**）；
  2. `ths_fore_eps_fy1_stock` + `ths_free_float_mv_stock`（**一致预期 EPS + 自由流通市值**）：按月拉 36 次 × 800 股 × 2 = **57,600 点**（占月限 180 万的 **3.2%**）。
- **优点**：兼顾 0 压力配额与**完全消除行业未来函数 + 完整 CNE5 `EPFWD`** 的机构级严谨度。

---

## 3. 单兵 4 周推进路线（MVP 优先，周末/课余可跑通）

> 个人兴趣驱动项目的最大杀手是“前期数据铺太大导致卡死”，建议严格按 **4 周小步快跑**：

| 阶段 | 核心目标 | 建议范围与耗时 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 1：仓库搭建 + 小样本闭环 MVP** | 初始化 `uv` 环境与 DuckDB 缓存；拉取 **沪深 300 近 3 年**（仅 300 股，Baostock 约 5 分钟拉完） | 1 个周末 | 跑通「数据清洗 → 10 风格 + 行业哑变量 → 约束 WLS」并输出首日截面 $R^2$ 与纯因子收益 |
| **Phase 2：扩展中证 800 + 制度清洗深化** | 扩至 **中证 800（HS300+ZZ500 历史动态成分）近 5 年**；补齐 ST、停牌、一字板过滤、PIT `pubDate` 严格对齐与单元测试 | 第 2 周 | 通过 `test_pit.py`：任何 $t$ 日暴露均只依赖 $t-1$ 日前已公告数据；无 ST/停牌混入估计池 |
| **Phase 3：风险矩阵估计器 + 消融检验** | 实现 EWMA 差异半衰期、Newey-West、Eigenfactor 调整、结构化特质风险 + 贝叶斯收缩 | 第 3 周 | 输出核心对比表：Naive 样本协方差 vs 完整 Barra 模型的样本外 **Bias Statistic** 与 **QLIKE** |
| **Phase 4：风控归因与组合优化展示** | 实现个股/组合风险归因（Factor vs Specific、MCTR/CTR）+ `cvxpy` 风格中性/最小跟踪误差组合示例 + 整理文档图表 | 第 4 周 | 产出一份干净的 `validation_report.md` 和可直接写进简历/面试的量化指标结果 |
