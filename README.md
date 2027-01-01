# tradeModel — 币安 50x 永续合约动态 SL/TP 量化模型与实时信号系统

基于 **道氏理论 + 艾略特波浪 + 斐波那契（`4H` 大周期上下文）+ ICT/SMC 流动性扫损 + 免费订单流吸收（`1H` 精确入场）** 的 Binance USDT-M 永续合约量化交易研究与实时信号系统。

> **全程使用免费公开数据**（`data.binance.vision` + `fapi.binance.com`），无需 API Key 或登录；已内置 Windows/环境变量代理自动识别。

---

## 核心回测表现（`2021-01-01` → `2027-01-01`，完整 6 年，50x 逐仓）

所有回测均在**零未来函数**（`pytest -v` 26/26 截断不变性 & 撮合单元测试通过）、计入 **VIP0 Maker (0.02%) / Taker (0.05%) 手续费、真实 8h 资金费率、不利滑点、保守同 K 线先 SL 后 TP 以及 50x 逐仓强平模拟**下完成：

| 组合 | 区间 | 总笔数 | 频率 | 净收益 | CAGR | 最大回撤 | Sharpe | 胜率 | PF | 期望 (R) | 强平 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BTC + ETH 主组合** | **6 年全周期** | **1,745** | **0.80 笔/天** | **+533.96%** | **+36.07%** | **10.74%** | **2.54** | **42.4%** | **1.45** | **+0.206R** | **0** |
| **4 币等权 (BTC/ETH/SOL/BNB)** | **6 年全周期** | **3,253** | **1.49 笔/天** | **+363.94%** | **+29.17%** | **6.02%** | **2.78** | **40.2%** | **1.40** | **+0.178R** | **0** |

- **盲测期（`2025-10` → `2027-01`，含 2026 `-44%` 大熊市，冻结参数一次评估）**：BTC+ETH **+36.79%**（Sharpe **2.05**，PF **1.41**，回撤 **6.67%**，0 强平）；4 币 **+30.19%**（Sharpe **2.23**，PF **1.36**，回撤 **5.10%**，0 强平）。
- **逐年表现**：2021~2026 **6 年全部盈利**（23/24 币种-年份为正）。
- **双倍成本压力测试（`2.0x` 手续费+滑点）**：BTC+ETH 仍 **+187.6%**，4 币仍 **+120.6%**，**0 强平**。
- **动态 SL/TP**：每笔单子基于扫损影线结构止损 + 多周期流动性磁铁/斐波那契动态止盈（`R:R` 分布 `1.30R – 5.20R`，中位数 `1.97R`）+ `+1.2R` 激活因果吊灯追踪止损（`2.0 ATR`）。

---

## 项目结构

```text
├── config/default.yaml              # 冻结冠军模型配置
├── src/
│   ├── data/                        # 代理识别、历史 6y 下载器、免费实时行情源
│   ├── indicators/                  # 道氏、艾略特波浪、斐波那契、ICT/SMC、订单流与体制指标
│   ├── strategy/                    # 多周期引擎、动态 SL/TP 解析器、50x 逐仓风控
│   ├── backtest/                    # 高保真永续合约回测引擎与评估指标
│   ├── research/                    # 绩效图表与 TradingView 风格交互 HTML/PNG 渲染器
│   └── live/                        # 免费实时信号扫描与告警日志
├── scripts/
│   ├── fetch_data.py                # 下载 2021-2026 完整 15m/1h/4h/1d 与资金费率
│   ├── run_optimization_campaign.py # 8 轮严格递进优化实验并自动记录日志
│   ├── run_research.py              # 盲测正面对决、跨币种、逐年、压力测试与出图
│   ├── build_tv_chart.py            # 生成 TradingView 风格交互网页与 PNG 信号图
│   └── run_signals.py               # 实时扫描 CLI（支持 --once / --watch / --chart）
├── tests/                           # 零未来函数、撮合数学与指标单元测试（26/26）
└── reports/
    ├── backtest_plan.md             # 严格回测与防过拟合计划
    ├── backtest_report.md           # 6 年完整研究报告
    ├── experiment_log.md            # 8 轮优化实验完整日志
    ├── experiment_log.csv           # 实验原始指标 CSV
    ├── tradingview_signals.html     # 交互式离线 TradingView 信号图（▲/▼/+/−）
    ├── all_trades_6y.csv            # 6 年完整 3,253 笔成交明细
    └── charts/                      # 绩效与 TradingView 静态 PNG 图
```

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载 2021-2026 免费历史数据（约 200MB，已加入 .gitignore）
python scripts/fetch_data.py

# 3. 运行零未来函数与撮合单元测试
pytest -v

# 4. 复现 6 年完整回测与图表
python scripts/run_research.py

# 5. 生成 / 刷新 TradingView 风格交互信号图（▲ 做多 / ▼ 做空 / + 盈利 / − 亏损）
python scripts/build_tv_chart.py

# 6. 实时扫描动态信号（无需 API Key）
python scripts/run_signals.py --once --equity 10000 --risk 0.01 --leverage 50
# 扫描同时刷新图表：
python scripts/run_signals.py --once --chart --equity 10000 --risk 0.01 --leverage 50
# 持续后台监控（默认每 2 分钟扫描一次）：
python scripts/run_signals.py --watch --equity 10000 --risk 0.01 --leverage 50 --poll 120
```

> 风险提示：量化研究与历史回测不构成投资建议；加密货币 50x 杠杆波动剧烈，请严格执行单笔风险 ≤ `1%` 的逐仓风控纪律。
