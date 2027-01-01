# 6 年全周期动态 SL/TP 50x 永续合约量化模型最终报告
**核心升级：告别固定 2:1 盈亏比 → 基于技术形态动态设置 SL / TP + 因果吊灯追踪止损 + 伦敦/纽约高流动性时段 + TradingView 风格交互信号图**  
**数据区间：`2021-01-01` → `2026-12-31`（6 年完整周期，3,253 笔样本） | 零未来函数测试：`pytest -v` 26/26 通过**

---

## 1. 新旧模型正面对决（固定 2:1 vs 动态形态 SL/TP 冠军 `R6_kz_filter`）

> 严格执行 [backtest_plan.md](file:///d:/tradeModel/reports/backtest_plan.md)，所有 8 轮优化（记录于 [experiment_log.md](file:///d:/tradeModel/reports/experiment_log.md) 与 [experiment_log.csv](file:///d:/tradeModel/reports/experiment_log.csv)）**仅在 `IS` 与 `OOS1` 上评估**；`Blind Holdout (2025-10→2027-01)` 全程锁定，冻结冠军后**仅评估一次**。

| 阶段 | 组合 | 固定 2:1 收益 | **动态冠军收益** | 固定 2:1 Sharpe | **动态冠军 Sharpe** | 固定 2:1 PF | **动态冠军 PF** | 固定 2:1 回撤 | **动态冠军回撤** | 强平 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IS** (`2021-01`→`2024-07`) | BTC+ETH | +44.08% | **+209.51%** | 0.86 | **2.68** | 1.10 | **1.41** | 19.72% | **10.74%** | **0** |
| **IS** (`2021-01`→`2024-07`) | 4SYM | +39.50% | **+144.14%** | 1.07 | **2.88** | 1.10 | **1.37** | 13.96% | **6.02%** | **0** |
| **OOS1** (`2024-07`→`2025-10`) | BTC+ETH | +36.91% | **+40.29%** | 1.92 | **2.43** | 1.26 | **1.43** | 5.39% | **5.15%** | **0** |
| **OOS1** (`2024-07`→`2025-10`) | 4SYM | +20.13% | **+36.39%** | 1.59 | **2.94** | 1.15 | **1.42** | 4.51% | **4.25%** | **0** |
| **盲测** (`2025-10`→`2027-01`) | BTC+ETH | +8.54% | **+36.79%** | 0.56 | **2.05** | 1.06 | **1.41** | 12.32% | **6.67%** | **0** |
| **盲测** (`2025-10`→`2027-01`) | 4SYM | +16.10% | **+30.19%** | 1.28 | **2.23** | 1.12 | **1.36** | 6.68% | **5.10%** | **0** |
| **6年全周期** | **BTC+ETH** | +121.54% | **+533.96%** | 1.06 | **2.54** | 1.13 | **1.45** | 19.72% | **10.74%** | **0** |
| **6年全周期** | **4SYM** | +99.86% | **+363.94%** | 1.25 | **2.78** | 1.13 | **1.40** | 13.96% | **6.02%** | **0** |

### 核心指标速览（动态冠军，50x 逐仓，单笔风险 1.0%）
- **BTC + ETH 主组合（6 年）**：**1,745 笔**（0.80 笔/天），**+533.96%**（CAGR **+36.07%**），最大回撤 **10.74%**，Sharpe **2.54**，Sortino **4.52**，Calmar **3.36**，胜率 **42.4%**，PF **1.45**，单笔期望 **+0.206R**，**0 强平**（毛利 +\$143,570，手续费 -\$36,562，资金费 -\$217，净利 +\$106,791）。
- **4 币等权组合（6 年）**：**3,253 笔**（**1.49 笔/天**），**+363.94%**（CAGR **+29.17%**），最大回撤 **6.02%**，Sharpe **2.78**，Sortino **4.93**，Calmar **4.84**，胜率 **40.2%**，PF **1.40**，单笔期望 **+0.178R**，**0 强平**。
- **单币种 6 年**：`BTCUSDT` **+241.30%**（874 笔，PF 1.28，0 强平） | `ETHUSDT` **+826.61%**（871 笔，PF 1.54，0 强平） | `SOLUSDT` **+271.68%**（751 笔，PF 1.41，0 强平） | `BNBUSDT` **+116.15%**（757 笔，PF 1.21，0 强平）。

---

## 2. 动态 SL/TP 机制验证（不再是固定 2:1！）

1. **动态目标位 R:R 真实分布（3,253 笔）**：
   - `Min = 1.30R` | `P10 = 1.40R` | `P25 = 1.58R` | **`Median = 1.97R`** | `P75 = 2.60R` | `P90 = 3.77R` | **`Max = 5.20R`**。
2. **动态目标磁铁归因（Top 目标位全部正期望！）**：
   - `RNG:OPP_OB`（反向订单块）：636 笔，胜率 41.7%，**+0.251R**（+\$36,645）
   - `RNG:HTF_EQ`（4H 斐波那契 0.50 均衡位）：325 笔，胜率 42.8%，**+0.231R**（+\$18,698）
   - `RNG:P4H_LO / HI`（前 4H 流动性）：546 笔，**+0.200R**（+\$31,195）
   - `TREND:HTF_SH / SL`（趋势模式 4H 结构高低点）：171 笔，**+0.279R**（+\$8,718）
   - `TREND:FIB_1.272`（斐波那契扩展位）：37 笔，**+0.348R**（+\$1,403）
3. **出场机制验证**：
   - `TP2`（动态止盈）：1,124 笔，胜率 100%，平均 **`+1.735R`**
   - `TRAIL_STOP`（`+1.2R` 激活因果吊灯 `2.0 ATR` 追踪止损）：764 笔，平均 **`-0.013R`**（把大量冲高回落本该 `-1.0R` 的单子变成保本微亏！）
   - `SL`（纯扫损影线结构止损）：1,361 笔，平均 **`-1.000R`**

---

## 3. 逐年表现（**6 年全部盈利！23/24 币种-年份为正**）

| 年份 | 4币笔数 | 笔/天 | BTC | ETH | SOL | BNB | BTC+ETH | 4币等权 | 平均胜率 | 强平 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2021** | 472 | 1.29 | +45.54% | +99.05% | +15.60% | +24.86% | **+72.30%** | **+46.26%** | 41.5% | 0 |
| **2022** | 577 | 1.58 | +23.45% | +36.57% | +14.66% | +2.99% | **+30.01%** | **+19.42%** | 36.3% | 0 |
| **2023** | 595 | 1.63 | +1.78% | +54.31% | +24.50% | +14.72% | **+28.04%** | **+23.83%** | 43.1% | 0 |
| **2024** | 561 | 1.54 | +47.11% | +12.73% | +35.68% | +17.65% | **+29.92%** | **+28.29%** | 39.3% | 0 |
| **2025** | 524 | 1.43 | +11.50% | +31.63% | +30.15% | +34.59% | **+21.56%** | **+26.97%** | 39.1% | 0 |
| **2026** | 524 | 1.43 | +13.78% | +49.39% | +27.55% | -7.47% | **+31.58%** | **+20.81%** | 40.2% | 0 |

### 成本压力测试（6 年，双倍成本仍大幅盈利！）
| 成本倍率 | BTC+ETH 6Y | 4币 6Y | 平均 PF | 平均期望 (R) | 强平 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0x（真实）** | **+534.0%** | **+363.9%** | **1.36** | **+0.176R** | 0 |
| **1.5x** | **+318.6%** | **+213.8%** | **1.25** | **+0.129R** | 0 |
| **2.0x（双倍）** | **+187.6%** | **+120.6%** | **1.16** | **+0.086R** | 0 |

---

## 4. TradingView 风格信号图（▲ 做多 / ▼ 做空 / `+` 盈利 / `−` 亏损）

- **交互式离线网页（强烈推荐直接用浏览器打开，支持缩放/拖拽/悬停详情/右侧点击跳转任意交易）**：
  - [tradingview_signals.html](file:///d:/tradeModel/reports/tradingview_signals.html)
- **高清静态 PNG 图（含最新实时 Binance K 线与 PDH/PDL/Asia 流动性线）**：
  - [tv_signals_BTCUSDT.png](file:///d:/tradeModel/reports/charts/tv_signals_BTCUSDT.png)
  - [tv_signals_ETHUSDT.png](file:///d:/tradeModel/reports/charts/tv_signals_ETHUSDT.png)
  - [tv_signals_SOLUSDT.png](file:///d:/tradeModel/reports/charts/tv_signals_SOLUSDT.png)
  - [tv_signals_BNBUSDT.png](file:///d:/tradeModel/reports/charts/tv_signals_BNBUSDT.png)
- **其他绩效图表**：
  - [portfolio_equity_drawdown.png](file:///d:/tradeModel/reports/charts/portfolio_equity_drawdown.png) | [per_asset_equity.png](file:///d:/tradeModel/reports/charts/per_asset_equity.png) | [monthly_returns_heatmap.png](file:///d:/tradeModel/reports/charts/monthly_returns_heatmap.png) | [trade_distribution_mfe_mae.png](file:///d:/tradeModel/reports/charts/trade_distribution_mfe_mae.png)
- **完整实验记录与配置**：
  - [backtest_plan.md](file:///d:/tradeModel/reports/backtest_plan.md) | [experiment_log.md](file:///d:/tradeModel/reports/experiment_log.md) | [experiment_log.csv](file:///d:/tradeModel/reports/experiment_log.csv) | [default.yaml](file:///d:/tradeModel/config/default.yaml) | [all_trades_6y.csv](file:///d:/tradeModel/reports/all_trades_6y.csv)

---

## 5. 常用命令

```powershell
# 实时扫描动态信号（无需 API Key）
python scripts/run_signals.py --once --equity 10000 --risk 0.01 --leverage 50

# 实时扫描并一键刷新 TradingView 交互网页和 PNG 图
python scripts/run_signals.py --once --chart --equity 10000 --risk 0.01 --leverage 50

# 持续后台监控（默认每 2 分钟扫描一次）
python scripts/run_signals.py --watch --equity 10000 --risk 0.01 --leverage 50 --poll 120

# 单独刷新 TradingView 信号图
python scripts/build_tv_chart.py
```
