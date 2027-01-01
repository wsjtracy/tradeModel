"""Phase 3: ONE-SHOT Blind Holdout (2025-10 -> 2027-01) & Head-to-Head Verification:
  NEW Dynamic Champion (R6_kz_filter) vs PREVIOUS Fixed 2:1 Baseline (R0_FIXED_2R).
"""

from __future__ import annotations

import copy
import shutil
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import BacktestResult, TradeRecord, run_backtest
from src.backtest.metrics import compute_metrics, monte_carlo_bootstrap, trade_breakdown
from src.data.downloader import load_symbol_data
from src.research.visualize import (
    plot_monthly_heatmap,
    plot_per_asset_equity,
    plot_portfolio_equity_drawdown,
    plot_sample_trades,
    plot_trade_diagnostics,
)
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

DATA_DIR = ROOT / "data"
CFG_PATH = ROOT / "config" / "default.yaml"
CHAMP_PATH = ROOT / "reports" / "champion_candidate.yaml"
REPORT_DIR = ROOT / "reports"
CHART_DIR = REPORT_DIR / "charts"

SPLITS = {
    "in_sample_start": "2021-01-01",
    "in_sample_end": "2024-07-01",
    "oos1_start": "2024-07-01",
    "oos1_end": "2025-10-01",
    "holdout_start": "2025-10-01",
    "holdout_end": "2027-01-01",
}


def build_portfolio_equity(results: Dict[str, BacktestResult], initial_total: float = 10_000.0) -> pd.DataFrame:
    n_syms = len(results)
    per_sym = []
    for sym, res in results.items():
        if res.equity_curve.empty:
            continue
        s = res.equity_curve.set_index("datetime")["equity"].resample("1h").last().ffill()
        s = (s / res.initial_equity) * (initial_total / n_syms)
        s.name = sym
        per_sym.append(s)
    df = pd.concat(per_sym, axis=1).ffill().bfill()
    eq = df.sum(axis=1)
    return pd.DataFrame({"datetime": eq.index, "equity": eq.values})


def portfolio_summary(eq_df: pd.DataFrame, all_trades: List[TradeRecord], initial_eq: float = 10_000.0) -> dict:
    daily = eq_df.set_index("datetime")["equity"].resample("1D").last().dropna()
    fin = float(daily.iloc[-1])
    ret = (fin / initial_eq - 1.0) * 100.0
    days = max((daily.index[-1] - daily.index[0]).total_seconds() / 86400.0, 1.0)
    cagr = ((fin / initial_eq) ** (365.25 / days) - 1.0) * 100.0
    peaks = daily.cummax()
    max_dd = float(abs(((daily - peaks) / peaks).min()) * 100.0)
    dr = daily.pct_change().dropna()
    sharpe = float((dr.mean() / dr.std()) * np.sqrt(365.0)) if dr.std() > 1e-12 else 0.0
    dn = dr[dr < 0]
    sortino = float((dr.mean() / dn.std()) * np.sqrt(365.0)) if len(dn) > 2 and dn.std() > 1e-12 else 0.0
    calmar = cagr / max(max_dd, 0.01)

    pnls = np.array([t.net_pnl for t in all_trades]) if all_trades else np.array([])
    rs = np.array([t.r_multiple for t in all_trades]) if all_trades else np.array([])
    wr = float((pnls > 0).mean() * 100.0) if len(pnls) else 0.0
    gw = float(pnls[pnls > 0].sum()) if len(pnls) else 0.0
    gl = float(abs(pnls[pnls <= 0].sum())) if len(pnls) else 0.0
    pf = gw / gl if gl > 1e-9 else 0.0
    exp_r = float(rs.mean()) if len(rs) else 0.0
    return {
        "trades": len(all_trades),
        "tr_day": round(len(all_trades) / max(days, 1.0), 2),
        "net_ret_%": round(ret, 2),
        "cagr_%": round(cagr, 2),
        "max_dd_%": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "wr_%": round(wr, 1),
        "pf": round(pf, 2),
        "exp_R": round(exp_r, 3),
        "fees": round(float(sum(t.fees_paid for t in all_trades)), 0),
        "funding": round(float(sum(t.funding_pnl for t in all_trades)), 0),
        "gross": round(float(sum(t.gross_pnl for t in all_trades)), 0),
        "net": round(float(sum(t.net_pnl for t in all_trades)), 0),
        "liqs": int(sum(1 for t in all_trades if t.exit_reason == "LIQUIDATION")),
    }


def make_fixed_baseline(champ_cfg: dict) -> dict:
    b = copy.deepcopy(champ_cfg)
    b["strategy"]["sl_mode"] = "wick_atr"
    b["strategy"]["sl_atr_mult"] = 1.5
    b["strategy"]["use_session"] = False
    b["strategy"]["dynamic_tp"]["target_mode"] = "fixed"
    b["strategy"]["dynamic_tp"]["wave_tp_boost"] = 1.0
    b["strategy"]["exit"]["mode"] = "single_rr"
    b["strategy"]["exit"]["tp2_rr"] = 2.0
    b["strategy"]["exit"]["trail_activate_r"] = 0.0
    b["risk"]["min_sl_pct"] = 0.0065
    return b


def main() -> None:
    if CHAMP_PATH.exists():
        champ_cfg = yaml.safe_load(CHAMP_PATH.read_text(encoding="utf-8"))
        # Add symbols + splits metadata cleanly and lock into config/default.yaml
        champ_cfg["symbols"] = {"primary": ["BTCUSDT", "ETHUSDT"], "cross_asset": ["SOLUSDT", "BNBUSDT"]}
        champ_cfg["splits"] = SPLITS
        CFG_PATH.write_text(yaml.safe_dump(champ_cfg, sort_keys=False), encoding="utf-8")
    else:
        champ_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    fixed_cfg = make_fixed_baseline(champ_cfg)
    all_syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    htf, ltf = champ_cfg["strategy"]["htf"], champ_cfg["strategy"]["ltf"]

    feat_map, fund_map, kline_map = {}, {}, {}
    for sym in all_syms:
        kmap, fund = load_symbol_data(DATA_DIR, sym, [ltf, htf])
        feat_map[sym] = build_intraday_features(kmap[ltf], kmap[htf], champ_cfg["strategy"], df_funding=fund)
        fund_map[sym] = fund
        kline_map[sym] = kmap[ltf]

    sig_champ = {s: generate_intraday_signals(feat_map[s], champ_cfg["strategy"], champ_cfg["risk"]) for s in all_syms}
    sig_fixed = {s: generate_intraday_signals(feat_map[s], fixed_cfg["strategy"], fixed_cfg["risk"]) for s in all_syms}

    periods = [
        ("IS (2021-01→2024-07, 3.5Y)", SPLITS["in_sample_start"], SPLITS["in_sample_end"]),
        ("OOS1 (2024-07→2025-10, 1.25Y)", SPLITS["oos1_start"], SPLITS["oos1_end"]),
        ("BLIND HOLDOUT (2025-10→2027-01, 1.25Y)", SPLITS["holdout_start"], SPLITS["holdout_end"]),
        ("FULL 6Y (2021-01→2027-01)", SPLITS["in_sample_start"], SPLITS["holdout_end"]),
    ]

    full_champ: Dict[str, BacktestResult] = {}
    h2h_rows = []

    for p_name, s_t, e_t in periods:
        n_days = max((pd.Timestamp(e_t) - pd.Timestamp(s_t)).days, 1)
        c_rows, c_res_map, f_res_map = [], {}, {}
        for sym in all_syms:
            rc = run_backtest(sym, feat_map[sym], sig_champ[sym], fund_map[sym], champ_cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
            rf = run_backtest(sym, feat_map[sym], sig_fixed[sym], fund_map[sym], fixed_cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
            c_res_map[sym] = rc
            f_res_map[sym] = rf
            m = compute_metrics(rc)
            m["tr_day"] = round(m["trades"] / n_days, 2)
            c_rows.append(m)
            if p_name.startswith("FULL"):
                full_champ[sym] = rc

        print(f"\n{'='*118}\nDYNAMIC CHAMPION — {p_name}\n{'='*118}")
        cols = ["symbol", "trades", "tr_day", "net_return_pct", "max_dd_pct", "sharpe", "win_rate_pct", "payoff_ratio", "profit_factor", "expectancy_r", "total_fees", "liquidations"]
        print(pd.DataFrame(c_rows)[cols].to_string(index=False))

        for label, r_map, sub_syms in [
            ("BTC+ETH", c_res_map, ["BTCUSDT", "ETHUSDT"]),
            ("4SYM", c_res_map, all_syms),
        ]:
            eq_c = build_portfolio_equity({s: r_map[s] for s in sub_syms}, 10_000.0)
            tr_c = [t for s in sub_syms for t in r_map[s].trades]
            sc = portfolio_summary(eq_c, tr_c, 10_000.0)
            eq_f = build_portfolio_equity({s: f_res_map[s] for s in sub_syms}, 10_000.0)
            tr_f = [t for s in sub_syms for t in f_res_map[s].trades]
            sf = portfolio_summary(eq_f, tr_f, 10_000.0)
            h2h_rows.append({
                "period": p_name.split(" ")[0],
                "port": label,
                "F2R_ret%": sf["net_ret_%"], "DYN_ret%": sc["net_ret_%"],
                "F2R_sh": sf["sharpe"], "DYN_sh": sc["sharpe"],
                "F2R_pf": sf["pf"], "DYN_pf": sc["pf"],
                "F2R_wr%": sf["wr_%"], "DYN_wr%": sc["wr_%"],
                "F2R_dd%": sf["max_dd_%"], "DYN_dd%": sc["max_dd_%"],
                "DYN_tr": sc["trades"], "DYN_tr/d": sc["tr_day"], "DYN_liqs": sc["liqs"],
            })

    print(f"\n{'='*118}\nHEAD-TO-HEAD: PREVIOUS FIXED 2:1 (F2R) vs NEW DYNAMIC CHAMPION (DYN)\n{'='*118}")
    print(pd.DataFrame(h2h_rows).to_string(index=False))

    # Full 6Y Portfolios & Monte Carlo
    port_eq = build_portfolio_equity(full_champ, 10_000.0)
    port_trades = [t for r in full_champ.values() for t in r.trades]
    prim_res = {s: full_champ[s] for s in ["BTCUSDT", "ETHUSDT"]}
    prim_eq = build_portfolio_equity(prim_res, 10_000.0)
    prim_trades = [t for r in prim_res.values() for t in r.trades]

    print(f"\nDYNAMIC 2-ASSET (BTC+ETH) 6Y: {portfolio_summary(prim_eq, prim_trades, 10_000.0)}")
    print(f"Monte Carlo (BTC+ETH, 1000 runs): {monte_carlo_bootstrap(prim_trades, 20_000.0, 1000, 42)}")
    print(f"\nDYNAMIC 4-ASSET (ALL 4) 6Y: {portfolio_summary(port_eq, port_trades, 10_000.0)}")
    print(f"Monte Carlo (4-Asset, 1000 runs): {monte_carlo_bootstrap(port_trades, 40_000.0, 1000, 42)}")

    # Dynamic planned_rr distribution
    rr_vals = np.array([t.planned_rr for t in port_trades if t.planned_rr > 0], dtype=np.float64)
    print(f"\nDYNAMIC PLANNED R:R QUANTILES (proves per-trade adaptive targets!):")
    print(pd.Series(rr_vals).quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(2).to_string())

    # Year-by-year breakdown
    y_rows = []
    for yr in range(2021, 2027):
        ys, ye = f"{yr}-01-01", f"{yr + 1}-01-01"
        r_map, t_tot, w_list, liqs = {}, 0, [], 0
        for sym in all_syms:
            r = run_backtest(sym, feat_map[sym], sig_champ[sym], fund_map[sym], champ_cfg, initial_equity=10_000.0, start_time=ys, end_time=ye)
            m = compute_metrics(r)
            r_map[sym] = m["net_return_pct"]
            t_tot += m["trades"]
            if m["trades"] > 0:
                w_list.append(m["win_rate_pct"])
            liqs += m["liquidations"]
        y_rows.append({
            "year": yr,
            "trades_4s": t_tot,
            "tr_day": round(t_tot / 365.25, 2),
            "BTC_%": r_map["BTCUSDT"],
            "ETH_%": r_map["ETHUSDT"],
            "SOL_%": r_map["SOLUSDT"],
            "BNB_%": r_map["BNBUSDT"],
            "BTC+ETH_%": round(0.5 * (r_map["BTCUSDT"] + r_map["ETHUSDT"]), 2),
            "4SYM_%": round(float(np.mean(list(r_map.values()))), 2),
            "avg_WR": round(float(np.mean(w_list)), 1) if w_list else 0.0,
            "liqs": liqs,
        })
    print(f"\n{'='*118}\nYEAR-BY-YEAR BREAKDOWN — DYNAMIC CHAMPION (2021 -> 2026)\n{'='*118}")
    print(pd.DataFrame(y_rows).to_string(index=False))

    # Cost stress test
    s_rows = []
    for mult in (1.0, 1.5, 2.0):
        r2, r4, pfs, exps, liqs = [], [], [], [], 0
        for sym in all_syms:
            r = run_backtest(sym, feat_map[sym], sig_champ[sym], fund_map[sym], champ_cfg, initial_equity=10_000.0, cost_multiplier=mult, start_time=SPLITS["in_sample_start"], end_time=SPLITS["holdout_end"])
            m = compute_metrics(r)
            r4.append(m["net_return_pct"])
            if sym in ("BTCUSDT", "ETHUSDT"):
                r2.append(m["net_return_pct"])
            pfs.append(m["profit_factor"])
            exps.append(m["expectancy_r"])
            liqs += m["liquidations"]
        s_rows.append({"cost_mult": f"{mult:.1f}x", "BTC+ETH_%": round(float(np.mean(r2)), 1), "4SYM_%": round(float(np.mean(r4)), 1), "avg_PF": round(float(np.mean(pfs)), 2), "avg_exp_R": round(float(np.mean(exps)), 3), "liqs": liqs})
    print(f"\n{'='*118}\nCOST STRESS TEST — DYNAMIC CHAMPION (FULL 6Y)\n{'='*118}")
    print(pd.DataFrame(s_rows).to_string(index=False))

    print("\n--- Breakdown by Target Magnet (4 Assets, Full 6Y) ---")
    print(trade_breakdown(port_trades, "target_source").head(12).to_string())
    print("\n--- Breakdown by Exit Reason (4 Assets, Full 6Y) ---")
    print(trade_breakdown(port_trades, "exit_reason").to_string())
    print("\n--- Breakdown by Direction (4 Assets, Full 6Y) ---")
    print(trade_breakdown(port_trades, "direction").to_string())

    # Charts & trade CSV
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plot_portfolio_equity_drawdown(
        port_eq, SPLITS, CHART_DIR / "portfolio_equity_drawdown.png",
        title="6Y Dynamic Structural SL/TP 4-Asset Portfolio (2021-2026, 50x Isolated)",
    )
    plot_per_asset_equity(full_champ, SPLITS, CHART_DIR / "per_asset_equity.png")
    plot_monthly_heatmap(port_eq, CHART_DIR / "monthly_returns_heatmap.png")
    plot_trade_diagnostics(port_trades, CHART_DIR / "trade_distribution_mfe_mae.png")
    btc_ho = [t for t in full_champ["BTCUSDT"].trades if t.entry_time >= pd.Timestamp(SPLITS["holdout_start"], tz="UTC")]
    plot_sample_trades(kline_map["BTCUSDT"], btc_ho, CHART_DIR / "sample_trades_annotated.png")
    pd.DataFrame([t.__dict__ for t in port_trades]).to_csv(REPORT_DIR / "all_trades_6y.csv", index=False)
    print(f"\nSaved charts to {CHART_DIR} and trades CSV to {REPORT_DIR / 'all_trades_6y.csv'}")


if __name__ == "__main__":
    main()
