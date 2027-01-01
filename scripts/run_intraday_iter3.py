"""Intraday Iteration 3: Deep refinement & year-by-year stability of 1H Sweep + Wave/Fib models.

Still strictly IS (2021-01 -> 2024-07) and OOS1 (2024-07 -> 2025-10).
Blind Holdout (2025-10 -> 2026-12) remains completely LOCKED.
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_intraday_research import BASE_CFG, DAYS_IS, DAYS_OOS1, IS_END, IS_START, OOS1_END, OOS1_START
from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_metrics
from src.data.downloader import load_symbol_data
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

DATA_DIR = ROOT / "data"


def eval_cfg(cfg: dict, feat_cache: dict, fund_cache: dict, symbols, s_t: str, e_t: str, n_days: int) -> dict:
    rets, pfs, exps, g_exps, dds, wrs, trs, liqs, shs = [], [], [], [], [], [], [], [], []
    for sym in symbols:
        feat = feat_cache[sym]
        fund = fund_cache[sym]
        sigs = generate_intraday_signals(feat, cfg["strategy"], cfg["risk"])
        res = run_backtest(sym, feat, sigs, fund, cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
        m = compute_metrics(res)
        rets.append(m["net_return_pct"])
        pfs.append(m["profit_factor"])
        exps.append(m["expectancy_r"])
        dds.append(m["max_dd_pct"])
        wrs.append(m["win_rate_pct"])
        trs.append(m["trades"])
        liqs.append(m["liquidations"])
        shs.append(m["sharpe"])
        gr = float(np.mean([t.gross_pnl / max(t.risk_usd, 1e-9) for t in res.trades])) if res.trades else 0.0
        g_exps.append(gr)
    tot_tr = int(sum(trs))
    return {
        "trades": tot_tr,
        "tr_day": round(tot_tr / max(n_days * len(symbols), 1), 2),
        "avg_ret": round(float(np.mean(rets)), 1),
        "btc_ret": round(rets[0], 1),
        "eth_ret": round(rets[1], 1),
        "avg_pf": round(float(np.mean(pfs)), 2),
        "gross_R": round(float(np.mean(g_exps)), 3),
        "net_R": round(float(np.mean(exps)), 3),
        "wr": round(float(np.mean(wrs)), 1),
        "max_dd": round(float(np.max(dds)), 1),
        "sharpe": round(float(np.mean(shs)), 2),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    symbols = ["BTCUSDT", "ETHUSDT"]
    data, fund_cache = {}, {}
    for sym in symbols:
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["1h", "4h"])
        data[sym] = kmap
        fund_cache[sym] = fund

    c1h = copy.deepcopy(BASE_CFG["strategy"])
    c1h["htf"], c1h["ltf"] = "4h", "1h"
    c1h["intraday"]["roll_short"], c1h["intraday"]["roll_long"] = 6, 18
    feat_1h = {sym: build_intraday_features(data[sym]["1h"], data[sym]["4h"], c1h, df_funding=fund_cache[sym]) for sym in symbols}

    exps = [
        # Baseline winner from Iter 2
        ("BASE_SW_rr20_r25",   {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        # Test exit structure (R:R & fib_target)
        ("SW_rr15_r25",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 1.5, "max_hold_bars": 48}),
        ("SW_rr25_r25",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("SW_fib_r25",         {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.0, "max_hold_bars": 72}),
        ("SW_pbe_15_28",       {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.5, "tp2_rr": 2.8, "max_hold_bars": 72}),
        # Test wider SL (cut fee drag even further)
        ("SW_sl080_rr20",      {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_sl090_rr20",      {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0090, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_sl080_fib",       {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.0, "max_hold_bars": 72}),
        # Test deeper Maker limit retest (better entry price -> tighter risk + better RR)
        ("SW_r40_rr20",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.40, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_r50_rr20",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.50, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_r10_rr20",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.10, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        # Test wick/absorb/delta/discount filters
        ("SW_abs_rr20",        {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "require_absorb": True, "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_delta_rr20",      {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "use_delta_align": True, "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_disc_rr20",       {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "disc", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_nowick_rr20",     {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "require_wick": False, "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        # Test session / inst pool
        ("SW_inst_none_rr20",  {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_sess_none_rr20",  {"archetype": "SESSION_SWEEP", "use_session": True, "htf_filter": "none", "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        # Combine best SWEEP_REV + best IMPULSE_PB on 1H
        ("SW_any_sl080_r40",   {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.40, "min_gap_bars": 2}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_any_sl080_r50",   {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "retest_frac": 0.50, "min_gap_bars": 2}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("SW_any_sl080_nowick",{"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "require_wick": False, "retest_frac": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
    ]

    is_rows, oos_rows = [], []
    for name, st_u, rk_u, ex_u in exps:
        c = copy.deepcopy(BASE_CFG)
        c["strategy"]["ltf"] = "1h"
        c["strategy"].update(st_u)
        c["risk"].update(rk_u)
        c["strategy"]["exit"].update(ex_u)
        im = eval_cfg(c, feat_1h, fund_cache, symbols, IS_START, IS_END, DAYS_IS)
        im["name"] = name
        is_rows.append(im)
        om = eval_cfg(c, feat_1h, fund_cache, symbols, OOS1_START, OOS1_END, DAYS_OOS1)
        om["name"] = name
        oos_rows.append(om)

    cols = ["name", "trades", "tr_day", "avg_ret", "btc_ret", "eth_ret", "avg_pf", "gross_R", "net_R", "wr", "max_dd", "sharpe", "liqs"]
    df_is = pd.DataFrame(is_rows)
    df_oo = pd.DataFrame(oos_rows)
    # Combined rank: average of IS net_R and OOS1 net_R
    comb = df_is[["name", "trades", "tr_day", "avg_ret", "avg_pf", "net_R", "gross_R", "wr"]].merge(
        df_oo[["name", "trades", "avg_ret", "avg_pf", "net_R", "gross_R", "wr"]], on="name", suffixes=("_IS", "_O1")
    )
    comb["both_R"] = ((comb["net_R_IS"] + comb["net_R_O1"]) / 2.0).round(3)
    comb = comb.sort_values("both_R", ascending=False)

    print(f"\n{'='*118}\nITERATION 3 — 1H LIQUIDITY SWEEP REFINEMENT (IS + OOS1 JOINT VIEW)\n{'='*118}")
    print(comb.to_string(index=False))

    print(f"\n{'='*118}\nITERATION 3 — DETAILED IS (2021-01 -> 2024-07)\n{'='*118}")
    print(df_is.sort_values("net_R", ascending=False)[cols].head(8).to_string(index=False))
    print(f"\n{'='*118}\nITERATION 3 — DETAILED OOS1 (2024-07 -> 2025-10)\n{'='*118}")
    print(df_oo.sort_values("net_R", ascending=False)[cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
