"""Intraday Iteration 2: Optimize gross-to-net edge on the winning Elliott Wave + ICT/SMC signals.

Focuses strictly on:
  - IS (2021-01 -> 2024-07, 3.5Y)
  - OOS1 (2024-07 -> 2025-10, 1.25Y)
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
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["15m", "1h", "4h"])
        data[sym] = kmap
        fund_cache[sym] = fund

    # Build 15m+4h and 1h+4h feature caches
    c15 = copy.deepcopy(BASE_CFG["strategy"])
    c15["htf"], c15["ltf"] = "4h", "15m"
    feat_15m = {sym: build_intraday_features(data[sym]["15m"], data[sym]["4h"], c15, df_funding=fund_cache[sym]) for sym in symbols}

    c1h = copy.deepcopy(BASE_CFG["strategy"])
    c1h["htf"], c1h["ltf"] = "4h", "1h"
    c1h["intraday"]["roll_short"], c1h["intraday"]["roll_long"] = 6, 18
    feat_1h = {sym: build_intraday_features(data[sym]["1h"], data[sym]["4h"], c1h, df_funding=fund_cache[sym]) for sym in symbols}

    exps = [
        # --- 15m + 4H: Wider SL + higher R:R + Elliott Wave ---
        ("15m_IMP_w_sl085_rr25", "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 128}),
        ("15m_IMP_w_sl085_rr30", "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),
        ("15m_IMP_w_sl085_rr35", "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.5, "max_hold_bars": 192}),
        ("15m_IMP_w_sl100_rr30", "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {"min_sl_pct": 0.0100, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 192}),
        ("15m_IMP_w_sl085_fib",  "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "max_hold_bars": 192}),
        ("15m_IMP_w_er20_rr30",  "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave", "min_er": 0.20}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),
        ("15m_IMP_e_er25_rr30",  "15m", {"archetype": "IMPULSE_PB", "htf_filter": "ema", "min_er": 0.25}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),
        ("15m_IMP_w_gap8_rr30",  "15m", {"archetype": "IMPULSE_PB", "htf_filter": "wave", "min_gap_bars": 8}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),
        ("15m_SW_w_sl085_rr25",  "15m", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 128}),
        ("15m_SW_w_sl085_rr30",  "15m", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "wave"}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),
        ("15m_COMB_w_sl085_rr30","15m", {"archetype": "COMBINED", "pool_mode": "inst", "htf_filter": "wave", "er_trend_split": 0.25}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 3.0, "max_hold_bars": 160}),

        # --- 1H + 4H: Higher signal-to-noise, ~0.3-0.7 trades/day per pair ---
        ("1h_SW_any_none_rr20",  "1h", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.0, "max_hold_bars": 48}),
        ("1h_SW_any_wave_rr25",  "1h", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "wave", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("1h_SW_any_wave_fib",   "1h", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "wave", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.2, "max_hold_bars": 72}),
        ("1h_SW_inst_wave_rr25", "1h", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "wave", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("1h_IMP_wave_rr25",     "1h", {"archetype": "IMPULSE_PB", "htf_filter": "wave", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("1h_IMP_wave_fib",      "1h", {"archetype": "IMPULSE_PB", "htf_filter": "wave", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.2, "max_hold_bars": 72}),
        ("1h_IMP_ema_rr25",      "1h", {"archetype": "IMPULSE_PB", "htf_filter": "ema", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("1h_IMP_ema_fib",       "1h", {"archetype": "IMPULSE_PB", "htf_filter": "ema", "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.2, "max_hold_bars": 72}),
        ("1h_COMB_w_rr25",       "1h", {"archetype": "COMBINED", "pool_mode": "any", "htf_filter": "wave", "er_trend_split": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "single_rr", "tp2_rr": 2.5, "max_hold_bars": 48}),
        ("1h_COMB_w_fib",        "1h", {"archetype": "COMBINED", "pool_mode": "any", "htf_filter": "wave", "er_trend_split": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0065, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.2, "max_hold_bars": 72}),
        ("1h_COMB_w_sl085_fib",  "1h", {"archetype": "COMBINED", "pool_mode": "any", "htf_filter": "wave", "er_trend_split": 0.25, "min_gap_bars": 2}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0130}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.2, "max_hold_bars": 72}),
    ]

    is_rows, oos_rows = [], []
    for name, tf_k, st_u, rk_u, ex_u in exps:
        c = copy.deepcopy(BASE_CFG)
        c["strategy"]["ltf"] = tf_k
        c["strategy"].update(st_u)
        c["risk"].update(rk_u)
        c["strategy"]["exit"].update(ex_u)
        fc = feat_15m if tf_k == "15m" else feat_1h
        im = eval_cfg(c, fc, fund_cache, symbols, IS_START, IS_END, DAYS_IS)
        im["name"] = name
        is_rows.append(im)
        om = eval_cfg(c, fc, fund_cache, symbols, OOS1_START, OOS1_END, DAYS_OOS1)
        om["name"] = name
        oos_rows.append(om)

    cols = ["name", "trades", "tr_day", "avg_ret", "btc_ret", "eth_ret", "avg_pf", "gross_R", "net_R", "wr", "max_dd", "sharpe", "liqs"]
    print(f"\n{'='*118}\nITERATION 2 — IN-SAMPLE (2021-01 -> 2024-07, 3.5Y)\n{'='*118}")
    print(pd.DataFrame(is_rows).sort_values("net_R", ascending=False)[cols].to_string(index=False))
    print(f"\n{'='*118}\nITERATION 2 — OOS1 VALIDATION (2024-07 -> 2025-10, 1.25Y)\n{'='*118}")
    print(pd.DataFrame(oos_rows).sort_values("net_R", ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
