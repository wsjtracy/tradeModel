"""Plateau stability verification for 1H ICT Liquidity Sweep + Order-Flow Absorption (SW_abs_rr20).

Blind Holdout (2025-10 -> 2026-12) remains 100% LOCKED.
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


def eval_pair(cfg: dict, fc: dict, fund_c: dict, syms, s_t: str, e_t: str, n_days: int) -> dict:
    rets, pfs, exps, dds, wrs, trs, liqs, shs = [], [], [], [], [], [], [], []
    for sym in syms:
        sigs = generate_intraday_signals(fc[sym], cfg["strategy"], cfg["risk"])
        res = run_backtest(sym, fc[sym], sigs, fund_c[sym], cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
        m = compute_metrics(res)
        rets.append(m["net_return_pct"])
        pfs.append(m["profit_factor"])
        exps.append(m["expectancy_r"])
        dds.append(m["max_dd_pct"])
        wrs.append(m["win_rate_pct"])
        trs.append(m["trades"])
        liqs.append(m["liquidations"])
        shs.append(m["sharpe"])
    return {
        "tr": int(sum(trs)),
        "ret": round(float(np.mean(rets)), 1),
        "pf": round(float(np.mean(pfs)), 2),
        "expR": round(float(np.mean(exps)), 3),
        "wr": round(float(np.mean(wrs)), 1),
        "dd": round(float(np.max(dds)), 1),
        "sh": round(float(np.mean(shs)), 2),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    symbols = ["BTCUSDT", "ETHUSDT"]
    data, fund_c = {}, {}
    for sym in symbols:
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["1h", "4h"])
        data[sym] = kmap
        fund_c[sym] = fund

    base = copy.deepcopy(BASE_CFG)
    base["strategy"]["ltf"] = "1h"
    base["strategy"]["htf"] = "4h"
    base["strategy"]["intraday"]["roll_short"] = 6
    base["strategy"]["intraday"]["roll_long"] = 18
    base["strategy"]["archetype"] = "SWEEP_REV"
    base["strategy"]["pool_mode"] = "any"
    base["strategy"]["htf_filter"] = "none"
    base["strategy"]["require_absorb"] = True
    base["strategy"]["require_wick"] = True
    base["strategy"]["retest_frac"] = 0.25
    base["strategy"]["min_gap_bars"] = 2
    base["strategy"]["exit"]["mode"] = "single_rr"
    base["strategy"]["exit"]["tp2_rr"] = 2.0
    base["strategy"]["exit"]["max_hold_bars"] = 48
    base["risk"]["min_sl_pct"] = 0.0065
    base["risk"]["max_sl_pct"] = 0.0130

    fc = {sym: build_intraday_features(data[sym]["1h"], data[sym]["4h"], base["strategy"], df_funding=fund_c[sym]) for sym in symbols}

    sweeps = [
        ("pool_mode", ["any", "inst", "session"], lambda c, v: c["strategy"].__setitem__("pool_mode", v)),
        ("retest_frac", [0.10, 0.20, 0.25, 0.35, 0.45], lambda c, v: c["strategy"].__setitem__("retest_frac", v)),
        ("tp2_rr", [1.6, 1.8, 2.0, 2.2, 2.5, 3.0], lambda c, v: c["strategy"]["exit"].__setitem__("tp2_rr", v)),
        ("min_sl_pct", [0.0055, 0.0065, 0.0075, 0.0085], lambda c, v: c["risk"].__setitem__("min_sl_pct", v)),
        ("limit_expiry_bars", [2, 3, 4, 6], lambda c, v: c["strategy"]["entry"].__setitem__("limit_expiry_bars", v)),
        ("require_wick", [True, False], lambda c, v: c["strategy"].__setitem__("require_wick", v)),
        ("max_hold_bars", [24, 36, 48, 72], lambda c, v: c["strategy"]["exit"].__setitem__("max_hold_bars", v)),
    ]

    for pname, vals, setter in sweeps:
        print(f"\n--- Plateau: {pname} ---")
        rows = []
        for v in vals:
            c = copy.deepcopy(base)
            setter(c, v)
            im = eval_pair(c, fc, fund_c, symbols, IS_START, IS_END, DAYS_IS)
            om = eval_pair(c, fc, fund_c, symbols, OOS1_START, OOS1_END, DAYS_OOS1)
            rows.append({
                "val": str(v),
                "IS_tr": im["tr"], "IS_ret": im["ret"], "IS_pf": im["pf"], "IS_expR": im["expR"], "IS_wr": im["wr"],
                "O1_tr": om["tr"], "O1_ret": om["ret"], "O1_pf": om["pf"], "O1_expR": om["expR"], "O1_wr": om["wr"], "O1_dd": om["dd"],
                "liqs": im["liqs"] + om["liqs"],
            })
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
