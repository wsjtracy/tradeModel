"""Parameter plateau stability check on IS + OOS1 for the 4H+1H Wave+Fib+ICT/SMC model.

Holdout (2026-04-01 -> 2027-01-01) remains completely untouched!
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_metrics
from src.data.downloader import load_symbol_data
from src.strategy.mtf_engine import build_mtf_features, generate_signals

DATA_DIR = ROOT / "data"
CFG_PATH = ROOT / "config" / "default.yaml"


def eval_pair(cfg: dict, feat_cache: dict, fund_cache: dict, symbols, s_t: str, e_t: str) -> dict:
    rets, pfs, exps, dds, wrs, trs, liqs = [], [], [], [], [], [], []
    for sym in symbols:
        sigs = generate_signals(feat_cache[sym], cfg["strategy"], cfg["risk"])
        res = run_backtest(sym, feat_cache[sym], sigs, fund_cache[sym], cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
        m = compute_metrics(res)
        rets.append(m["net_return_pct"])
        pfs.append(m["profit_factor"])
        exps.append(m["expectancy_r"])
        dds.append(m["max_dd_pct"])
        wrs.append(m["win_rate_pct"])
        trs.append(m["trades"])
        liqs.append(m["liquidations"])
    return {
        "trades": int(sum(trs)),
        "avg_ret": round(float(np.mean(rets)), 1),
        "btc_ret": round(rets[0], 1),
        "eth_ret": round(rets[1], 1),
        "avg_pf": round(float(np.mean(pfs)), 2),
        "exp_r": round(float(np.mean(exps)), 3),
        "wr": round(float(np.mean(wrs)), 1),
        "max_dd": round(float(np.max(dds)), 1),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    base = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    base["strategy"]["htf"] = "4h"
    base["strategy"]["ltf"] = "1h"
    base["strategy"]["htf_mode"] = "wave_only"
    base["strategy"]["use_macro_filter"] = False
    base["strategy"]["require_discount"] = False
    base["strategy"]["exit"]["mode"] = "fib_target"
    base["strategy"]["exit"]["tp1_rr"] = 1.8
    base["strategy"]["exit"]["tp1_close_pct"] = 0.5
    base["strategy"]["exit"]["tp2_rr"] = 3.5
    base["strategy"]["exit"]["be_trigger_rr"] = 0.0
    base["risk"]["min_sl_pct"] = 0.0065
    base["risk"]["max_sl_pct"] = 0.0135

    symbols = ["BTCUSDT", "ETHUSDT"]
    is_s, is_e = base["splits"]["in_sample_start"], base["splits"]["in_sample_end"]
    o1_s, o1_e = base["splits"]["oos1_start"], base["splits"]["oos1_end"]

    data, fund_cache = {}, {}
    for sym in symbols:
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["1h", "4h", "1d"])
        data[sym] = kmap
        fund_cache[sym] = fund

    feat_cache = {
        sym: build_mtf_features(data[sym]["1h"], data[sym]["4h"], base["strategy"], df_macro=data[sym]["1d"], df_funding=fund_cache[sym])
        for sym in symbols
    }

    sweeps = [
        ("min_sl_pct", [0.0045, 0.0055, 0.0065, 0.0075, 0.0085], lambda c, v: c["risk"].__setitem__("min_sl_pct", v)),
        ("tp1_rr", [1.4, 1.6, 1.8, 2.0, 2.2], lambda c, v: c["strategy"]["exit"].__setitem__("tp1_rr", v)),
        ("tp2_rr", [2.8, 3.2, 3.5, 4.0, 4.5], lambda c, v: c["strategy"]["exit"].__setitem__("tp2_rr", v)),
        ("sl_buffer_atr", [0.10, 0.20, 0.25, 0.35], lambda c, v: c["strategy"]["entry"].__setitem__("sl_buffer_atr", v)),
        ("limit_expiry_bars", [4, 6, 8, 12], lambda c, v: c["strategy"]["entry"].__setitem__("limit_expiry_bars", v)),
        ("cooldown_bars", [2, 4, 6], lambda c, v: c["strategy"]["exit"].__setitem__("cooldown_bars", v)),
        ("allowed_phases", [["W2_RETRACE", "W3_IMPULSE", "W4_RETRACE"], ["W2_RETRACE", "W4_RETRACE"], ["W2_RETRACE"], ["W2_RETRACE", "W3_IMPULSE", "W4_RETRACE", "W5_EXTENDED"]], lambda c, v: c["strategy"]["elliott"].__setitem__("allowed_phases", v)),
    ]

    for param, vals, setter in sweeps:
        print(f"\n--- Plateau: {param} ---")
        rows = []
        for v in vals:
            c = copy.deepcopy(base)
            setter(c, v)
            im = eval_pair(c, feat_cache, fund_cache, symbols, is_s, is_e)
            om = eval_pair(c, feat_cache, fund_cache, symbols, o1_s, o1_e)
            rows.append({
                "value": str(v),
                "IS_tr": im["trades"],
                "IS_ret": im["avg_ret"],
                "IS_pf": im["avg_pf"],
                "IS_expR": im["exp_r"],
                "IS_wr": im["wr"],
                "OOS1_tr": om["trades"],
                "OOS1_ret": om["avg_ret"],
                "OOS1_pf": om["avg_pf"],
                "OOS1_expR": om["exp_r"],
                "OOS1_wr": om["wr"],
                "OOS1_dd": om["max_dd"],
                "liqs": im["liqs"] + om["liqs"],
            })
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
