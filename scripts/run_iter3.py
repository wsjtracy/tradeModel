"""Iteration 3: Hypothesis-driven test targeting fee-drag reduction + Elliott/Fib confluence.

Based on Iteration 2 findings:
  1. G1_4h15m_wave_only achieved OOS1 +0.011R (BTC +3.2%, PF 0.99, WR 40.0%, 0 liqs).
  2. G5_4h15m_fib_tp achieved best IS (-0.075R, BTC -4.2%) and strong OOS1 WR (40.3%).
  3. Fee+slippage drag on 0.5% SLs was ~0.15-0.18R per trade, flipping positive gross alpha negative.

Tests (IS: 2024-01 -> 2025-07, check OOS1: 2025-07 -> 2026-04; Holdout 2026-04 -> 2027-01 UNTOUCHED):
  - Wider SL floor (0.007, 0.0085, 0.010) with max_sl_pct=0.0135 (safe inside 50x ~1.6% liq)
  - Elliott Wave phase/confidence filtering + Fib target exit mode
  - 4H+15m, 4H+1h, and 1D+4h+15m TF combinations
  - Also prints gross expectancy (before fees/funding) to separate ALPHA from COST DRAG!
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


def eval_cfg(cfg: dict, feat_cache: dict, fund_cache: dict, symbols, s_t: str, e_t: str) -> dict:
    rets, pfs, exps, g_exps, dds, wrs, trs, liqs, shs, fees_l, drag_l = [], [], [], [], [], [], [], [], [], [], []
    for sym in symbols:
        feat = feat_cache[sym]
        fund = fund_cache[sym]
        sigs = generate_signals(feat, cfg["strategy"], cfg["risk"])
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
        fees_l.append(m["total_fees"])
        drag_l.append(m["cost_drag_pct"])
        if res.trades:
            gr = np.mean([(t.gross_pnl / max(t.risk_usd, 1e-9)) for t in res.trades])
        else:
            gr = 0.0
        g_exps.append(gr)
    return {
        "trades": int(sum(trs)),
        "btc_tr": trs[0],
        "eth_tr": trs[1],
        "avg_ret": round(float(np.mean(rets)), 2),
        "btc_ret": round(rets[0], 1),
        "eth_ret": round(rets[1], 1),
        "avg_pf": round(float(np.mean(pfs)), 2),
        "gross_exp_r": round(float(np.mean(g_exps)), 3),
        "net_exp_r": round(float(np.mean(exps)), 3),
        "avg_wr": round(float(np.mean(wrs)), 1),
        "max_dd": round(float(np.max(dds)), 1),
        "avg_sharpe": round(float(np.mean(shs)), 2),
        "fees": round(float(sum(fees_l)), 0),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    base_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = ["BTCUSDT", "ETHUSDT"]
    is_s, is_e = base_cfg["splits"]["in_sample_start"], base_cfg["splits"]["in_sample_end"]
    o1_s, o1_e = base_cfg["splits"]["oos1_start"], base_cfg["splits"]["oos1_end"]

    data, fund_cache = {}, {}
    for sym in symbols:
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["15m", "1h", "4h", "1d"])
        data[sym] = kmap
        fund_cache[sym] = fund

    # Feature caches
    caches = {}
    for tag, htf, ltf, mtf, d_lr, e_lr, i_lr in [
        ("4h_15m", "4h", "15m", "1d", 3, 3, 2),
        ("4h_1h", "4h", "1h", "1d", 3, 3, 2),
        ("1d_4h", "1d", "4h", "1d", 2, 2, 2),
    ]:
        c_tmp = copy.deepcopy(base_cfg["strategy"])
        c_tmp["htf"], c_tmp["ltf"], c_tmp["macro_tf"] = htf, ltf, mtf
        c_tmp["dow"]["left_bars"] = c_tmp["dow"]["right_bars"] = d_lr
        c_tmp["elliott"]["left_bars"] = c_tmp["elliott"]["right_bars"] = e_lr
        c_tmp["ict"]["left_bars"] = c_tmp["ict"]["right_bars"] = i_lr
        caches[tag] = {
            sym: build_mtf_features(data[sym][ltf], data[sym][htf], c_tmp, df_macro=data[sym][mtf], df_funding=fund_cache[sym])
            for sym in symbols
        }

    exps = [
        # --- Wave-only + Fib target + wider SL on 4h+15m ---
        ("W_fib_sl05", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("W_fib_sl07", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("W_fib_sl085", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("W_disc_fib_sl07", "4h_15m", {"htf_mode": "wave_only", "require_discount": True}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("W_rr25_sl07", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}),
        ("W_rr30_sl07", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "be_trigger_rr": 0.0}),
        ("W_pbe_sl07", "4h_15m", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "partial_be", "tp1_rr": 1.5, "tp2_rr": 3.0, "be_trigger_rr": 0.0}),
        ("W_conf05_fib", "4h_15m", {"htf_mode": "wave_only", "require_discount": False, "min_conf": 0.5}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("E_fib_sl07", "4h_15m", {"htf_mode": "either", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("E_fib_sl085", "4h_15m", {"htf_mode": "either", "require_discount": False}, {"min_sl_pct": 0.0085, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),

        # --- Higher LTF (4H + 1H) for ultra-low fee drag ---
        ("4h1h_W_fib_sl05", "4h_1h", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("4h1h_W_fib_sl08", "4h_1h", {"htf_mode": "wave_only", "require_discount": False}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("4h1h_E_fib_sl08", "4h_1h", {"htf_mode": "either", "require_discount": False}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("4h1h_D_rr25_sl08", "4h_1h", {"htf_mode": "dow_only", "require_discount": False}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}),
        ("4h1h_D_fib_sl08", "4h_1h", {"htf_mode": "dow_only", "require_discount": False}, {"min_sl_pct": 0.0080, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("4h1h_B_fib_sl07", "4h_1h", {"htf_mode": "both", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}),
        ("4h1h_D_rr20_sl07", "4h_1h", {"htf_mode": "dow_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.0, "be_trigger_rr": 0.0}),
        ("4h1h_D_rr30_sl07", "4h_1h", {"htf_mode": "dow_only", "require_discount": False}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "be_trigger_rr": 0.0}),
    ]

    is_rows, oos_rows = [], []
    for name, tag, st_u, rk_u, ex_u in exps:
        c = copy.deepcopy(base_cfg)
        c["strategy"]["htf"] = tag.split("_")[0]
        c["strategy"]["ltf"] = tag.split("_")[1]
        for k, v in st_u.items():
            if k == "min_conf":
                c["strategy"]["elliott"]["min_conf"] = v
            else:
                c["strategy"][k] = v
        c["risk"].update(rk_u)
        c["strategy"]["exit"].update(ex_u)
        im = eval_cfg(c, caches[tag], fund_cache, symbols, is_s, is_e)
        im["name"] = name
        is_rows.append(im)
        om = eval_cfg(c, caches[tag], fund_cache, symbols, o1_s, o1_e)
        om["name"] = name
        oos_rows.append(om)

    cols = ["name", "trades", "btc_tr", "eth_tr", "avg_ret", "btc_ret", "eth_ret", "avg_pf", "gross_exp_r", "net_exp_r", "avg_wr", "max_dd", "fees", "liqs"]
    df_is = pd.DataFrame(is_rows).sort_values("net_exp_r", ascending=False)
    df_oo = pd.DataFrame(oos_rows).sort_values("net_exp_r", ascending=False)

    print("\n" + "=" * 118)
    print("ITERATION 3 — IN-SAMPLE (2024-01 -> 2025-07) [GROSS vs NET EXPECTANCY]")
    print("=" * 118)
    print(df_is[cols].to_string(index=False))

    print("\n" + "=" * 118)
    print("ITERATION 3 — OOS1 VALIDATION (2025-07 -> 2026-04) [GROSS vs NET EXPECTANCY]")
    print("=" * 118)
    print(df_oo[cols].to_string(index=False))


if __name__ == "__main__":
    main()
