"""Iteration 2: Systematic Hypothesis-Driven IS Research (BTC + ETH).

Tests compact, interpretable structural hypotheses on In-Sample (2024-01 -> 2025-07)
and reports OOS1 (2025-07 -> 2026-04) ONLY for top IS candidates.
Blind Holdout (2026-04 -> 2027-01) is NEVER touched here.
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


def eval_config(cfg: dict, feat_cache: dict, fund_cache: dict, symbols, start_t: str, end_t: str) -> dict:
    rets, pfs, exps, dds, wrs, trs, liqs, shs = [], [], [], [], [], [], [], []
    for sym in symbols:
        feat = feat_cache[sym]
        fund = fund_cache[sym]
        sigs = generate_signals(feat, cfg["strategy"], cfg["risk"])
        res = run_backtest(sym, feat, sigs, fund, cfg, initial_equity=10_000.0, start_time=start_t, end_time=end_t)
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
        "trades": int(sum(trs)),
        "btc_tr": trs[0],
        "eth_tr": trs[1],
        "avg_ret": round(float(np.mean(rets)), 2),
        "btc_ret": round(rets[0], 1),
        "eth_ret": round(rets[1], 1),
        "avg_pf": round(float(np.mean(pfs)), 2),
        "avg_exp_r": round(float(np.mean(exps)), 3),
        "avg_wr": round(float(np.mean(wrs)), 1),
        "max_dd": round(float(np.max(dds)), 1),
        "avg_sharpe": round(float(np.mean(shs)), 2),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    base_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = ["BTCUSDT", "ETHUSDT"]
    is_s, is_e = base_cfg["splits"]["in_sample_start"], base_cfg["splits"]["in_sample_end"]
    o1_s, o1_e = base_cfg["splits"]["oos1_start"], base_cfg["splits"]["oos1_end"]

    # Load data once
    data = {}
    fund_cache = {}
    for sym in symbols:
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["15m", "1h", "4h", "1d"])
        data[sym] = kmap
        fund_cache[sym] = fund

    # Build feature caches for key TF pairs
    tf_pairs = [
        ("4h_15m", "4h", "15m", "1d"),
        ("1h_15m", "1h", "15m", "4h"),
    ]
    feat_caches = {}
    for tag, htf, ltf, mtf in tf_pairs:
        c_tmp = copy.deepcopy(base_cfg["strategy"])
        c_tmp["htf"] = htf
        c_tmp["ltf"] = ltf
        c_tmp["macro_tf"] = mtf
        feat_caches[tag] = {
            sym: build_mtf_features(data[sym][ltf], data[sym][htf], c_tmp, df_macro=data[sym][mtf], df_funding=fund_cache[sym])
            for sym in symbols
        }

    # Define compact hypothesis matrix
    experiments = [
        # --- Group 1: Fixed SL-before-liq baseline + HTF mode ---
        ("G1_4h15m_both_base", "4h_15m", {"htf_mode": "both", "use_macro_filter": False, "require_discount": True}, {"min_sl_pct": 0.0030, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G1_4h15m_dow_only", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": True}, {"min_sl_pct": 0.0030, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G1_4h15m_wave_only", "4h_15m", {"htf_mode": "wave_only", "use_macro_filter": False, "require_discount": True}, {"min_sl_pct": 0.0030, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G1_4h15m_either", "4h_15m", {"htf_mode": "either", "use_macro_filter": False, "require_discount": True}, {"min_sl_pct": 0.0030, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),

        # --- Group 2: Macro filter + Discount off/on ---
        ("G2_4h15m_both_macro", "4h_15m", {"htf_mode": "both", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G2_4h15m_dow_macro", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G2_4h15m_dow_nodisc", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": False}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G2_4h15m_both_nodisc", "4h_15m", {"htf_mode": "both", "use_macro_filter": False, "require_discount": False}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0130}, {"mode": "partial_be", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),

        # --- Group 3: Wider SL (reduce fee drag & micro-noise) ---
        ("G3_4h15m_minSL60", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0060, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G3_4h15m_minSL70", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0070, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G3_4h15m_both_minSL60", "4h_15m", {"htf_mode": "both", "use_macro_filter": True, "require_discount": False}, {"min_sl_pct": 0.0060, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),

        # --- Group 4: Entry types (market vs limit ob_edge vs fvg_edge vs killzone) ---
        ("G4_4h15m_market", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "market", "entry_depth": "fvg_ce"}),
        ("G4_4h15m_ob_edge", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "ob_edge"}),
        ("G4_4h15m_fvg_edge", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_edge"}),
        ("G4_4h15m_kz_only", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": True, "use_killzones": True}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G4_4h15m_sweep_only", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": True, "require_sweep": True}, {"min_sl_pct": 0.0040, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),

        # --- Group 5: Exit R:R sweep ---
        ("G5_4h15m_rr20", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.0, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G5_4h15m_rr30", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G5_4h15m_rr40", "4h_15m", {"htf_mode": "dow_only", "use_macro_filter": False, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 4.0, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G5_4h15m_fib_tp", "4h_15m", {"htf_mode": "either", "use_macro_filter": False, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "fib_target", "tp1_rr": 1.8, "tp2_rr": 3.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),

        # --- Group 6: 1H + 15m ---
        ("G6_1h15m_both", "1h_15m", {"htf_mode": "both", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G6_1h15m_dow_macro", "1h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": True}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 2.5, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G6_1h15m_dow_nodisc", "1h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "be_trigger_rr": 0.0}, {"order_type": "limit", "entry_depth": "fvg_ce"}),
        ("G6_1h15m_market_rr30", "1h_15m", {"htf_mode": "dow_only", "use_macro_filter": True, "require_discount": False}, {"min_sl_pct": 0.0050, "max_sl_pct": 0.0135}, {"mode": "single_rr", "tp2_rr": 3.0, "be_trigger_rr": 0.0}, {"order_type": "market", "entry_depth": "fvg_ce"}),
    ]

    results = []
    for name, tf_tag, st_upd, rk_upd, ex_upd, en_upd in experiments:
        c = copy.deepcopy(base_cfg)
        for k, v in st_upd.items():
            if k in ("use_killzones", "require_sweep", "require_fvg_fresh"):
                c["strategy"]["ict"][k] = v
            else:
                c["strategy"][k] = v
        c["risk"].update(rk_upd)
        c["strategy"]["exit"].update(ex_upd)
        c["strategy"]["entry"].update(en_upd)
        m = eval_config(c, feat_caches[tf_tag], fund_cache, symbols, is_s, is_e)
        m["name"] = name
        m["_cfg"] = c
        m["_tf_tag"] = tf_tag
        results.append(m)

    df_res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    df_res = df_res.sort_values("avg_exp_r", ascending=False)
    print(f"\n{'='*110}")
    print(f"ITERATION 2 — IN-SAMPLE (2024-01 -> 2025-07) RANKED BY AVG EXPECTANCY (R)")
    print(f"{'='*110}")
    cols = ["name", "trades", "btc_tr", "eth_tr", "avg_ret", "btc_ret", "eth_ret", "avg_pf", "avg_exp_r", "avg_wr", "max_dd", "avg_sharpe", "liqs"]
    print(df_res[cols].to_string(index=False))

    # Check top 5 on OOS1
    top_names = df_res["name"].head(5).tolist()
    print(f"\n{'='*110}")
    print(f"OOS1 VALIDATION (2025-07 -> 2026-04) — TOP 5 IS CANDIDATES")
    print(f"{'='*110}")
    oos_rows = []
    for r in results:
        if r["name"] in top_names:
            om = eval_config(r["_cfg"], feat_caches[r["_tf_tag"]], fund_cache, symbols, o1_s, o1_e)
            om["name"] = r["name"]
            oos_rows.append(om)
    print(pd.DataFrame(oos_rows)[cols].sort_values("avg_exp_r", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
