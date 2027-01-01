"""Iteration 1: Baseline MTF Backtest & Deep Trade Diagnostics (IS ONLY: 2024-01 to 2025-06)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_metrics, trade_breakdown, trades_to_df
from src.data.downloader import load_symbol_data
from src.strategy.mtf_engine import build_mtf_features, generate_signals

DATA_DIR = ROOT / "data"
CFG_PATH = ROOT / "config" / "default.yaml"


def run_combo(name: str, cfg: dict, htf: str, ltf: str, use_macro: bool = False) -> None:
    c = copy.deepcopy(cfg)
    c["strategy"]["htf"] = htf
    c["strategy"]["ltf"] = ltf
    c["strategy"]["use_macro_filter"] = use_macro
    is_start = c["splits"]["in_sample_start"]
    is_end = c["splits"]["in_sample_end"]

    print(f"\n{'='*80}")
    print(f"BASELINE COMBO: {name} | IS: {is_start} -> {is_end}")
    print(f"{'='*80}")

    all_trades = []
    rows = []
    for sym in c["strategy"].get("symbols", ["BTCUSDT", "ETHUSDT"]):
        tfs = list({htf, ltf, "1d"})
        kmap, fund = load_symbol_data(DATA_DIR, sym, tfs)
        df_macro = kmap["1d"] if use_macro else None
        feat = build_mtf_features(kmap[ltf], kmap[htf], c["strategy"], df_macro=df_macro, df_funding=fund)
        sigs = generate_signals(feat, c["strategy"], c["risk"])
        res = run_backtest(sym, feat, sigs, fund, c, initial_equity=10_000.0, start_time=is_start, end_time=is_end)
        m = compute_metrics(res)
        rows.append(m)
        all_trades.extend(res.trades)

    df_m = pd.DataFrame(rows)
    cols = [
        "symbol", "trades", "net_return_pct", "max_dd_pct", "sharpe", "win_rate_pct",
        "profit_factor", "expectancy_r", "payoff_ratio", "total_fees", "total_funding",
        "gross_pnl", "cost_drag_pct", "liquidations", "fill_rate_pct",
    ]
    print(df_m[cols].to_string(index=False))

    if all_trades:
        tdf = trades_to_df(all_trades)
        print("\n--- By Wave Phase ---")
        print(trade_breakdown(all_trades, "wave_phase").to_string())
        print("\n--- By Trigger Type ---")
        print(trade_breakdown(all_trades, "trigger_type").to_string())
        print("\n--- By Direction ---")
        print(trade_breakdown(all_trades, "direction").to_string())
        print("\n--- By Exit Reason ---")
        print(trade_breakdown(all_trades, "exit_reason").to_string())
        print("\n--- MFE / MAE Quantiles (R) ---")
        print(tdf[["r_multiple", "mfe_r", "mae_r", "sl_pct", "bars_held"]].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_string())


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    run_combo("A: 4H (Dow+EW+Fib) + 15m (ICT/SMC)", cfg, "4h", "15m", use_macro=False)
    run_combo("B: 1H (Dow+EW+Fib) + 5m (ICT/SMC)", cfg, "1h", "5m", use_macro=False)
    run_combo("C: 1D+4H (Macro+Dow+EW+Fib) + 15m (ICT/SMC)", cfg, "4h", "15m", use_macro=True)


if __name__ == "__main__":
    main()
