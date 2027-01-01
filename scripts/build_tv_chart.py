"""Build Multi-Timeframe TradingView-style interactive HTML + static PNG charts for all 13 coins.

- Majors (BTC/ETH/SOL/BNB): 1H+4H (主力日内) + 4H+1D (A++狙击)
- Altcoins (ZEC/HYPE/ADA/NEAR/INJ/SUI/WLD/KAITO/DOGE): 15M+1H (山寨短线) + 1H+4H (主力日内) + 4H+1D (A++狙击)
"""

from __future__ import annotations

import copy
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.data.downloader import load_symbol_data
from src.data.live_feed import fetch_klines_paginated, fetch_recent_funding, fetch_recent_klines
from src.live.monitor import get_symbol_profiles
from src.research.tv_chart import attach_htf_overlays, build_interactive_tv_html, render_static_tv_png
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

DATA_DIR = ROOT / "data"
CFG_PATH = ROOT / "config" / "default.yaml"
REPORT_DIR = ROOT / "reports"
CHART_DIR = REPORT_DIR / "charts"


def _merge_live(df_hist: pd.DataFrame, df_live: pd.DataFrame) -> pd.DataFrame:
    if df_hist is None or df_hist.empty:
        return df_live
    if df_live is None or df_live.empty:
        return df_hist
    return pd.concat([df_hist, df_live], ignore_index=True).drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)


def _fetch_chart_bundle(sym: str, need_15m: bool, use_live: bool) -> Dict[str, Any]:
    kmap: Dict[str, pd.DataFrame] = {}
    fund = pd.DataFrame()
    # Try local cache first for 1h/4h/1d/funding if present
    for tf in ("1h", "4h", "1d"):
        p = DATA_DIR / f"{sym}_{tf}.pkl"
        if p.exists():
            kmap[tf] = pd.read_pickle(p).iloc[-2500:].reset_index(drop=True)
    pf = DATA_DIR / f"{sym}_funding.pkl"
    if pf.exists():
        fund = pd.read_pickle(pf).iloc[-1000:].reset_index(drop=True)

    if use_live:
        try:
            if need_15m:
                kmap["15m"] = fetch_klines_paginated(sym, interval="15m", total_bars=2500)
            kmap["1h"] = _merge_live(kmap.get("1h"), fetch_recent_klines(sym, interval="1h", limit=1000))
            kmap["4h"] = _merge_live(kmap.get("4h"), fetch_recent_klines(sym, interval="4h", limit=600))
            kmap["1d"] = _merge_live(kmap.get("1d"), fetch_recent_klines(sym, interval="1d", limit=300))
            live_f = fetch_recent_funding(sym, limit=500)
            if not live_f.empty:
                fund = pd.concat([fund, live_f], ignore_index=True).drop_duplicates("funding_time", keep="last").sort_values("funding_time").reset_index(drop=True)
        except Exception as exc:
            print(f"  [warn] live fetch partial/failed for {sym}: {exc}")

    return {"symbol": sym, "kmap": kmap, "funding": fund}


def build_all_tv_charts(use_live: bool = True, max_history_bars: int = 2500) -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = cfg["symbols"]["primary"] + cfg["symbols"]["cross_asset"]
    sym_meta = {s: get_symbol_profiles(cfg, s) for s in symbols}

    print(f"Fetching live multi-timeframe data for {len(symbols)} coins...")
    bundles: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {
            pool.submit(_fetch_chart_bundle, s, any(p["ltf"] == "15m" for p in sym_meta[s][1]), use_live): s
            for s in symbols
        }
        for fut in as_completed(futs):
            b = fut.result()
            bundles[b["symbol"]] = b

    html_payload: Dict[str, Any] = {"symbols": {}}
    png_jobs: List[Dict[str, Any]] = []
    png_count = 0

    for sym in symbols:
        is_major, profiles = sym_meta[sym]
        kmap = bundles[sym]["kmap"]
        fund = bundles[sym]["funding"]
        html_payload["symbols"][sym] = {"is_major": is_major, "timeframes": {}}

        for prof in profiles:
            tf_label = prof["label"]
            ltf = prof["ltf"]
            htf = prof["htf"]
            role = prof["role"]
            chart_bars = int(prof.get("chart_bars", 360))
            if ltf not in kmap or htf not in kmap or kmap[ltf].empty or kmap[htf].empty:
                print(f"  [skip] {sym} {tf_label}: missing data")
                continue

            c = copy.deepcopy(cfg)
            c["strategy"]["ltf"] = ltf
            c["strategy"]["htf"] = htf

            feat = build_intraday_features(kmap[ltf], kmap[htf], c["strategy"], df_funding=fund)
            sigs = generate_intraday_signals(feat, c["strategy"], c["risk"])
            res = run_backtest(sym, feat, sigs, fund, c, initial_equity=10_000.0)

            sub_feat = feat.iloc[-max_history_bars:].reset_index(drop=True)
            dt_to_idx = {ts: i for i, ts in enumerate(sub_feat["datetime"])}
            t_min = sub_feat["datetime"].iloc[0]

            def _fidx(ts_val: pd.Timestamp) -> int:
                if ts_val in dt_to_idx:
                    return dt_to_idx[ts_val]
                return int(np.clip(sub_feat["datetime"].searchsorted(ts_val, side="left"), 0, len(sub_feat) - 1))

            decimals = 6 if float(sub_feat["close"].iloc[-1]) < 1 else 4
            candles = [
                [
                    str(r.datetime)[:16],
                    round(float(r.open), decimals),
                    round(float(r.high), decimals),
                    round(float(r.low), decimals),
                    round(float(r.close), decimals),
                    round(float(r.volume), 2),
                ]
                for r in sub_feat.itertuples()
            ]

            trades_dict_full = [t.__dict__ for t in res.trades]
            trades_json: List[Dict[str, Any]] = []
            for t in res.trades:
                if t.exit_time < t_min:
                    continue
                tp2 = t.tp2_price if not np.isnan(t.tp2_price) else (t.entry_price + t.direction * 2.0 * abs(t.entry_price - t.stop_price))
                d_val = int(t.direction)
                ep_v = float(t.entry_price)
                ex_v = float(t.exit_price)
                sl_v = float(t.stop_price)
                tp2_v = float(tp2)
                trades_json.append({
                    "dir": d_val,
                    "ei": _fidx(t.entry_time),
                    "xi": _fidx(t.exit_time),
                    "et": str(t.entry_time)[:16],
                    "xt": str(t.exit_time)[:16],
                    "entry": round(ep_v, decimals),
                    "exit": round(ex_v, decimals),
                    "sl": round(sl_v, decimals),
                    "tp1": round(float(t.tp1_price), decimals) if not np.isnan(t.tp1_price) else None,
                    "tp2": round(tp2_v, decimals),
                    "pct": round(((ex_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "sl_pct": round(((sl_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "tp_pct": round(((tp2_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "rr": round(float(t.planned_rr), 2),
                    "src": str(t.target_source),
                    "trig": str(t.trigger_type),
                    "phase": str(t.wave_phase),
                    "reason": str(t.exit_reason),
                    "r": round(float(t.r_multiple), 3),
                    "pnl": round(float(t.net_pnl), 2),
                })

            last_f = feat.iloc[-1]
            dow_s = "BULL" if last_f["htf_dow_trend"] > 0 else ("BEAR" if last_f["htf_dow_trend"] < 0 else "RNG")
            levels = {
                "pdh": None if pd.isna(last_f["pdh"]) else float(last_f["pdh"]),
                "pdl": None if pd.isna(last_f["pdl"]) else float(last_f["pdl"]),
                "asia_hi": None if pd.isna(last_f["asia_hi"]) else float(last_f["asia_hi"]),
                "asia_lo": None if pd.isna(last_f["asia_lo"]) else float(last_f["asia_lo"]),
                "dow": dow_s,
                "wave_phase": str(last_f["htf_wave_phase"]),
            }

            recent_n = int(prof.get("recent_bars", 4))
            last_px = float(sub_feat["close"].iloc[-1])
            pending_list: List[Dict[str, Any]] = []
            for idx in sigs.iloc[-recent_n:].index[sigs.iloc[-recent_n:]["signal_dir"] != 0]:
                sr = sigs.loc[idx]
                sd = int(sr["signal_dir"])
                ep_v = float(sr["entry_price"])
                sl_v = float(sr["stop_price"])
                tp2_v = float(sr["tp2_price"]) if pd.notna(sr["tp2_price"]) else (ep_v + sd * 2.0 * abs(ep_v - sl_v))
                rr_v = float(sr["planned_rr"]) if pd.notna(sr["planned_rr"]) else 2.0
                pending_list.append({
                    "status": "PENDING",
                    "dir": sd,
                    "entry": round(ep_v, decimals),
                    "entry_price": round(ep_v, decimals),
                    "last_px": round(last_px, decimals),
                    "dist_pct": round(((last_px - ep_v) / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "sl": round(sl_v, decimals),
                    "stop_price": round(sl_v, decimals),
                    "tp2": round(tp2_v, decimals),
                    "tp2_price": round(tp2_v, decimals),
                    "sl_pct": round(((sl_v - ep_v) * sd / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "tp_pct": round(((tp2_v - ep_v) * sd / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "rr": round(rr_v, 2),
                    "planned_rr": round(rr_v, 2),
                    "src": str(sr["target_source"]),
                })

            html_payload["symbols"][sym]["timeframes"][tf_label] = {
                "desc": role,
                "candles": candles,
                "trades": trades_json,
                "pending": pending_list,
                "levels": levels,
            }

            png_path = CHART_DIR / f"tv_signals_{sym}_{ltf}.png"
            png_jobs.append({
                "sym": sym,
                "tf_label": tf_label,
                "tf_desc": role,
                "sub_feat": sub_feat,
                "trades_full": trades_dict_full,
                "pending_list": pending_list,
                "levels": levels,
                "chart_bars": chart_bars,
                "png_path": png_path,
            })

        tfs_done = ", ".join(html_payload["symbols"][sym]["timeframes"].keys())
        print(f"  [{sym:9s}] {'主流' if is_major else '山寨'} | TFs: {tfs_done}")

    # Compute HTF overlays once across all timeframes before rendering PNGs & HTML
    attach_htf_overlays(html_payload)
    for job in png_jobs:
        sym = job["sym"]
        tf_label = job["tf_label"]
        tfs_dict = html_payload["symbols"][sym]["timeframes"]
        tf_obj = tfs_dict[tf_label]
        status_lines = []
        role_en_map = {"A++狙击": "A++ Sniper", "主力日内": "Intraday", "山寨短线": "Alt Scalp"}
        for k in ("4H+1D", "1H+4H", "15M+1H"):
            if k in tfs_dict:
                ko = tfs_dict[k]
                lv = ko["levels"]
                r_en = role_en_map.get(ko["desc"], ko["desc"])
                status_lines.append(f"[{k}] {r_en:10s} | HTF: {lv['dow']}|{lv['wave_phase']} | Hist: {len(ko['trades'])} | Live: {len(ko['pending'])}")
        render_static_tv_png(
            sym, job["sub_feat"], job["trades_full"], job["pending_list"], job["levels"], job["png_path"],
            lookback_bars=job["chart_bars"], tf_label=tf_label, tf_desc=job["tf_desc"],
            htf_overlays=tf_obj.get("htf_overlays", []),
            htf_pending=tf_obj.get("htf_pending", []),
            tf_status_lines=status_lines,
        )
        png_count += 1

    html_path = REPORT_DIR / "tradingview_signals.html"
    build_interactive_tv_html(html_payload, html_path)
    print(f"\nGenerated {png_count} static PNG charts in {CHART_DIR}")
    print(f"Interactive MTF TradingView chart saved to: {html_path}")


if __name__ == "__main__":
    build_all_tv_charts(use_live=True)
