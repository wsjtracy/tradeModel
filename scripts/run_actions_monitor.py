"""GitHub Actions 24/7 monitor: stateful alerts + every-run TradingView HTML Pages build.

Cadence (runs every 15 minutes on `ubuntu-latest` with `BINANCE_DATA_SOURCE=vision`):
  - Every 15m run:
      * Advances ALL pending limit orders & active positions across all 13 coins
        (emits ORDER_FILLED, SL_TP_UPDATED, POSITION_CLOSED, ORDER_CANCELLED, ORDER_EXPIRED).
      * Scans 9 Altcoins on `15M+1H` for NEW signals.
      * Rebuilds interactive multi-timeframe TradingView chart (`site/index.html`) with live data.
  - Hourly (UTC minute < 15, or `--force-majors`):
      * Also scans 4 Majors (`1H+4H`, `4H+1D`) and 9 Altcoins (`1H+4H`, `4H+1D`) for NEW signals.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.data.live_feed import fetch_klines_paginated, fetch_recent_funding
from src.live.monitor import get_symbol_profiles, send_discord_embeds
from src.live.state_tracker import advance_symbol_tf_state, build_discord_embeds, format_discord_event
from src.research.tv_chart import build_interactive_tv_html
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

CFG_PATH = ROOT / "config" / "default.yaml"


def _fetch_bundle(sym: str, need_15m: bool) -> Dict[str, Any]:
    kmap: Dict[str, pd.DataFrame] = {}
    fund = pd.DataFrame(columns=["funding_time", "funding_rate"])
    err = None
    try:
        if need_15m:
            kmap["15m"] = fetch_klines_paginated(sym, interval="15m", total_bars=4000)
        kmap["1h"] = fetch_klines_paginated(sym, interval="1h", total_bars=8760)
        kmap["4h"] = fetch_klines_paginated(sym, interval="4h", total_bars=2500)
        kmap["1d"] = fetch_klines_paginated(sym, interval="1d", total_bars=730)
        fund = fetch_recent_funding(sym, limit=120)
    except Exception as exc:
        err = str(exc)
    return {"symbol": sym, "kmap": kmap, "funding": fund, "error": err}


def _tier_for(ltf: str):
    def _fn(sr: pd.Series, fr: pd.Series, d: int) -> str:
        if ltf == "4h":
            return "A++"
        if ltf == "15m":
            return "B-15M"
        is_aplus = (str(sr["wave_phase"]) == "W3_IMPULSE") or bool(fr["bull_session_sweep"] if d > 0 else fr["bear_session_sweep"])
        return "A+" if is_aplus else "A"
    return _fn


def _send_batched_discord(messages: List[str], pages_url: str = "") -> int:
    """Send Discord messages respecting 2000-char limit per webhook call."""
    if not messages:
        return 0
    sent = 0
    chunks: List[str] = []
    buf = ""
    for m in messages:
        candidate = (buf + "\n\n" + m) if buf else m
        if len(candidate) > 1850:
            if buf:
                chunks.append(buf)
            buf = m[:1850]
        else:
            buf = candidate
    if buf:
        chunks.append(buf)

    for ch in chunks:
        if _send_webhook(ch):
            sent += 1
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateful 24/7 Binance monitor + TradingView Pages generator")
    parser.add_argument("--state", type=Path, default=ROOT / "state" / "live_state.json")
    parser.add_argument("--site-dir", type=Path, default=ROOT / "site")
    parser.add_argument("--equity", type=float, default=10_000.0)
    parser.add_argument("--risk", type=float, default=0.005)
    parser.add_argument("--leverage", type=int, default=50)
    parser.add_argument("--force-majors", action="store_true", help="Force scanning 1H+4H and 4H+1D new signals")
    parser.add_argument("--no-discord", action="store_true", help="Skip sending Discord webhooks")
    parser.add_argument("--send-test-msg", action="store_true", help="Send a heartbeat test alert to Discord")
    parser.add_argument("--pages-url", type=str, default="", help="Published GitHub Pages URL for links")
    args = parser.parse_args()

    if args.state.exists():
        raw_state = json.loads(args.state.read_text(encoding="utf-8"))
    else:
        raw_state = {"entries": {}, "meta": {}}
    entries: Dict[str, Any] = dict(raw_state.get("entries", {}))

    now_utc = datetime.now(timezone.utc)
    cur_utc_hour = now_utc.strftime("%Y-%m-%d %H")
    last_hourly = str(raw_state.get("meta", {}).get("last_hourly_utc_hour", ""))
    is_hourly = args.force_majors or (last_hourly != cur_utc_hour)

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = cfg["symbols"]["primary"] + cfg["symbols"]["cross_asset"]
    sym_meta = {s: get_symbol_profiles(cfg, s) for s in symbols}

    print(f"[{now_utc.strftime('%Y-%m-%d %H:%M UTC')}] Fetching paginated candles for {len(symbols)} coins | is_hourly={is_hourly}")
    bundles: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_fetch_bundle, s, any(p["ltf"] == "15m" for p in sym_meta[s][1])): s
            for s in symbols
        }
        for fut in as_completed(futs):
            b = fut.result()
            bundles[b["symbol"]] = b

    all_events: List[Dict[str, Any]] = []
    html_payload: Dict[str, Any] = {"symbols": {}, "updated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC")}
    active_summary: List[Dict[str, Any]] = []

    for sym in symbols:
        is_major, profiles = sym_meta[sym]
        b = bundles[sym]
        if b.get("error"):
            print(f"  [warn] {sym}: {b['error']}")
            continue

        kmap = b["kmap"]
        fund = b["funding"]
        html_payload["symbols"][sym] = {"is_major": is_major, "timeframes": {}}

        for prof in profiles:
            tf_label = prof["label"]
            ltf = prof["ltf"]
            htf = prof["htf"]
            role = prof["role"]
            if ltf not in kmap or htf not in kmap or kmap[ltf].empty or kmap[htf].empty:
                continue

            c = copy.deepcopy(cfg)
            c["strategy"]["ltf"] = ltf
            c["strategy"]["htf"] = htf

            feat = build_intraday_features(kmap[ltf], kmap[htf], c["strategy"], df_funding=fund)
            sigs = generate_intraday_signals(feat, c["strategy"], c["risk"])

            # Cadence: altcoins 15m scanned every 15m; 1h/4h scanned hourly (or forced).
            # Open positions & pending orders are ALWAYS advanced on every run!
            scan_new = (ltf == "15m" and not is_major) or is_hourly
            state_key = f"{sym}:{tf_label}"
            updated_entry, evs = advance_symbol_tf_state(
                state_entry=entries.get(state_key),
                feat_df=feat,
                sigs_df=sigs,
                cfg=c,
                symbol=sym,
                tf_label=tf_label,
                role=role,
                tier_fn=_tier_for(ltf),
                equity=args.equity,
                risk_pct=args.risk,
                leverage=args.leverage,
                scan_new_signals=scan_new,
            )
            entries[state_key] = updated_entry
            all_events.extend(evs)

            if updated_entry.get("position"):
                p = updated_entry["position"]
                active_summary.append({"symbol": sym, "tf": tf_label, "status": "OPEN", "dir": "LONG" if p["dir"] > 0 else "SHORT", "entry": p["entry_price"], "sl": p["cur_sl"], "tp": p["tp2_price"], "mfe_r": p["mfe_r"]})
            elif updated_entry.get("pending"):
                p = updated_entry["pending"]
                active_summary.append({"symbol": sym, "tf": tf_label, "status": "PENDING", "dir": "LONG" if p["dir"] > 0 else "SHORT", "entry": p["entry_price"], "sl": p["stop_price"], "tp": p["tp2_price"], "rr": p["planned_rr"]})

            # Build interactive TradingView chart payload from the SAME already-fetched data (full history!)
            res = run_backtest(sym, feat, sigs, fund, c, initial_equity=10_000.0)
            sub_feat = feat.reset_index(drop=True)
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
            trades_json = []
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

            pending_overlay = []
            last_px = float(feat["close"].iloc[-1])
            if updated_entry.get("position"):
                p = updated_entry["position"]
                d_val = int(p["dir"])
                ep_v = float(p["entry_price"])
                sl_v = float(p["cur_sl"])
                tp2_v = float(p["tp2_price"])
                pending_overlay.append({
                    "status": "OPEN",
                    "tier": str(p.get("tier", "")),
                    "dir": d_val,
                    "entry": round(ep_v, decimals),
                    "last_px": round(last_px, decimals),
                    "sl": round(sl_v, decimals),
                    "tp2": round(tp2_v, decimals),
                    "sl_pct": round(((sl_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "tp_pct": round(((tp2_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "unrealized_r": round(float(p.get("unrealized_r", 0.0)), 2),
                    "float_pct": round(((last_px - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "mfe_r": round(float(p.get("mfe_r", 0.0)), 2),
                    "bars_held": int(p.get("bars_held", 0)),
                    "sl_moved": bool(int(p.get("sl_move_count", 0)) > 0 or p.get("sl_changed_this_bar", False)),
                    "rr": round(float(p["planned_rr"]), 2),
                    "src": f"OPEN:{p['target_source']}",
                })
            elif updated_entry.get("pending"):
                p = updated_entry["pending"]
                d_val = int(p["dir"])
                ep_v = float(p["entry_price"])
                sl_v = float(p["stop_price"])
                tp2_v = float(p["tp2_price"])
                pending_overlay.append({
                    "status": "PENDING",
                    "tier": str(p.get("tier", "")),
                    "dir": d_val,
                    "entry": round(ep_v, decimals),
                    "last_px": round(last_px, decimals),
                    "sl": round(sl_v, decimals),
                    "tp2": round(tp2_v, decimals),
                    "sl_pct": round(((sl_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "tp_pct": round(((tp2_v - ep_v) * d_val / max(abs(ep_v), 1e-12)) * 100.0, 2),
                    "dist_pct": round(float(p.get("distance_to_fill_pct", 0.0)), 2),
                    "exp_rem": int(p.get("expiry_remaining", 4)),
                    "rr": round(float(p["planned_rr"]), 2),
                    "src": p["target_source"],
                })

            html_payload["symbols"][sym]["timeframes"][tf_label] = {
                "desc": role,
                "candles": candles,
                "trades": trades_json,
                "pending": pending_overlay,
                "levels": levels,
            }

    # Save compact state JSON
    args.state.parent.mkdir(parents=True, exist_ok=True)
    new_state = {
        "entries": entries,
        "meta": {
            "updated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "is_hourly": is_hourly,
            "last_hourly_utc_hour": cur_utc_hour if is_hourly else last_hourly,
            "active_count": len(active_summary),
        },
    }
    args.state.write_text(json.dumps(new_state, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build GitHub Pages site/ with split per-symbol lazy-loaded JSON
    args.site_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.site_dir / "index.html"
    data_dir = args.site_dir / "data"
    build_interactive_tv_html(html_payload, html_path, split_data_dir=data_dir)
    total_json_kb = sum(p.stat().st_size for p in data_dir.glob("*.json")) / 1024 if data_dir.exists() else 0.0
    (args.site_dir / "status.json").write_text(
        json.dumps(
            {
                "updated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
                "events_emitted": len(all_events),
                "active_positions": active_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Processed {len(entries)} (symbol, tf) pairs | events={len(all_events)} | active={len(active_summary)}")
    print(f"Built live TradingView HTML: {html_path} ({html_path.stat().st_size / 1024:.0f} KB) + {data_dir} ({total_json_kb / 1024:.2f} MB across {len(list(data_dir.glob('*.json')))} files)")

    # Send Discord Rich Embeds (includes SL/TP highlight cards + FULL active signal overview board!)
    now_utc_str = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    embeds = build_discord_embeds(
        events=all_events,
        entries=entries,
        now_utc_str=now_utc_str,
        pages_url=args.pages_url,
        send_test_msg=args.send_test_msg,
    )
    if not args.no_discord:
        if embeds:
            fallback = "\n".join(format_discord_event(ev, pages_url=args.pages_url) for ev in all_events)
            sent = send_discord_embeds(embeds, fallback_text=fallback)
            print(f"Discord embed batches sent: {sent} (from {len(embeds)} embeds)")
        else:
            print("No events and no active signals; skipped Discord push.")
    else:
        print(f"[dry-run] Would send {len(embeds)} Discord embed(s):")
        for em in embeds:
            print(f"  - {em['title']} (fields={len(em.get('fields', []))}, color=#{em.get('color', 0):06X})")
        for ev in all_events:
            print("  [dry-run event]", ev["event"], ev["symbol"], ev["tf"], ev["direction"])


if __name__ == "__main__":
    main()
