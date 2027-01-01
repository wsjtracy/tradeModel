"""Daily trading summary job: computes & pushes daily stats across all 13 coins."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.data.live_feed import fetch_klines_paginated, fetch_recent_funding
from src.live.daily_report import (
    aggregate_daily_stats,
    build_daily_summary_embeds,
    export_daily_github_views,
    format_daily_markdown,
    resolve_report_window,
    update_daily_excel,
)
from src.live.monitor import get_symbol_profiles, send_discord_embeds
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

CFG_PATH = ROOT / "config" / "default.yaml"


def _fetch_bundle(sym: str, need_15m: bool) -> Dict[str, Any]:
    kmap: Dict[str, pd.DataFrame] = {}
    fund = pd.DataFrame(columns=["funding_time", "funding_rate"])
    err = None
    try:
        if need_15m:
            kmap["15m"] = fetch_klines_paginated(sym, interval="15m", total_bars=1500)
        kmap["1h"] = fetch_klines_paginated(sym, interval="1h", total_bars=1500)
        kmap["4h"] = fetch_klines_paginated(sym, interval="4h", total_bars=600)
        kmap["1d"] = fetch_klines_paginated(sym, interval="1d", total_bars=260)
        fund = fetch_recent_funding(sym, limit=120)
    except Exception as exc:
        err = str(exc)
    return {"symbol": sym, "kmap": kmap, "funding": fund, "error": err}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and push daily trading summary report")
    parser.add_argument("--date", type=str, default="auto", help="Target UTC+8 date: auto, yesterday, today, or YYYY-MM-DD")
    parser.add_argument("--state", type=Path, default=ROOT / "state" / "live_state.json")
    parser.add_argument("--equity", type=float, default=10_000.0)
    parser.add_argument("--risk", type=float, default=0.005)
    parser.add_argument("--leverage", type=int, default=50)
    parser.add_argument("--pages-url", type=str, default="", help="Published GitHub Pages URL for links")
    parser.add_argument("--excel", type=Path, default=ROOT / "reports" / "daily_trading_log.xlsx", help="Output Excel ledger path")
    parser.add_argument("--excel-url", type=str, default="", help="Direct download URL for Excel ledger in Discord")
    parser.add_argument("--no-discord", action="store_true", help="Print report only without sending Discord webhook")
    parser.add_argument("--step-summary", type=Path, default=None, help="Optional path to append Markdown summary (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args()

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = cfg["symbols"]["primary"] + cfg["symbols"]["cross_asset"]
    sym_meta = {s: get_symbol_profiles(cfg, s) for s in symbols}

    date_label, start_utc, end_utc, window_desc = resolve_report_window(args.date)
    print(f"Generating daily summary for {date_label} | {window_desc} | {len(symbols)} coins")

    bundles: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_fetch_bundle, s, any(p["ltf"] == "15m" for p in sym_meta[s][1])): s
            for s in symbols
        }
        for fut in as_completed(futs):
            b = fut.result()
            bundles[b["symbol"]] = b

    all_trades: List[Dict[str, Any]] = []
    for sym in symbols:
        _, profiles = sym_meta[sym]
        b = bundles[sym]
        if b.get("error"):
            print(f"  [warn] {sym}: {b['error']}")
            continue
        kmap = b["kmap"]
        fund = b["funding"]

        for prof in profiles:
            tf_label = prof["label"]
            ltf = prof["ltf"]
            htf = prof["htf"]
            if ltf not in kmap or htf not in kmap or kmap[ltf].empty or kmap[htf].empty:
                continue

            c = copy.deepcopy(cfg)
            c["strategy"]["ltf"] = ltf
            c["strategy"]["htf"] = htf
            c["risk"]["risk_per_trade_pct"] = args.risk
            c["risk"]["leverage"] = args.leverage

            feat = build_intraday_features(kmap[ltf], kmap[htf], c["strategy"], df_funding=fund)
            sigs = generate_intraday_signals(feat, c["strategy"], c["risk"])
            res = run_backtest(sym, feat, sigs, fund, c, initial_equity=args.equity)

            for t in res.trades:
                all_trades.append({
                    "symbol": sym,
                    "tf": tf_label,
                    "direction": int(t.direction),
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "entry_price": float(t.entry_price),
                    "exit_price": float(t.exit_price),
                    "net_pnl": float(t.net_pnl),
                    "r_multiple": float(t.r_multiple),
                    "planned_rr": float(t.planned_rr),
                    "exit_reason": str(t.exit_reason),
                    "target_source": str(t.target_source),
                })

    active_state = None
    if args.state.exists():
        active_state = json.loads(args.state.read_text(encoding="utf-8"))

    stats = aggregate_daily_stats(
        trades=all_trades,
        symbols=symbols,
        start_utc=start_utc,
        end_utc=end_utc,
        active_state=active_state,
    )

    md = format_daily_markdown(stats, date_label, window_desc)
    print("\n" + md + "\n")

    if args.step_summary is not None:
        args.step_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.step_summary.open("a", encoding="utf-8") as f:
            f.write(md + "\n\n")

    if args.excel is not None:
        update_daily_excel(args.excel, stats, date_label, window_desc)
        csv_p, md_p = export_daily_github_views(
            args.excel,
            args.excel.with_suffix(".csv"),
            args.excel.with_suffix(".md"),
            excel_url=args.excel_url or "https://github.com/wsjtracy/tradeModel/raw/main/reports/daily_trading_log.xlsx",
            pages_url=args.pages_url or "https://wsjtracy.github.io/tradeModel/",
        )
        print(f"Updated daily Excel ledger: {args.excel} ({args.excel.stat().st_size / 1024:.1f} KB) + {csv_p.name} + {md_p.name}")

    embeds = build_daily_summary_embeds(stats, date_label, window_desc, pages_url=args.pages_url, excel_url=args.excel_url)
    if not args.no_discord:
        sent = send_discord_embeds(embeds, fallback_text=md[:1850])
        print(f"Discord daily summary embed batches sent: {sent} (from {len(embeds)} embeds)")
    else:
        print(f"[dry-run] Would send {len(embeds)} Discord embed(s):")
        for em in embeds:
            print(f"  - {em['title']} (fields={len(em.get('fields', []))})")


if __name__ == "__main__":
    main()
