"""User-facing CLI for real-time multi-timeframe Binance Futures trade signals (free, no API key)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.live.monitor import _send_webhook, scan_once, watch_loop

CFG_PATH = ROOT / "config" / "default.yaml"
LOG_DIR = ROOT / "logs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Live MTF (15M+1H / 1H+4H / 4H+1D) Dow+Elliott+Fib+ICT/SMC Signal Scanner")
    parser.add_argument("--once", action="store_true", help="Scan once and exit")
    parser.add_argument("--watch", action="store_true", help="Continuously monitor live candles")
    parser.add_argument("--symbols", nargs="+", default=None, help="Symbols to scan (default: all 13 configured symbols)")
    parser.add_argument("--tfs", nargs="+", default=None, help="Optional timeframe filter, e.g. 15m 1h 4h")
    parser.add_argument("--equity", type=float, default=10_000.0, help="Account equity in USDT (default: 10000)")
    parser.add_argument("--risk", type=float, default=0.01, help="Risk fraction per trade (default: 0.01 = 1.0%%)")
    parser.add_argument("--leverage", type=int, default=50, help="Isolated contract leverage (default: 50)")
    parser.add_argument("--poll", type=int, default=120, help="Polling interval in seconds for --watch mode")
    parser.add_argument("--chart", action="store_true", help="Also refresh TradingView-style HTML and PNG signal charts")
    parser.add_argument("--source", choices=["vision", "fapi", "auto"], default=None, help="Override data source (default: vision from config/default.yaml)")
    parser.add_argument("--test-webhook", action="store_true", help="Send a test alert to SIGNAL_WEBHOOK_URL and exit")
    args = parser.parse_args()

    if args.source:
        import os
        os.environ["BINANCE_DATA_SOURCE"] = args.source

    if args.test_webhook:
        ok = _send_webhook("[TEST] tradeModel Discord 实时信号推送测试成功！")
        print("Webhook test:", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    symbols = args.symbols or (cfg["symbols"]["primary"] + cfg["symbols"]["cross_asset"])

    if args.chart:
        from scripts.build_tv_chart import build_all_tv_charts
        build_all_tv_charts(use_live=True)

    if args.watch and not args.once:
        watch_loop(cfg, symbols, args.equity, args.risk, args.leverage, LOG_DIR, poll_seconds=args.poll, tf_filter=args.tfs)
    else:
        scan_once(cfg, symbols, args.equity, args.risk, args.leverage, LOG_DIR, tf_filter=args.tfs)


if __name__ == "__main__":
    main()
