"""Download and verify 6 years (2021-01 to 2026-12) of free Binance USDT-M Perpetual data
WITH order-flow columns (`trades`, `taker_buy_volume`, `taker_delta`, `delta_ratio`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.downloader import (
    download_symbol_funding,
    download_symbol_klines,
    resample_klines,
)
from src.data.proxy import get_proxy_url

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
DATA_DIR = ROOT / "data"
START_Y, START_M = 2021, 1
END_Y, END_M = 2026, 12


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Proxy detected: {get_proxy_url() or 'direct'}")

    for symbol in SYMBOLS:
        t0 = time.time()
        print(f"\n=== Fetching {symbol} ({START_Y}-{START_M:02d} to {END_Y}-{END_M:02d}) ===")

        p_15m = DATA_DIR / f"{symbol}_15m.pkl"
        need_dl = True
        if p_15m.exists():
            tmp = pd.read_pickle(p_15m)
            has_of = "taker_buy_volume" in tmp.columns and (tmp["taker_buy_volume"] > 0).any()
            starts_2021 = tmp["datetime"].iloc[0].year == 2021
            if has_of and starts_2021 and len(tmp) >= 200_000:
                df_15m = tmp
                need_dl = False
                print(f"  Loaded cached 6y 15m (with order flow): {len(df_15m):,} rows")

        if need_dl:
            df_15m = download_symbol_klines(symbol, "15m", START_Y, START_M, END_Y, END_M, max_workers=8)
            df_15m.to_pickle(p_15m)

        nans = int(df_15m[["open", "high", "low", "close", "volume", "taker_buy_volume"]].isna().sum().sum())
        mono = bool(df_15m["open_time"].is_monotonic_increasing)
        nz_tbv = bool((df_15m["taker_buy_volume"] > 0).sum() > 0.99 * len(df_15m))
        print(
            f"  15m: {len(df_15m):,} bars | {df_15m['datetime'].iloc[0]} -> {df_15m['datetime'].iloc[-1]} "
            f"| NaNs={nans} | monotonic={mono} | taker_buy_ok={nz_tbv}"
        )
        assert nans == 0 and mono and nz_tbv, f"Data integrity error for {symbol} 15m"

        for tf in ("1h", "4h", "1d"):
            df_tf = resample_klines(df_15m, tf)
            df_tf.to_pickle(DATA_DIR / f"{symbol}_{tf}.pkl")
            print(f"  {tf}: {len(df_tf):,} bars")

        p_fund = DATA_DIR / f"{symbol}_funding.pkl"
        need_f = True
        if p_fund.exists():
            ftmp = pd.read_pickle(p_fund)
            if ftmp["datetime"].iloc[0].year == 2021 and len(ftmp) >= 6000:
                df_fund = ftmp
                need_f = False
        if need_f:
            df_fund = download_symbol_funding(symbol, START_Y, START_M, END_Y, END_M, max_workers=8)
            df_fund.to_pickle(p_fund)

        fnans = int(df_fund["funding_rate"].isna().sum())
        fmono = bool(df_fund["funding_time"].is_monotonic_increasing)
        print(
            f"  funding: {len(df_fund):,} rows | {df_fund['datetime'].iloc[0]} -> {df_fund['datetime'].iloc[-1]} "
            f"| mean={df_fund['funding_rate'].mean()*100:.4f}% | NaNs={fnans} | monotonic={fmono}"
        )
        assert fnans == 0 and fmono, f"Funding integrity error for {symbol}"
        print(f"  Done {symbol} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
