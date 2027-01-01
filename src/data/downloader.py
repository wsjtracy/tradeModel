"""Free Binance USDT-M Perpetual Futures historical data downloader.

Uses data.binance.vision monthly ZIP archives as primary source and falls back
to fapi.binance.com public REST API for any missing months or tail gaps.
"""

from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.data.proxy import get_requests_proxies

VISION_BASE = "https://data.binance.vision/data/futures/um/monthly"
FAPI_BASE = "https://fapi.binance.com"

KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


def _make_session() -> requests.Session:
    s = requests.Session()
    px = get_requests_proxies()
    if px:
        s.proxies.update(px)
    s.headers.update({"User-Agent": "tradeModel-research/1.0"})
    return s


def _iter_months(start_year: int, start_month: int, end_year: int, end_month: int) -> List[Tuple[int, int]]:
    out = []
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _month_bounds_ms(year: int, month: int) -> Tuple[int, int]:
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def _parse_kline_csv_bytes(data: bytes) -> pd.DataFrame:
    text_stream = io.BytesIO(data)
    first_line = text_stream.readline().decode("utf-8", errors="ignore").strip()
    text_stream.seek(0)
    has_header = not (first_line and first_line[0].isdigit())
    df = pd.read_csv(
        text_stream,
        header=0 if has_header else None,
        names=KLINE_COLS if not has_header else None,
    )
    if has_header:
        # Normalize column names
        df.columns = KLINE_COLS[: len(df.columns)]
    df = df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]].copy()
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df = df.dropna()
    df["taker_delta"] = 2.0 * df["taker_buy_volume"] - df["volume"]
    df["delta_ratio"] = np.where(df["volume"] > 1e-12, df["taker_delta"] / df["volume"], 0.0)
    return df


def _download_vision_kline_month(symbol: str, interval: str, year: int, month: int) -> Optional[pd.DataFrame]:
    url = f"{VISION_BASE}/klines/{symbol}/{interval}/{symbol}-{interval}-{year:04d}-{month:02d}.zip"
    session = _make_session()
    for attempt in range(3):
        try:
            r = session.get(url, timeout=25)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                name = zf.namelist()[0]
                return _parse_kline_csv_bytes(zf.read(name))
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None


def _fetch_fapi_klines_range(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    session = _make_session()
    step = INTERVAL_MS[interval]
    rows = []
    cur = start_ms
    while cur < end_ms:
        for attempt in range(4):
            try:
                r = session.get(
                    f"{FAPI_BASE}/fapi/v1/klines",
                    params={
                        "symbol": symbol,
                        "interval": interval,
                        "startTime": cur,
                        "endTime": end_ms - 1,
                        "limit": 1500,
                    },
                    timeout=15,
                )
                r.raise_for_status()
                batch = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts <= cur:
            cur += step
        else:
            cur = last_ts + step
        if len(batch) < 1500:
            break
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "quote_volume", "trades", "taker_buy_volume", "taker_delta", "delta_ratio",
            ]
        )

    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df = df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]].copy()
    df["open_time"] = df["open_time"].astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"):
        df[col] = df[col].astype("float64")
    df["taker_delta"] = 2.0 * df["taker_buy_volume"] - df["volume"]
    df["delta_ratio"] = np.where(df["volume"] > 1e-12, df["taker_delta"] / df["volume"], 0.0)
    return df


def download_symbol_klines(
    symbol: str,
    interval: str = "5m",
    start_year: int = 2024,
    start_month: int = 1,
    end_year: int = 2026,
    end_month: int = 12,
    max_workers: int = 6,
) -> pd.DataFrame:
    months = _iter_months(start_year, start_month, end_year, end_month)
    parts: List[pd.DataFrame] = []
    missing_months: List[Tuple[int, int]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_download_vision_kline_month, symbol, interval, y, m): (y, m)
            for y, m in months
        }
        for fut in as_completed(futs):
            ym = futs[fut]
            res = fut.result()
            if res is not None and not res.empty:
                parts.append(res)
            else:
                missing_months.append(ym)

    for y, m in sorted(missing_months):
        s_ms, e_ms = _month_bounds_ms(y, m)
        print(f"  [fallback REST] {symbol} {interval} {y:04d}-{m:02d}")
        res = _fetch_fapi_klines_range(symbol, interval, s_ms, e_ms)
        if not res.empty:
            parts.append(res)

    if not parts:
        raise RuntimeError(f"No kline data downloaded for {symbol} {interval}")

    df = pd.concat(parts, ignore_index=True)
    s_ms, _ = _month_bounds_ms(start_year, start_month)
    _, e_ms = _month_bounds_ms(end_year, end_month)
    df = df[(df["open_time"] >= s_ms) & (df["open_time"] < e_ms)]
    df = df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)

    # Check for gaps and fill from REST
    step = INTERVAL_MS[interval]
    diffs = df["open_time"].diff().dropna()
    gap_indices = np.where(diffs.values > step)[0]
    if len(gap_indices) > 0:
        fill_parts = [df]
        for idx in gap_indices[:50]:
            g_start = int(df["open_time"].iloc[idx]) + step
            g_end = int(df["open_time"].iloc[idx + 1])
            filled = _fetch_fapi_klines_range(symbol, interval, g_start, g_end)
            if not filled.empty:
                fill_parts.append(filled)
        df = pd.concat(fill_parts, ignore_index=True)
        df = df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)

    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = df["open_time"] + step
    return df


def resample_klines(df_base: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Resample UTC OHLCV + order-flow dataframe using left-closed, left-labeled buckets."""
    rule_map = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
    rule = rule_map[tf]
    step = INTERVAL_MS[tf]
    tmp = df_base.set_index("datetime")
    agg_spec = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "quote_volume": "sum",
    }
    if "trades" in tmp.columns:
        agg_spec["trades"] = "sum"
    if "taker_buy_volume" in tmp.columns:
        agg_spec["taker_buy_volume"] = "sum"

    agg = tmp.resample(rule, label="left", closed="left").agg(agg_spec).dropna()
    agg = agg.reset_index()
    agg["open_time"] = (agg["datetime"].astype("int64") // 1_000_000).astype("int64")
    # Handle pandas 3.x datetime resolution cleanly
    if agg["open_time"].iloc[0] < 10**12:
        agg["open_time"] = agg["datetime"].map(lambda t: int(t.timestamp() * 1000)).astype("int64")
    agg["close_time"] = agg["open_time"] + step

    out_cols = ["open_time", "close_time", "datetime", "open", "high", "low", "close", "volume", "quote_volume"]
    if "trades" in agg.columns:
        out_cols.append("trades")
    if "taker_buy_volume" in agg.columns:
        agg["taker_delta"] = 2.0 * agg["taker_buy_volume"] - agg["volume"]
        agg["delta_ratio"] = np.where(agg["volume"] > 1e-12, agg["taker_delta"] / agg["volume"], 0.0)
        out_cols.extend(["taker_buy_volume", "taker_delta", "delta_ratio"])
    return agg[out_cols]


def _download_vision_funding_month(symbol: str, year: int, month: int) -> Optional[pd.DataFrame]:
    url = f"{VISION_BASE}/fundingRate/{symbol}/{symbol}-fundingRate-{year:04d}-{month:02d}.zip"
    session = _make_session()
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                name = zf.namelist()[0]
                raw = zf.read(name)
            bio = io.BytesIO(raw)
            first = bio.readline().decode("utf-8", errors="ignore").strip()
            bio.seek(0)
            has_header = not (first and first[0].isdigit())
            df = pd.read_csv(bio, header=0 if has_header else None)
            # Binance vision fundingRate columns: calc_time, funding_interval_hours, last_funding_rate
            if df.shape[1] >= 3:
                out = pd.DataFrame(
                    {
                        "funding_time": pd.to_numeric(df.iloc[:, 0], errors="coerce").astype("int64"),
                        "funding_rate": pd.to_numeric(df.iloc[:, 2], errors="coerce").astype("float64"),
                    }
                )
            else:
                out = pd.DataFrame(
                    {
                        "funding_time": pd.to_numeric(df.iloc[:, 0], errors="coerce").astype("int64"),
                        "funding_rate": pd.to_numeric(df.iloc[:, 1], errors="coerce").astype("float64"),
                    }
                )
            return out.dropna()
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None


def _fetch_fapi_funding_range(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    session = _make_session()
    rows = []
    cur = start_ms
    while cur < end_ms:
        for attempt in range(4):
            try:
                r = session.get(
                    f"{FAPI_BASE}/fapi/v1/fundingRate",
                    params={
                        "symbol": symbol,
                        "startTime": cur,
                        "endTime": end_ms - 1,
                        "limit": 1000,
                    },
                    timeout=15,
                )
                r.raise_for_status()
                batch = r.json()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1]["fundingTime"])
        if last_ts <= cur:
            break
        cur = last_ts + 1
        if len(batch) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["funding_time", "funding_rate"])

    return pd.DataFrame(
        {
            "funding_time": [int(x["fundingTime"]) for x in rows],
            "funding_rate": [float(x["fundingRate"]) for x in rows],
        }
    )


def download_symbol_funding(
    symbol: str,
    start_year: int = 2024,
    start_month: int = 1,
    end_year: int = 2026,
    end_month: int = 12,
    max_workers: int = 6,
) -> pd.DataFrame:
    months = _iter_months(start_year, start_month, end_year, end_month)
    parts: List[pd.DataFrame] = []
    missing_months: List[Tuple[int, int]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_download_vision_funding_month, symbol, y, m): (y, m)
            for y, m in months
        }
        for fut in as_completed(futs):
            ym = futs[fut]
            res = fut.result()
            if res is not None and not res.empty:
                parts.append(res)
            else:
                missing_months.append(ym)

    for y, m in sorted(missing_months):
        s_ms, e_ms = _month_bounds_ms(y, m)
        print(f"  [fallback REST funding] {symbol} {y:04d}-{m:02d}")
        res = _fetch_fapi_funding_range(symbol, s_ms, e_ms)
        if not res.empty:
            parts.append(res)

    if not parts:
        raise RuntimeError(f"No funding data downloaded for {symbol}")

    df = pd.concat(parts, ignore_index=True)
    s_ms, _ = _month_bounds_ms(start_year, start_month)
    _, e_ms = _month_bounds_ms(end_year, end_month)
    df = df[(df["funding_time"] >= s_ms) & (df["funding_time"] < e_ms)]
    df = df.drop_duplicates(subset=["funding_time"], keep="last").sort_values("funding_time").reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["funding_time"], unit="ms", utc=True)
    return df


def load_symbol_data(data_dir: Path, symbol: str, timeframes: List[str]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    kline_map = {}
    for tf in timeframes:
        path = data_dir / f"{symbol}_{tf}.pkl"
        kline_map[tf] = pd.read_pickle(path)
    funding = pd.read_pickle(data_dir / f"{symbol}_funding.pkl")
    return kline_map, funding
