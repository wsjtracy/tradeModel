"""Real-time free Binance public data feed with geo-free fallback (NO API key required).

Supports `BINANCE_DATA_SOURCE` env var:
  - "auto"   (default): try USDT-M Perpetual `fapi.binance.com`; auto-fallback to
                        geo-free `data-api.binance.vision` on HTTP 451/403 or failure.
  - "vision": always use geo-free `data-api.binance.vision/api/v3` (ideal for GitHub Actions).
  - "fapi"  : always use `fapi.binance.com`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import yaml

from src.data.downloader import INTERVAL_MS, KLINE_COLS
from src.data.proxy import get_requests_proxies

FAPI_BASE = "https://fapi.binance.com"
VISION_API_BASE = "https://data-api.binance.vision"

# In-process flag cached once fapi returns 451/403 so subsequent calls skip doomed retries.
_USE_VISION_FALLBACK = False
_CONFIG_SOURCE_CACHE: str | None = None


def _data_source_mode() -> str:
    global _CONFIG_SOURCE_CACHE
    env_mode = os.environ.get("BINANCE_DATA_SOURCE", "").strip().lower()
    if env_mode in ("vision", "fapi", "auto"):
        return env_mode
    if _CONFIG_SOURCE_CACHE is None:
        cfg_path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
        val = "vision"
        if cfg_path.exists():
            try:
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                raw = str(cfg.get("data_source", "vision")).strip().lower()
                if raw in ("vision", "fapi", "auto"):
                    val = raw
            except Exception:
                pass
        _CONFIG_SOURCE_CACHE = val
    return _CONFIG_SOURCE_CACHE


def _session() -> requests.Session:
    s = requests.Session()
    px = get_requests_proxies()
    if px:
        s.proxies.update(px)
    s.headers.update({"User-Agent": "tradeModel-live/1.0"})
    return s


def _kline_rows_to_df(rows: List[Any], step: int) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "open_time", "close_time", "datetime", "open", "high", "low", "close",
                "volume", "quote_volume", "trades", "taker_buy_volume", "taker_delta", "delta_ratio",
            ]
        )
    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df = df[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]].copy()
    df["open_time"] = df["open_time"].astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"):
        df[col] = df[col].astype("float64")
    df["taker_delta"] = 2.0 * df["taker_buy_volume"] - df["volume"]
    df["delta_ratio"] = np.where(df["volume"] > 1e-12, df["taker_delta"] / df["volume"], 0.0)
    df["close_time"] = df["open_time"] + step
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)

    # Drop the still-forming candle to guarantee zero lookahead in live signals
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] <= now_ms].sort_values("open_time").reset_index(drop=True)
    return df


def _get_json_with_retries(url: str, params: Dict[str, Any], timeout: int = 15, retries: int = 4) -> Any:
    last_exc: Exception | None = None
    for attempt in range(retries):
        s = _session()
        try:
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code in (451, 403):
                r.raise_for_status()
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as exc:
            last_exc = exc
            if exc.response is not None and exc.response.status_code in (451, 403):
                raise
            time.sleep(0.8 * (attempt + 1))
        except Exception as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
        finally:
            s.close()
    assert last_exc is not None
    raise last_exc


def fetch_recent_klines(symbol: str, interval: str = "1h", limit: int = 1000) -> pd.DataFrame:
    """Fetch recent closed klines from Binance public API with automatic geo-free fallback."""
    global _USE_VISION_FALLBACK
    step = INTERVAL_MS[interval]
    mode = _data_source_mode()
    params = {"symbol": symbol, "interval": interval, "limit": limit}

    if mode == "vision" or (mode == "auto" and _USE_VISION_FALLBACK):
        rows = _get_json_with_retries(f"{VISION_API_BASE}/api/v3/klines", params=params, timeout=15, retries=4)
        return _kline_rows_to_df(rows, step)

    if mode == "fapi":
        rows = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/klines", params=params, timeout=15, retries=3)
        return _kline_rows_to_df(rows, step)

    # mode == "auto"
    try:
        rows = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/klines", params=params, timeout=12, retries=2)
        return _kline_rows_to_df(rows, step)
    except Exception:
        _USE_VISION_FALLBACK = True
        rows = _get_json_with_retries(f"{VISION_API_BASE}/api/v3/klines", params=params, timeout=15, retries=4)
        return _kline_rows_to_df(rows, step)


def fetch_klines_paginated(symbol: str, interval: str = "1h", total_bars: int = 3000) -> pd.DataFrame:
    """Fetch up to `total_bars` closed klines backward via `endTime` pagination."""
    global _USE_VISION_FALLBACK
    step = INTERVAL_MS[interval]
    mode = _data_source_mode()
    target = max(1, int(total_bars))

    all_rows: List[Any] = []
    end_time_ms: int | None = None
    remaining = target + 2  # small buffer for currently-forming candle dropped by _kline_rows_to_df

    while remaining > 0:
        chunk_limit = min(1000, remaining)
        params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": chunk_limit}
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        if mode == "vision" or (mode == "auto" and _USE_VISION_FALLBACK):
            rows = _get_json_with_retries(f"{VISION_API_BASE}/api/v3/klines", params=params, timeout=15, retries=4)
        elif mode == "fapi":
            rows = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/klines", params=params, timeout=15, retries=3)
        else:
            try:
                rows = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/klines", params=params, timeout=12, retries=2)
            except Exception:
                _USE_VISION_FALLBACK = True
                rows = _get_json_with_retries(f"{VISION_API_BASE}/api/v3/klines", params=params, timeout=15, retries=4)

        if not rows:
            break
        all_rows.extend(rows)
        if len(rows) < chunk_limit:
            break
        earliest_open = min(int(r[0]) for r in rows)
        end_time_ms = earliest_open - 1
        remaining -= len(rows)

    df = _kline_rows_to_df(all_rows, step)
    if df.empty:
        return df
    df = df.drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)
    if len(df) > target:
        df = df.iloc[-target:].reset_index(drop=True)
    return df


def fetch_premium_index(symbol: str) -> Dict[str, Any]:
    """Fetch live mark/spot price & funding rate (falls back to data-api.binance.vision ticker/price)."""
    global _USE_VISION_FALLBACK
    mode = _data_source_mode()

    if mode != "vision" and not (mode == "auto" and _USE_VISION_FALLBACK):
        try:
            d = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=10, retries=2)
            return {
                "symbol": d["symbol"],
                "mark_price": float(d["markPrice"]),
                "index_price": float(d["indexPrice"]),
                "funding_rate": float(d["lastFundingRate"]),
                "next_funding_time_ms": int(d["nextFundingTime"]),
                "source": "fapi",
            }
        except Exception:
            if mode == "fapi":
                raise
            _USE_VISION_FALLBACK = True

    d = _get_json_with_retries(f"{VISION_API_BASE}/api/v3/ticker/price", params={"symbol": symbol}, timeout=12, retries=4)
    px = float(d["price"])
    return {
        "symbol": d["symbol"],
        "mark_price": px,
        "index_price": px,
        "funding_rate": 0.0,
        "next_funding_time_ms": 0,
        "source": "vision",
    }


def fetch_recent_funding(symbol: str, limit: int = 100) -> pd.DataFrame:
    """Fetch recent funding rates from fapi, returning an empty DataFrame if unavailable/vision mode."""
    global _USE_VISION_FALLBACK
    mode = _data_source_mode()
    empty = pd.DataFrame(columns=["funding_time", "funding_rate"])

    if mode == "vision" or (mode == "auto" and _USE_VISION_FALLBACK):
        return empty

    try:
        rows = _get_json_with_retries(f"{FAPI_BASE}/fapi/v1/fundingRate", params={"symbol": symbol, "limit": limit}, timeout=10, retries=2)
        if not rows:
            return empty
        return pd.DataFrame(
            {
                "funding_time": [int(x["fundingTime"]) for x in rows],
                "funding_rate": [float(x["fundingRate"]) for x in rows],
            }
        ).sort_values("funding_time").reset_index(drop=True)
    except Exception:
        if mode == "fapi":
            raise
        _USE_VISION_FALLBACK = True
        return empty
