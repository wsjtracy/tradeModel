"""Truncation-invariance tests proving ZERO lookahead bias across all modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.indicators.dow import compute_dow_structure
from src.indicators.elliott import compute_elliott_waves
from src.indicators.ict_smc import compute_ict_smc
from src.indicators.intraday_smc import compute_htf_regime, compute_intraday_smc
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals
from src.strategy.mtf_engine import build_mtf_features, generate_signals


def _make_synthetic_ohlcv(n: int = 800, freq: str = "15min", seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.004, size=n)
    # Add smooth wave cycles to trigger Dow + Elliott + ICT structures
    t = np.arange(n)
    rets += 0.002 * np.sin(t / 18.0) + 0.001 * np.sin(t / 55.0)
    close = 50000.0 * np.exp(np.cumsum(rets))
    op = np.roll(close, 1)
    op[0] = 50000.0
    spread = np.abs(rng.normal(0.003, 0.0015, size=n)) * close
    high = np.maximum(op, close) + spread * rng.uniform(0.2, 1.0, size=n)
    low = np.minimum(op, close) - spread * rng.uniform(0.2, 1.0, size=n)
    vol = rng.uniform(100, 1000, size=n)
    tbv = vol * rng.uniform(0.3, 0.7, size=n)
    delta = 2.0 * tbv - vol
    delta_ratio = delta / vol

    dt = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    step_ms = int(pd.Timedelta(freq).total_seconds() * 1000)
    open_ms = np.array([int(x.timestamp() * 1000) for x in dt], dtype=np.int64)
    return pd.DataFrame(
        {
            "open_time": open_ms,
            "close_time": open_ms + step_ms,
            "datetime": dt,
            "open": op,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "quote_volume": vol * close,
            "taker_buy_volume": tbv,
            "taker_delta": delta,
            "delta_ratio": delta_ratio,
        }
    )


def _assert_frames_equal(a: pd.DataFrame, b: pd.DataFrame, label: str) -> None:
    assert list(a.columns) == list(b.columns), f"{label}: column mismatch"
    assert len(a) == len(b), f"{label}: length mismatch"
    for col in a.columns:
        sa, sb = a[col].reset_index(drop=True), b[col].reset_index(drop=True)
        if pd.api.types.is_float_dtype(sa):
            np.testing.assert_allclose(sa.to_numpy(), sb.to_numpy(), rtol=0, atol=1e-12, equal_nan=True, err_msg=f"{label}.{col}")
        else:
            assert (sa == sb).all(), f"{label}.{col} differs on truncated run!"


@pytest.mark.parametrize("cut", [150, 350, 600])
def test_dow_no_lookahead(cut: int) -> None:
    df = _make_synthetic_ohlcv(800, "4h", seed=1)
    full = compute_dow_structure(df, left_bars=3, right_bars=3, min_atr_mult=0.5)
    part = compute_dow_structure(df.iloc[:cut].copy(), left_bars=3, right_bars=3, min_atr_mult=0.5)
    _assert_frames_equal(full.iloc[:cut], part, f"dow@{cut}")


@pytest.mark.parametrize("cut", [150, 350, 600])
def test_elliott_no_lookahead(cut: int) -> None:
    df = _make_synthetic_ohlcv(800, "4h", seed=2)
    full = compute_elliott_waves(df, left_bars=3, right_bars=3, min_wave_atr=0.8)
    part = compute_elliott_waves(df.iloc[:cut].copy(), left_bars=3, right_bars=3, min_wave_atr=0.8)
    _assert_frames_equal(full.iloc[:cut], part, f"elliott@{cut}")


@pytest.mark.parametrize("cut", [150, 350, 600])
def test_ict_smc_no_lookahead(cut: int) -> None:
    df = _make_synthetic_ohlcv(800, "15min", seed=3)
    full = compute_ict_smc(df, left_bars=2, right_bars=2, displacement_atr=0.8, min_fvg_atr=0.15)
    part = compute_ict_smc(df.iloc[:cut].copy(), left_bars=2, right_bars=2, displacement_atr=0.8, min_fvg_atr=0.15)
    _assert_frames_equal(full.iloc[:cut], part, f"ict@{cut}")


def test_mtf_pipeline_no_lookahead() -> None:
    ltf = _make_synthetic_ohlcv(1600, "15min", seed=42)
    # Build matching 4h HTF bars cleanly
    htf = ltf.set_index("datetime").resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_volume": "sum"}
    ).dropna().reset_index()
    htf["open_time"] = htf["datetime"].map(lambda t: int(t.timestamp() * 1000)).astype("int64")
    htf["close_time"] = htf["open_time"] + 4 * 3600 * 1000

    cfg = {
        "dow": {"left_bars": 2, "right_bars": 2, "min_atr_mult": 0.4},
        "elliott": {"left_bars": 2, "right_bars": 2, "min_wave_atr": 0.8, "allowed_phases": ["W2_RETRACE", "W3_IMPULSE", "W4_RETRACE"]},
        "ict": {"left_bars": 2, "right_bars": 2, "displacement_atr": 0.8, "min_fvg_atr": 0.15, "sweep_lookback_bars": 40, "sweep_recent_bars": 8, "fvg_max_age_bars": 24},
        "entry": {"order_type": "limit", "entry_depth": "fvg_ce", "sl_buffer_atr": 0.25},
        "use_macro_filter": False,
        "require_discount": False,
        "htf_mode": "either",
    }
    risk_cfg = {"max_funding_rate_abs": 0.001, "min_sl_pct": 0.002, "max_sl_pct": 0.015}

    full_feat = build_mtf_features(ltf, htf, cfg)
    full_sig = generate_signals(full_feat, cfg, risk_cfg)

    for cut in (400, 900, 1280):
        cut_open_ms = int(ltf["open_time"].iloc[cut - 1])
        ltf_part = ltf.iloc[:cut].copy()
        # Only HTF bars completely closed at or before cut_open_ms
        htf_part = htf[htf["close_time"] <= cut_open_ms].copy()
        part_feat = build_mtf_features(ltf_part, htf_part, cfg)
        part_sig = generate_signals(part_feat, cfg, risk_cfg)
        _assert_frames_equal(full_sig.iloc[:cut], part_sig, f"signals@{cut}")


@pytest.mark.parametrize("cut", [110, 212, 340, 520])
def test_intraday_smc_no_lookahead(cut: int) -> None:
    # Includes mid-Asia (bar 110 -> ~03:30 UTC day 2) and post-Asia (bar 212 -> ~05:00 UTC day 3) cuts
    df = _make_synthetic_ohlcv(600, "15min", seed=77)
    full = compute_intraday_smc(df, roll_short=16, roll_long=48, min_wick_ratio=0.25, vol_z_window=20)
    part = compute_intraday_smc(df.iloc[:cut].copy(), roll_short=16, roll_long=48, min_wick_ratio=0.25, vol_z_window=20)
    _assert_frames_equal(full.iloc[:cut], part, f"intraday_smc@{cut}")


@pytest.mark.parametrize("cut", [120, 250, 400])
def test_htf_regime_no_lookahead(cut: int) -> None:
    df = _make_synthetic_ohlcv(500, "4h", seed=88)
    full = compute_htf_regime(df, er_period=18, ema_fast=20, ema_slow=50)
    part = compute_htf_regime(df.iloc[:cut].copy(), er_period=18, ema_fast=20, ema_slow=50)
    _assert_frames_equal(full.iloc[:cut], part, f"htf_regime@{cut}")


def test_intraday_pipeline_no_lookahead() -> None:
    ltf = _make_synthetic_ohlcv(1200, "15min", seed=99)
    htf = ltf.set_index("datetime").resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_volume": "sum"}
    ).dropna().reset_index()
    htf["open_time"] = htf["datetime"].map(lambda t: int(t.timestamp() * 1000)).astype("int64")
    htf["close_time"] = htf["open_time"] + 4 * 3600 * 1000

    cfg = {
        "archetype": "COMBINED",
        "htf_filter": "none",
        "pool_mode": "any",
        "require_wick": False,
        "require_absorb": False,
        "retest_frac": 0.25,
        "sl_mode": "struct_swing",
        "sl_atr_mult": 1.2,
        "sl_buffer_atr": 0.15,
        "min_gap_bars": 2,
        "dow": {"left_bars": 2, "right_bars": 2, "min_atr_mult": 0.4},
        "elliott": {"left_bars": 2, "right_bars": 2, "min_wave_atr": 0.8},
        "ict": {"left_bars": 2, "right_bars": 2, "displacement_atr": 0.8, "min_fvg_atr": 0.15},
        "intraday": {"roll_short": 16, "roll_long": 48, "min_wick_ratio": 0.25, "vol_z_window": 20},
        "dynamic_tp": {"target_mode": "regime_adaptive", "min_dynamic_rr": 1.3, "max_dynamic_rr": 4.5, "min_tp1_rr": 1.0, "max_tp1_rr": 1.8},
    }
    risk_cfg = {"max_funding_rate_abs": 0.001, "min_sl_pct": 0.003, "max_sl_pct": 0.015}
    full_feat = build_intraday_features(ltf, htf, cfg)
    full_sig = generate_intraday_signals(full_feat, cfg, risk_cfg)

    for cut in (320, 650, 980):
        cut_open_ms = int(ltf["open_time"].iloc[cut - 1])
        ltf_part = ltf.iloc[:cut].copy()
        htf_part = htf[htf["close_time"] <= cut_open_ms].copy()
        part_feat = build_intraday_features(ltf_part, htf_part, cfg)
        part_sig = generate_intraday_signals(part_feat, cfg, risk_cfg)
        _assert_frames_equal(full_sig.iloc[:cut], part_sig, f"intraday_sig@{cut}")
