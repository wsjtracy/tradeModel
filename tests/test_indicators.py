"""Unit tests for Dow Theory, Fibonacci, Elliott Wave cardinal rules, and ICT/SMC detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.indicators.dow import compute_dow_structure
from src.indicators.elliott import compute_elliott_waves
from src.indicators.fibonacci import compute_extensions, compute_retracements, in_ote_zone
from src.indicators.ict_smc import compute_ict_smc


def _df_from_ohlc(ohlc):
    dt = pd.date_range("2025-01-01", periods=len(ohlc), freq="15min", tz="UTC")
    df = pd.DataFrame(ohlc, columns=["open", "high", "low", "close"])
    df["datetime"] = dt
    df["volume"] = 100.0
    return df


def test_fibonacci_retracements_and_extensions() -> None:
    rets = compute_retracements(100.0, 200.0, direction=1)
    assert abs(rets[0.500] - 150.0) < 1e-9
    assert abs(rets[0.618] - 138.2) < 1e-9
    assert abs(rets[0.786] - 121.4) < 1e-9
    assert in_ote_zone(135.0, 100.0, 200.0, 1)
    assert not in_ote_zone(190.0, 100.0, 200.0, 1)

    exts = compute_extensions(100.0, 200.0, 150.0, direction=1)
    assert abs(exts[1.000] - 250.0) < 1e-9
    assert abs(exts[1.618] - 311.8) < 1e-9


def test_dow_confirmation_delay_exact() -> None:
    # Clear peak at index 4; with right_bars=2, MUST confirm ONLY at index 6!
    prices = [10, 11, 12, 14, 20, 15, 13, 12, 11, 10]
    ohlc = [(p, p + 0.5, p - 0.5, p) for p in prices]
    df = _df_from_ohlc(ohlc)
    dow = compute_dow_structure(df, left_bars=2, right_bars=2, min_atr_mult=0.0)
    assert not dow["sh_confirmed"].iloc[:6].any()
    assert bool(dow["sh_confirmed"].iloc[6]) is True
    assert abs(dow["sh_price"].iloc[6] - 20.5) < 1e-9


def test_elliott_wave_detects_bullish_impulse_and_respects_rule1() -> None:
    # Construct clean bullish impulse wave: P0=100 -> P1=120 -> P2=108 (0.60 retrace) -> P3=145
    pts = [104, 102, 100, 103, 108, 114, 120, 116, 112, 108, 112, 118, 125, 132, 140, 145, 142, 138, 135]
    ohlc = [(p, p + 0.6, p - 0.6, p) for p in pts]
    df = _df_from_ohlc(ohlc)
    ew = compute_elliott_waves(df, left_bars=2, right_bars=2, min_wave_atr=0.5)
    # Should detect bullish W2_RETRACE or W3_IMPULSE after P1 confirmed
    bull_phases = set(ew.loc[ew["wave_bias"] == 1, "wave_phase"].tolist())
    assert ("W2_RETRACE" in bull_phases) or ("W3_IMPULSE" in bull_phases)


def test_ict_bullish_fvg_detection() -> None:
    ohlc = [
        (100, 101, 99, 100.5),   # bar 0
        (100.5, 105, 100.5, 104.8),  # bar 1 strong displacement
        (104.8, 106, 103.0, 105.5),  # bar 2 low=103 > bar0 high=101 -> FVG [101, 103], CE=102
    ]
    df = _df_from_ohlc(ohlc)
    ict = compute_ict_smc(df, left_bars=1, right_bars=1, displacement_atr=0.5, min_fvg_atr=0.1)
    assert bool(ict["bull_fvg"].iloc[2]) is True
    assert abs(ict["bull_fvg_low"].iloc[2] - 101.0) < 1e-9
    assert abs(ict["bull_fvg_high"].iloc[2] - 103.0) < 1e-9
    assert abs(ict["bull_fvg_ce"].iloc[2] - 102.0) < 1e-9
