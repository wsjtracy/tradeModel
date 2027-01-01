"""Strictly causal intraday ICT/SMC liquidity pools, order-flow absorption, and regime indicators.

Every session pool (`pdh`/`pdl`, `p4h_high`/`p4h_low`, `asia_high`/`asia_low`, rolling N-bar extremes)
uses ONLY strictly completed prior periods. Future bars are never accessed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.indicators.dow import compute_atr


def compute_kaufman_er(close: np.ndarray, period: int = 18) -> np.ndarray:
    """Strictly causal Kaufman Efficiency Ratio in [0, 1]. Higher = cleaner trend."""
    n = len(close)
    er = np.zeros(n, dtype=np.float64)
    if n <= period:
        return er
    abs_diff = np.zeros(n, dtype=np.float64)
    abs_diff[1:] = np.abs(np.diff(close))
    csum = np.cumsum(abs_diff)
    for t in range(period, n):
        net = abs(close[t] - close[t - period])
        denom = csum[t] - csum[t - period]
        if denom > 1e-12:
            er[t] = net / denom
    return er


def compute_ema(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    alpha = 2.0 / (period + 1.0)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_htf_regime(df_htf: pd.DataFrame, er_period: int = 18, ema_fast: int = 20, ema_slow: int = 50) -> pd.DataFrame:
    """Compute strictly causal HTF regime metrics (ER, EMA trend slope, ATR%)."""
    close = df_htf["close"].to_numpy(dtype=np.float64)
    atr = compute_atr(df_htf, period=14)
    er = compute_kaufman_er(close, period=er_period)
    ef = compute_ema(close, ema_fast)
    es = compute_ema(close, ema_slow)
    ema_trend = np.where(ef > es, 1, np.where(ef < es, -1, 0)).astype(np.int8)
    ema_spread_pct = np.where(es > 1e-12, (ef - es) / es, 0.0)
    atr_pct = np.where(close > 1e-12, atr / close, 0.0)
    return pd.DataFrame(
        {
            "er": er,
            "ema_trend": ema_trend,
            "ema_spread_pct": ema_spread_pct,
            "atr_pct": atr_pct,
        },
        index=df_htf.index,
    )


def _rolling_zscore_causal(arr: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal rolling z-score using [t-window, t] stats (or prior window)."""
    s = pd.Series(arr)
    mean = s.shift(1).rolling(window, min_periods=max(5, window // 2)).mean()
    std = s.shift(1).rolling(window, min_periods=max(5, window // 2)).std()
    z = (s - mean) / std.replace(0.0, np.nan)
    return z.fillna(0.0).to_numpy(dtype=np.float64)


def compute_intraday_smc(
    df: pd.DataFrame,
    roll_short: int = 16,
    roll_long: int = 48,
    min_wick_ratio: float = 0.28,
    vol_z_window: int = 20,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal intraday session pools, sweeps, and order-flow absorption on 15m bars."""
    n = len(df)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    dt = df["datetime"]
    atr = compute_atr(df, period=atr_period)

    if "taker_delta" in df.columns:
        delta = df["taker_delta"].to_numpy(dtype=np.float64)
        delta_ratio = df["delta_ratio"].to_numpy(dtype=np.float64)
    elif "taker_buy_volume" in df.columns:
        tbv = df["taker_buy_volume"].to_numpy(dtype=np.float64)
        delta = 2.0 * tbv - vol
        delta_ratio = np.where(vol > 1e-12, delta / vol, 0.0)
    else:
        delta = np.zeros(n, dtype=np.float64)
        delta_ratio = np.zeros(n, dtype=np.float64)

    vol_z = _rolling_zscore_causal(vol, window=vol_z_window)
    delta_z = _rolling_zscore_causal(delta, window=vol_z_window)

    # Candle wick / close position geometry
    rng = np.maximum(hi - lo, 1e-12)
    lower_wick_ratio = (np.minimum(op, cl) - lo) / rng
    upper_wick_ratio = (hi - np.maximum(op, cl)) / rng
    close_pos = (cl - lo) / rng  # 0 = closed at low, 1 = closed at high

    # Prior rolling extremes (strictly excluding current bar t!)
    s_hi = pd.Series(hi)
    s_lo = pd.Series(lo)
    r_hi_s = s_hi.shift(1).rolling(roll_short, min_periods=roll_short).max().to_numpy(dtype=np.float64)
    r_lo_s = s_lo.shift(1).rolling(roll_short, min_periods=roll_short).min().to_numpy(dtype=np.float64)
    r_hi_l = s_hi.shift(1).rolling(roll_long, min_periods=roll_long).max().to_numpy(dtype=np.float64)
    r_lo_l = s_lo.shift(1).rolling(roll_long, min_periods=roll_long).min().to_numpy(dtype=np.float64)
    r_hi_48 = s_hi.shift(1).rolling(48, min_periods=24).max().to_numpy(dtype=np.float64)
    r_lo_48 = s_lo.shift(1).rolling(48, min_periods=24).min().to_numpy(dtype=np.float64)
    r_hi_96 = s_hi.shift(1).rolling(96, min_periods=48).max().to_numpy(dtype=np.float64)
    r_lo_96 = s_lo.shift(1).rolling(96, min_periods=48).min().to_numpy(dtype=np.float64)

    # Session & period pools (strictly causal bar-by-bar state machine)
    open_ms = df["open_time"].to_numpy(dtype=np.int64)
    day_id = open_ms // 86_400_000
    h4_id = open_ms // (4 * 3_600_000)
    hours = dt.dt.hour.to_numpy(dtype=np.int8)

    pdh = np.full(n, np.nan, dtype=np.float64)
    pdl = np.full(n, np.nan, dtype=np.float64)
    p4h_hi = np.full(n, np.nan, dtype=np.float64)
    p4h_lo = np.full(n, np.nan, dtype=np.float64)
    asia_hi = np.full(n, np.nan, dtype=np.float64)
    asia_lo = np.full(n, np.nan, dtype=np.float64)

    cur_day = -1
    cur_d_hi, cur_d_lo = np.nan, np.nan
    last_pdh, last_pdl = np.nan, np.nan

    cur_h4 = -1
    cur_h4_hi, cur_h4_lo = np.nan, np.nan
    last_p4h_hi, last_p4h_lo = np.nan, np.nan

    cur_asia_hi, cur_asia_lo = np.nan, np.nan
    asia_ready = False
    day_asia_hi, day_asia_lo = np.nan, np.nan

    for t in range(n):
        d = day_id[t]
        b4 = h4_id[t]
        hr = hours[t]

        # Day rollover -> finalize previous completed day
        if d != cur_day:
            if cur_day != -1:
                last_pdh = cur_d_hi
                last_pdl = cur_d_lo
            cur_day = d
            cur_d_hi = hi[t]
            cur_d_lo = lo[t]
            cur_asia_hi = np.nan
            cur_asia_lo = np.nan
            asia_ready = False
            day_asia_hi = np.nan
            day_asia_lo = np.nan
        else:
            if hi[t] > cur_d_hi:
                cur_d_hi = hi[t]
            if lo[t] < cur_d_lo:
                cur_d_lo = lo[t]

        # 4H block rollover -> finalize previous completed 4H block
        if b4 != cur_h4:
            if cur_h4 != -1:
                last_p4h_hi = cur_h4_hi
                last_p4h_lo = cur_h4_lo
            cur_h4 = b4
            cur_h4_hi = hi[t]
            cur_h4_lo = lo[t]
        else:
            if hi[t] > cur_h4_hi:
                cur_h4_hi = hi[t]
            if lo[t] < cur_h4_lo:
                cur_h4_lo = lo[t]

        # Emit strictly prior completed levels BEFORE updating current bar's Asia completion
        pdh[t] = last_pdh
        pdl[t] = last_pdl
        p4h_hi[t] = last_p4h_hi
        p4h_lo[t] = last_p4h_lo

        # Asia session accumulation: 00:00 <= hr < 07:00 UTC
        if hr < 7:
            cur_asia_hi = hi[t] if np.isnan(cur_asia_hi) else max(cur_asia_hi, hi[t])
            cur_asia_lo = lo[t] if np.isnan(cur_asia_lo) else min(cur_asia_lo, lo[t])
        else:
            if not asia_ready and not np.isnan(cur_asia_hi):
                day_asia_hi = cur_asia_hi
                day_asia_lo = cur_asia_lo
                asia_ready = True
            if asia_ready:
                asia_hi[t] = day_asia_hi
                asia_lo[t] = day_asia_lo

    # Pool sweep flags (wick breaks strictly beyond prior pool AND close reclaims inside)
    def _sweep_low(lvl_arr: np.ndarray) -> np.ndarray:
        return (~np.isnan(lvl_arr)) & (lo < lvl_arr) & (cl > lvl_arr)

    def _sweep_high(lvl_arr: np.ndarray) -> np.ndarray:
        return (~np.isnan(lvl_arr)) & (hi > lvl_arr) & (cl < lvl_arr)

    sw_pdl = _sweep_low(pdl)
    sw_pdh = _sweep_high(pdh)
    sw_p4l = _sweep_low(p4h_lo)
    sw_p4h = _sweep_high(p4h_hi)
    sw_al = _sweep_low(asia_lo)
    sw_ah = _sweep_high(asia_hi)
    sw_rls = _sweep_low(r_lo_s)
    sw_rhs = _sweep_high(r_hi_s)
    sw_rll = _sweep_low(r_lo_l)
    sw_rhl = _sweep_high(r_hi_l)

    bull_inst_sweep = sw_pdl | sw_al | sw_rll
    bear_inst_sweep = sw_pdh | sw_ah | sw_rhl
    bull_any_sweep = bull_inst_sweep | sw_p4l | sw_rls
    bear_any_sweep = bear_inst_sweep | sw_p4h | sw_rhs
    bull_session_sweep = sw_al | sw_pdl
    bear_session_sweep = sw_ah | sw_pdh

    # Wick rejection flags
    bull_wick = (lower_wick_ratio >= min_wick_ratio) & (close_pos >= 0.45)
    bear_wick = (upper_wick_ratio >= min_wick_ratio) & (close_pos <= 0.55)

    # Order-flow absorption: heavy volume surge + price closes back favorably (passive bids/asks absorbed market orders)
    bull_absorb = (vol_z >= 0.8) & (close_pos >= 0.50) & (delta_ratio >= -0.25)
    bear_absorb = (vol_z >= 0.8) & (close_pos <= 0.50) & (delta_ratio <= 0.25)

    # EMA20 / EMA50 on LTF for micro momentum alignment
    ef_ltf = compute_ema(cl, 20)
    es_ltf = compute_ema(cl, 50)
    ltf_ema_dir = np.where(ef_ltf > es_ltf, 1, np.where(ef_ltf < es_ltf, -1, 0)).astype(np.int8)

    # Killzone UTC tags (London + NY)
    in_london_ny = (hours >= 7) & (hours < 20)

    return pd.DataFrame(
        {
            "atr": atr,
            "vol_z": vol_z,
            "delta_z": delta_z,
            "delta_ratio": delta_ratio,
            "lower_wick_ratio": lower_wick_ratio,
            "upper_wick_ratio": upper_wick_ratio,
            "close_pos": close_pos,
            "pdh": pdh,
            "pdl": pdl,
            "p4h_hi": p4h_hi,
            "p4h_lo": p4h_lo,
            "asia_hi": asia_hi,
            "asia_lo": asia_lo,
            "r_hi_s": r_hi_s,
            "r_lo_s": r_lo_s,
            "r_hi_l": r_hi_l,
            "r_lo_l": r_lo_l,
            "r_hi_48": r_hi_48,
            "r_lo_48": r_lo_48,
            "r_hi_96": r_hi_96,
            "r_lo_96": r_lo_96,
            "bull_inst_sweep": bull_inst_sweep,
            "bear_inst_sweep": bear_inst_sweep,
            "bull_any_sweep": bull_any_sweep,
            "bear_any_sweep": bear_any_sweep,
            "bull_session_sweep": bull_session_sweep,
            "bear_session_sweep": bear_session_sweep,
            "bull_wick": bull_wick,
            "bear_wick": bear_wick,
            "bull_absorb": bull_absorb,
            "bear_absorb": bear_absorb,
            "ltf_ema_dir": ltf_ema_dir,
            "in_london_ny": in_london_ny,
        },
        index=df.index,
    )
