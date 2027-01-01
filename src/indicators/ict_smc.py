"""Strictly causal ICT / Smart Money Concepts (SMC) detector for lower timeframes.

Detects on closed bars only (zero lookahead):
  - Wilder ATR & displacement candles
  - Un-swept Liquidity Pools (BSL/SSL) and Wick Sweeps + Reclaims
  - Market Structure Shift (MSS / CHoCH) and Break of Structure (BOS)
  - Fair Value Gaps (FVG) with Consequent Encroachment (50% midpoint)
  - Order Blocks (OB) immediately preceding displacement MSS/BOS
  - ICT Killzone session flags (UTC)
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np
import pandas as pd

from src.indicators.dow import compute_atr


def _killzone_flags(dt_series: pd.Series) -> np.ndarray:
    """Return True during ICT major killzones (London 07-10, NY AM 12-15, NY PM 18-20 UTC)."""
    hours = dt_series.dt.hour.to_numpy()
    london = (hours >= 7) & (hours < 10)
    ny_am = (hours >= 12) & (hours < 15)
    ny_pm = (hours >= 18) & (hours < 20)
    return london | ny_am | ny_pm


def compute_ict_smc(
    df: pd.DataFrame,
    left_bars: int = 2,
    right_bars: int = 2,
    displacement_atr: float = 1.0,
    min_fvg_atr: float = 0.25,
    sweep_lookback_bars: int = 40,
    sweep_recent_bars: int = 8,
    fvg_max_age_bars: int = 24,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal ICT/SMC features for every bar of `df`."""
    n = len(df)
    op = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    atr = compute_atr(df, period=atr_period)

    body = np.abs(close - op)
    disp_bull = (close > op) & (body >= displacement_atr * atr)
    disp_bear = (close < op) & (body >= displacement_atr * atr)

    in_killzone = _killzone_flags(df["datetime"]) if "datetime" in df.columns else np.ones(n, dtype=bool)

    bull_sweep = np.zeros(n, dtype=bool)
    bear_sweep = np.zeros(n, dtype=bool)
    bull_sweep_recent = np.zeros(n, dtype=bool)
    bear_sweep_recent = np.zeros(n, dtype=bool)
    bull_sweep_low = np.full(n, np.nan, dtype=np.float64)
    bear_sweep_high = np.full(n, np.nan, dtype=np.float64)

    bull_mss = np.zeros(n, dtype=bool)
    bear_mss = np.zeros(n, dtype=bool)
    bull_fvg = np.zeros(n, dtype=bool)
    bear_fvg = np.zeros(n, dtype=bool)

    # Latest active FVG / OB levels for entry placement
    bull_fvg_low = np.full(n, np.nan, dtype=np.float64)
    bull_fvg_high = np.full(n, np.nan, dtype=np.float64)
    bull_fvg_ce = np.full(n, np.nan, dtype=np.float64)
    bull_fvg_age = np.full(n, -1, dtype=np.int32)

    bear_fvg_low = np.full(n, np.nan, dtype=np.float64)
    bear_fvg_high = np.full(n, np.nan, dtype=np.float64)
    bear_fvg_ce = np.full(n, np.nan, dtype=np.float64)
    bear_fvg_age = np.full(n, -1, dtype=np.int32)

    bull_ob_low = np.full(n, np.nan, dtype=np.float64)
    bull_ob_high = np.full(n, np.nan, dtype=np.float64)
    bear_ob_low = np.full(n, np.nan, dtype=np.float64)
    bear_ob_high = np.full(n, np.nan, dtype=np.float64)

    ltf_trend = np.zeros(n, dtype=np.int8)

    # Active liquidity pools: deque of (confirmed_bar_idx, pivot_price)
    bsl_pool: Deque[Tuple[int, float]] = deque()
    ssl_pool: Deque[Tuple[int, float]] = deque()

    last_sh = np.nan
    last_sl = np.nan
    sh_broken = False
    sl_broken = False

    last_bull_sweep_idx = -10_000
    last_bear_sweep_idx = -10_000
    last_bull_sweep_px = np.nan
    last_bear_sweep_px = np.nan

    # Active latest unmitigated FVG
    act_bfvg = None  # (created_idx, lo, hi, ce)
    act_sfvg = None

    # Active latest OB
    act_bob = None  # (created_idx, lo, hi)
    act_sob = None

    cur_trend = 0

    for t in range(n):
        c = close[t]
        h = high[t]
        l = low[t]
        a = max(atr[t], 1e-12)

        # 1. Confirm LTF swing pivots strictly at t = p + right_bars
        p = t - right_bars
        if p >= left_bars:
            w_start = p - left_bars
            w_end = t + 1
            win_h = high[w_start:w_end]
            win_l = low[w_start:w_end]
            ph = high[p]
            pl = low[p]
            is_sh = (ph == win_h.max()) and (ph > high[p + 1 : w_end].max() if right_bars > 0 else True)
            is_sl = (pl == win_l.min()) and (pl < low[p + 1 : w_end].min() if right_bars > 0 else True)
            if is_sh:
                bsl_pool.append((t, ph))
                last_sh = ph
                sh_broken = False
            if is_sl:
                ssl_pool.append((t, pl))
                last_sl = pl
                sl_broken = False

        # Expire old liquidity levels
        while bsl_pool and (t - bsl_pool[0][0]) > sweep_lookback_bars:
            bsl_pool.popleft()
        while ssl_pool and (t - ssl_pool[0][0]) > sweep_lookback_bars:
            ssl_pool.popleft()

        # 2. Detect Liquidity Sweeps (wick breaks pool level & closes back inside)
        if ssl_pool:
            remaining_ssl = deque()
            swept_low = np.nan
            for idx, lvl in ssl_pool:
                if l < lvl and c > lvl:
                    bull_sweep[t] = True
                    swept_low = l if np.isnan(swept_low) else min(swept_low, l)
                elif c < lvl:
                    # Cleanly broken down, remove from pool
                    pass
                else:
                    remaining_ssl.append((idx, lvl))
            ssl_pool = remaining_ssl
            if bull_sweep[t]:
                last_bull_sweep_idx = t
                last_bull_sweep_px = swept_low

        if bsl_pool:
            remaining_bsl = deque()
            swept_high = np.nan
            for idx, lvl in bsl_pool:
                if h > lvl and c < lvl:
                    bear_sweep[t] = True
                    swept_high = h if np.isnan(swept_high) else max(swept_high, h)
                elif c > lvl:
                    pass
                else:
                    remaining_bsl.append((idx, lvl))
            bsl_pool = remaining_bsl
            if bear_sweep[t]:
                last_bear_sweep_idx = t
                last_bear_sweep_px = swept_high

        if (t - last_bull_sweep_idx) <= sweep_recent_bars:
            bull_sweep_recent[t] = True
            bull_sweep_low[t] = last_bull_sweep_px
        if (t - last_bear_sweep_idx) <= sweep_recent_bars:
            bear_sweep_recent[t] = True
            bear_sweep_high[t] = last_bear_sweep_px

        # 3. Market Structure Shift (MSS / BOS) on close
        if not np.isnan(last_sh) and not sh_broken and c > last_sh:
            bull_mss[t] = True
            sh_broken = True
            cur_trend = 1
            # Find last bearish candle in preceding 1..6 bars as Bullish OB
            for k in range(t - 1, max(t - 7, -1), -1):
                if close[k] < op[k]:
                    act_bob = (t, low[k], max(op[k], close[k]))
                    break
        elif not np.isnan(last_sl) and not sl_broken and c < last_sl:
            bear_mss[t] = True
            sl_broken = True
            cur_trend = -1
            for k in range(t - 1, max(t - 7, -1), -1):
                if close[k] > op[k]:
                    act_sob = (t, min(op[k], close[k]), high[k])
                    break

        # 4. Fair Value Gap (confirmed on close of bar t)
        if t >= 2:
            b_gap = low[t] - high[t - 2]
            if b_gap > 0 and b_gap >= min_fvg_atr * a:
                bull_fvg[t] = True
                f_lo, f_hi = high[t - 2], low[t]
                act_bfvg = (t, f_lo, f_hi, 0.5 * (f_lo + f_hi))

            s_gap = low[t - 2] - high[t]
            if s_gap > 0 and s_gap >= min_fvg_atr * a:
                bear_fvg[t] = True
                f_lo, f_hi = high[t], low[t - 2]
                act_sfvg = (t, f_lo, f_hi, 0.5 * (f_lo + f_hi))

        # Expire or mitigate active FVG/OB
        if act_bfvg is not None:
            c_idx, f_lo, f_hi, f_ce = act_bfvg
            if (t - c_idx) > fvg_max_age_bars or c < f_lo:
                act_bfvg = None
            else:
                bull_fvg_low[t] = f_lo
                bull_fvg_high[t] = f_hi
                bull_fvg_ce[t] = f_ce
                bull_fvg_age[t] = t - c_idx

        if act_sfvg is not None:
            c_idx, f_lo, f_hi, f_ce = act_sfvg
            if (t - c_idx) > fvg_max_age_bars or c > f_hi:
                act_sfvg = None
            else:
                bear_fvg_low[t] = f_lo
                bear_fvg_high[t] = f_hi
                bear_fvg_ce[t] = f_ce
                bear_fvg_age[t] = t - c_idx

        if act_bob is not None:
            c_idx, ob_lo, ob_hi = act_bob
            if (t - c_idx) > fvg_max_age_bars * 2 or c < ob_lo:
                act_bob = None
            else:
                bull_ob_low[t] = ob_lo
                bull_ob_high[t] = ob_hi

        if act_sob is not None:
            c_idx, ob_lo, ob_hi = act_sob
            if (t - c_idx) > fvg_max_age_bars * 2 or c > ob_hi:
                act_sob = None
            else:
                bear_ob_low[t] = ob_lo
                bear_ob_high[t] = ob_hi

        ltf_trend[t] = cur_trend

    return pd.DataFrame(
        {
            "atr": atr,
            "disp_bull": disp_bull,
            "disp_bear": disp_bear,
            "in_killzone": in_killzone,
            "bull_sweep": bull_sweep,
            "bear_sweep": bear_sweep,
            "bull_sweep_recent": bull_sweep_recent,
            "bear_sweep_recent": bear_sweep_recent,
            "bull_sweep_low": bull_sweep_low,
            "bear_sweep_high": bear_sweep_high,
            "bull_mss": bull_mss,
            "bear_mss": bear_mss,
            "bull_fvg": bull_fvg,
            "bear_fvg": bear_fvg,
            "bull_fvg_low": bull_fvg_low,
            "bull_fvg_high": bull_fvg_high,
            "bull_fvg_ce": bull_fvg_ce,
            "bull_fvg_age": bull_fvg_age,
            "bear_fvg_low": bear_fvg_low,
            "bear_fvg_high": bear_fvg_high,
            "bear_fvg_ce": bear_fvg_ce,
            "bear_fvg_age": bear_fvg_age,
            "bull_ob_low": bull_ob_low,
            "bull_ob_high": bull_ob_high,
            "bear_ob_low": bear_ob_low,
            "bear_ob_high": bear_ob_high,
            "ltf_trend": ltf_trend,
        },
        index=df.index,
    )
