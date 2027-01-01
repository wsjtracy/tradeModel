"""Strictly causal Dow Theory market structure and dealing range detector.

Every swing pivot occurring at bar `i` is ONLY emitted and visible at
confirmation bar `t = i + right_bars`. Future bars are never accessed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)
    atr = np.empty(n, dtype=np.float64)
    alpha = 1.0 / period
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
    return atr


def compute_dow_structure(
    df: pd.DataFrame,
    left_bars: int = 3,
    right_bars: int = 3,
    min_atr_mult: float = 0.5,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal Dow structure, trend state, and dealing range.

    Returns a DataFrame indexed identically to `df` with columns:
      - atr: Wilder ATR
      - sh_confirmed, sl_confirmed: bool flags at confirmation bar `t`
      - sh_price, sl_price: price of newly confirmed pivot (NaN if none)
      - last_sh, prev_sh, last_sl, prev_sl: last two confirmed swing prices
      - dow_trend: +1 (bullish HH/HL or BOS up), -1 (bearish LH/LL or BOS down), 0 (neutral)
      - dow_bos_up, dow_bos_dn: bool close-based Break of Structure
      - range_high, range_low, equilibrium, discount_pct
    """
    n = len(df)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    atr = compute_atr(df, period=atr_period)

    sh_conf = np.zeros(n, dtype=bool)
    sl_conf = np.zeros(n, dtype=bool)
    sh_val = np.full(n, np.nan, dtype=np.float64)
    sl_val = np.full(n, np.nan, dtype=np.float64)

    last_sh_arr = np.full(n, np.nan, dtype=np.float64)
    prev_sh_arr = np.full(n, np.nan, dtype=np.float64)
    last_sl_arr = np.full(n, np.nan, dtype=np.float64)
    prev_sl_arr = np.full(n, np.nan, dtype=np.float64)

    dow_trend = np.zeros(n, dtype=np.int8)
    dow_bos_up = np.zeros(n, dtype=bool)
    dow_bos_dn = np.zeros(n, dtype=bool)

    range_high = np.full(n, np.nan, dtype=np.float64)
    range_low = np.full(n, np.nan, dtype=np.float64)
    equilibrium = np.full(n, np.nan, dtype=np.float64)
    discount_pct = np.full(n, 0.5, dtype=np.float64)

    l_sh = np.nan
    p_sh = np.nan
    l_sl = np.nan
    p_sl = np.nan
    l_sh_idx = -1
    l_sl_idx = -1

    broken_sh = False
    broken_sl = False
    trend = 0
    r_high = np.nan
    r_low = np.nan

    for t in range(n):
        c = close[t]
        p = t - right_bars
        if p >= left_bars:
            w_start = p - left_bars
            w_end = t + 1  # inclusive of t = p + right_bars
            win_h = high[w_start:w_end]
            win_l = low[w_start:w_end]
            ph = high[p]
            pl = low[p]
            a_p = atr[p]

            # Strict uniqueness on right side avoids double-firing flat tops
            is_sh = (ph == win_h.max()) and (ph > high[p + 1 : w_end].max() if right_bars > 0 else True)
            is_sl = (pl == win_l.min()) and (pl < low[p + 1 : w_end].min() if right_bars > 0 else True)

            if is_sh and min_atr_mult > 0:
                if (ph - win_l.min()) < min_atr_mult * a_p:
                    is_sh = False
            if is_sl and min_atr_mult > 0:
                if (win_h.max() - pl) < min_atr_mult * a_p:
                    is_sl = False

            if is_sh:
                sh_conf[t] = True
                sh_val[t] = ph
                p_sh = l_sh
                l_sh = ph
                l_sh_idx = p
                broken_sh = False

            if is_sl:
                sl_conf[t] = True
                sl_val[t] = pl
                p_sl = l_sl
                l_sl = pl
                l_sl_idx = p
                broken_sl = False

        # Close-based BOS
        if not np.isnan(l_sh) and not broken_sh and c > l_sh:
            dow_bos_up[t] = True
            broken_sh = True
            trend = 1
        elif not np.isnan(l_sl) and not broken_sl and c < l_sl:
            dow_bos_dn[t] = True
            broken_sl = True
            trend = -1

        # Classic Dow HH/HL vs LH/LL reinforcement
        if not (np.isnan(l_sh) or np.isnan(p_sh) or np.isnan(l_sl) or np.isnan(p_sl)):
            hh = l_sh > p_sh
            hl = l_sl > p_sl
            lh = l_sh < p_sh
            ll = l_sl < p_sl
            if hh and hl:
                trend = 1
            elif lh and ll:
                trend = -1
            elif not dow_bos_up[t] and not dow_bos_dn[t]:
                if trend == 1 and ll:
                    trend = 0
                elif trend == -1 and hh:
                    trend = 0

        # Active dealing range: anchor from last confirmed swing pair, dynamically expanded by live price
        if not np.isnan(l_sh) and not np.isnan(l_sl):
            if trend >= 0:
                # Bullish dealing range: from latest confirmed swing low to highest high since
                base_low = l_sl
                base_high = max(l_sh, high[t]) if np.isnan(r_high) or broken_sh else max(l_sh, r_high)
                if base_low >= base_high:
                    base_low = min(l_sl, low[t])
                    base_high = max(l_sh, high[t])
                r_low, r_high = base_low, base_high
            else:
                base_high = l_sh
                base_low = min(l_sl, low[t]) if np.isnan(r_low) or broken_sl else min(l_sl, r_low)
                if base_low >= base_high:
                    base_low = min(l_sl, low[t])
                    base_high = max(l_sh, high[t])
                r_low, r_high = base_low, base_high
        elif not np.isnan(l_sh) and not np.isnan(l_sl):
            r_low, r_high = min(l_sl, l_sh), max(l_sl, l_sh)

        last_sh_arr[t] = l_sh
        prev_sh_arr[t] = p_sh
        last_sl_arr[t] = l_sl
        prev_sl_arr[t] = p_sl
        dow_trend[t] = trend
        range_high[t] = r_high
        range_low[t] = r_low
        if not np.isnan(r_high) and not np.isnan(r_low) and r_high > r_low:
            eq = 0.5 * (r_high + r_low)
            equilibrium[t] = eq
            discount_pct[t] = (c - r_low) / (r_high - r_low)

    return pd.DataFrame(
        {
            "atr": atr,
            "sh_confirmed": sh_conf,
            "sl_confirmed": sl_conf,
            "sh_price": sh_val,
            "sl_price": sl_val,
            "last_sh": last_sh_arr,
            "prev_sh": prev_sh_arr,
            "last_sl": last_sl_arr,
            "prev_sl": prev_sl_arr,
            "dow_trend": dow_trend,
            "dow_bos_up": dow_bos_up,
            "dow_bos_dn": dow_bos_dn,
            "range_high": range_high,
            "range_low": range_low,
            "equilibrium": equilibrium,
            "discount_pct": discount_pct,
        },
        index=df.index,
    )
