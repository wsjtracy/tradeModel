"""Strictly causal Elliott Wave state machine operating on confirmed Dow/ZigZag pivots.

Implements the three cardinal rules of Elliott impulse waves:
  1. Wave 2 never retraces more than 100% of Wave 1 (never violates P0).
  2. Wave 3 is never the shortest among impulse waves 1, 3, and 5.
  3. Wave 4 does not overlap Wave 1 price territory (with configurable crypto wick tolerance).

All pivots are appended strictly at their confirmation bar `t = pivot_bar + right_bars`,
guaranteeing zero lookahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.indicators.dow import compute_atr
from src.indicators.fibonacci import compute_extensions, compute_retracements


@dataclass
class _Pivot:
    idx: int          # bar index of pivot extremum
    conf_idx: int     # bar index when pivot was confirmed
    price: float
    kind: int         # +1 = swing high, -1 = swing low


def _append_alternating_pivot(pivots: List[_Pivot], new_p: _Pivot) -> None:
    """Keep pivots strictly alternating (H, L, H, L...), retaining the more extreme."""
    if not pivots:
        pivots.append(new_p)
        return
    last = pivots[-1]
    if last.kind == new_p.kind:
        if (new_p.kind == 1 and new_p.price >= last.price) or (
            new_p.kind == -1 and new_p.price <= last.price
        ):
            pivots[-1] = new_p
    else:
        pivots.append(new_p)


def _fib_score(actual: float, low_ok: float, opt_low: float, opt_high: float, high_ok: float) -> float:
    """Smooth score in [0, 1] peaking in [opt_low, opt_high] and tapering to 0 outside [low_ok, high_ok]."""
    if actual < low_ok or actual > high_ok:
        return 0.0
    if opt_low <= actual <= opt_high:
        return 1.0
    if actual < opt_low:
        return (actual - low_ok) / max(opt_low - low_ok, 1e-9)
    return (high_ok - actual) / max(high_ok - opt_high, 1e-9)


def compute_elliott_waves(
    df: pd.DataFrame,
    left_bars: int = 3,
    right_bars: int = 3,
    min_wave_atr: float = 1.0,
    w4_overlap_tolerance: float = 0.05,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal Elliott Wave bias, phase, confidence, and Fibonacci levels.

    Phases:
      - "NONE"
      - "W2_RETRACE": impulse P0->P1 formed, price pulling back into Fib retracement to launch W3
      - "W3_IMPULSE": price broke beyond P1 confirming W3 active (trend continuation)
      - "W4_RETRACE": W3 peak confirmed, price pulling back without overlapping P1 to launch W5
      - "W5_EXTENDED": W5 underway/extended (exhaustion warning; avoid chasing breakouts)
      - "ABC_CORRECT": corrective sequence after extended impulse
    """
    n = len(df)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    atr = compute_atr(df, period=atr_period)

    wave_bias = np.zeros(n, dtype=np.int8)
    wave_phase = np.full(n, "NONE", dtype=object)
    wave_conf = np.zeros(n, dtype=np.float64)
    fib_entry_low = np.full(n, np.nan, dtype=np.float64)
    fib_entry_high = np.full(n, np.nan, dtype=np.float64)
    fib_inv = np.full(n, np.nan, dtype=np.float64)
    fib_tp1 = np.full(n, np.nan, dtype=np.float64)
    fib_tp2 = np.full(n, np.nan, dtype=np.float64)

    pivots: List[_Pivot] = []

    for t in range(n):
        p = t - right_bars
        if p >= left_bars:
            w_start = p - left_bars
            w_end = t + 1
            win_h = high[w_start:w_end]
            win_l = low[w_start:w_end]
            ph = high[p]
            pl = low[p]
            a_p = max(atr[p], 1e-12)

            is_sh = (ph == win_h.max()) and (ph > high[p + 1 : w_end].max() if right_bars > 0 else True)
            is_sl = (pl == win_l.min()) and (pl < low[p + 1 : w_end].min() if right_bars > 0 else True)

            if is_sh and (ph - win_l.min()) < 0.5 * a_p:
                is_sh = False
            if is_sl and (win_h.max() - pl) < 0.5 * a_p:
                is_sl = False

            if is_sh and is_sl:
                # Choose whichever excursion is larger from previous close
                if abs(ph - close[p]) >= abs(pl - close[p]):
                    is_sl = False
                else:
                    is_sh = False

            if is_sh:
                _append_alternating_pivot(pivots, _Pivot(p, t, ph, 1))
            elif is_sl:
                _append_alternating_pivot(pivots, _Pivot(p, t, pl, -1))

        # Keep recent pivot buffer bounded for speed
        if len(pivots) > 20:
            pivots = pivots[-20:]

        c = close[t]
        cur_atr = max(atr[t], 1e-12)

        bias = 0
        phase = "NONE"
        conf = 0.0
        e_low = np.nan
        e_high = np.nan
        inv = np.nan
        tp1 = np.nan
        tp2 = np.nan

        npiv = len(pivots)

        # Try matching 5-pivot confirmed structure (P0..P4 -> W5/exhaustion)
        # or 4-pivot structure (P0..P3 -> W4 retrace)
        # or 3-pivot structure (P0..P2 -> W3 impulse)
        # or 2-pivot structure (P0..P1 -> W2 retrace)
        matched = False

        # --- Check Bullish / Bearish W5_EXTENDED (needs 5 pivots: P0, P1, P2, P3, P4) ---
        if npiv >= 5:
            p0, p1, p2, p3, p4 = pivots[-5:]
            # Bullish: L, H, L, H, L
            if p0.kind == -1 and p1.kind == 1 and p2.kind == -1 and p3.kind == 1 and p4.kind == -1:
                w1 = p1.price - p0.price
                w3 = p3.price - p2.price
                w5_cur = c - p4.price
                tol = w4_overlap_tolerance * w1
                if (
                    w1 >= min_wave_atr * cur_atr
                    and p2.price > p0.price                      # Rule 1
                    and p3.price > p1.price
                    and p4.price > p1.price - tol                # Rule 3 (with tolerance)
                    and p4.price > p2.price
                    and w3 >= 0.8 * w1
                ):
                    retrace_w4 = (p3.price - p4.price) / max(w3, 1e-12)
                    if 0.15 <= retrace_w4 <= 0.65 and c > p3.price:
                        # Rule 2 check
                        if w3 >= min(w1, max(w5_cur, 0.0)):
                            bias = 1
                            phase = "W5_EXTENDED"
                            conf = 0.55 * _fib_score(retrace_w4, 0.15, 0.236, 0.50, 0.65)
                            exts = compute_extensions(p0.price, p1.price, p4.price, 1)
                            tp1, tp2 = exts[1.000], exts[1.618]
                            inv = p4.price
                            matched = True
            # Bearish: H, L, H, L, H
            elif p0.kind == 1 and p1.kind == -1 and p2.kind == 1 and p3.kind == -1 and p4.kind == 1:
                w1 = p0.price - p1.price
                w3 = p2.price - p3.price
                w5_cur = p4.price - c
                tol = w4_overlap_tolerance * w1
                if (
                    w1 >= min_wave_atr * cur_atr
                    and p2.price < p0.price                      # Rule 1
                    and p3.price < p1.price
                    and p4.price < p1.price + tol                # Rule 3
                    and p4.price < p2.price
                    and w3 >= 0.8 * w1
                ):
                    retrace_w4 = (p4.price - p3.price) / max(w3, 1e-12)
                    if 0.15 <= retrace_w4 <= 0.65 and c < p3.price:
                        if w3 >= min(w1, max(w5_cur, 0.0)):
                            bias = -1
                            phase = "W5_EXTENDED"
                            conf = 0.55 * _fib_score(retrace_w4, 0.15, 0.236, 0.50, 0.65)
                            exts = compute_extensions(p0.price, p1.price, p4.price, -1)
                            tp1, tp2 = exts[1.000], exts[1.618]
                            inv = p4.price
                            matched = True

        # --- Check W4_RETRACE (needs 4 pivots: P0, P1, P2, P3) ---
        if not matched and npiv >= 4:
            p0, p1, p2, p3 = pivots[-4:]
            if p0.kind == -1 and p1.kind == 1 and p2.kind == -1 and p3.kind == 1:
                w1 = p1.price - p0.price
                w3 = p3.price - p2.price
                tol = w4_overlap_tolerance * w1
                if (
                    w1 >= min_wave_atr * cur_atr
                    and p2.price > p0.price                      # Rule 1
                    and p3.price > p1.price
                    and w3 >= 0.9 * w1
                    and c < p3.price                             # currently pulling back from P3
                    and c >= p1.price - tol                      # Rule 3 holds
                ):
                    retrace = (p3.price - c) / max(w3, 1e-12)
                    if 0.15 <= retrace <= 0.618:
                        rets = compute_retracements(p2.price, p3.price, 1)
                        exts = compute_extensions(p0.price, p1.price, c, 1)
                        bias = 1
                        phase = "W4_RETRACE"
                        conf = 0.85 * _fib_score(retrace, 0.15, 0.236, 0.50, 0.618)
                        e_low, e_high = rets[0.500], rets[0.236]
                        inv = p1.price - tol
                        tp1, tp2 = exts[1.000], max(p3.price, exts[1.272])
                        matched = True
            elif p0.kind == 1 and p1.kind == -1 and p2.kind == 1 and p3.kind == -1:
                w1 = p0.price - p1.price
                w3 = p2.price - p3.price
                tol = w4_overlap_tolerance * w1
                if (
                    w1 >= min_wave_atr * cur_atr
                    and p2.price < p0.price
                    and p3.price < p1.price
                    and w3 >= 0.9 * w1
                    and c > p3.price
                    and c <= p1.price + tol
                ):
                    retrace = (c - p3.price) / max(w3, 1e-12)
                    if 0.15 <= retrace <= 0.618:
                        rets = compute_retracements(p2.price, p3.price, -1)
                        exts = compute_extensions(p0.price, p1.price, c, -1)
                        bias = -1
                        phase = "W4_RETRACE"
                        conf = 0.85 * _fib_score(retrace, 0.15, 0.236, 0.50, 0.618)
                        e_low, e_high = rets[0.236], rets[0.500]
                        inv = p1.price + tol
                        tp1, tp2 = exts[1.000], min(p3.price, exts[1.272])
                        matched = True

        # --- Check W3_IMPULSE (needs 3 pivots: P0, P1, P2) ---
        if not matched and npiv >= 3:
            p0, p1, p2 = pivots[-3:]
            if p0.kind == -1 and p1.kind == 1 and p2.kind == -1:
                w1 = p1.price - p0.price
                if w1 >= min_wave_atr * cur_atr and p2.price > p0.price:
                    w2_ret = (p1.price - p2.price) / max(w1, 1e-12)
                    w3_ext = (c - p2.price) / max(w1, 1e-12)
                    if 0.236 <= w2_ret <= 0.90 and c > p2.price:
                        if w3_ext <= 2.618:
                            exts = compute_extensions(p0.price, p1.price, p2.price, 1)
                            bias = 1
                            phase = "W3_IMPULSE" if c > p1.price else "W2_RETRACE"
                            conf = _fib_score(w2_ret, 0.236, 0.50, 0.786, 0.90)
                            rets = compute_retracements(p0.price, p1.price, 1)
                            e_low, e_high = rets[0.786], rets[0.500]
                            inv = p0.price if phase == "W2_RETRACE" else p2.price
                            tp1, tp2 = exts[1.272], exts[1.618]
                            matched = True
            elif p0.kind == 1 and p1.kind == -1 and p2.kind == 1:
                w1 = p0.price - p1.price
                if w1 >= min_wave_atr * cur_atr and p2.price < p0.price:
                    w2_ret = (p2.price - p1.price) / max(w1, 1e-12)
                    w3_ext = (p2.price - c) / max(w1, 1e-12)
                    if 0.236 <= w2_ret <= 0.90 and c < p2.price:
                        if w3_ext <= 2.618:
                            exts = compute_extensions(p0.price, p1.price, p2.price, -1)
                            bias = -1
                            phase = "W3_IMPULSE" if c < p1.price else "W2_RETRACE"
                            conf = _fib_score(w2_ret, 0.236, 0.50, 0.786, 0.90)
                            rets = compute_retracements(p0.price, p1.price, -1)
                            e_low, e_high = rets[0.500], rets[0.786]
                            inv = p0.price if phase == "W2_RETRACE" else p2.price
                            tp1, tp2 = exts[1.272], exts[1.618]
                            matched = True

        # --- Check W2_RETRACE (needs 2 pivots: P0, P1) ---
        if not matched and npiv >= 2:
            p0, p1 = pivots[-2:]
            if p0.kind == -1 and p1.kind == 1:
                w1 = p1.price - p0.price
                if w1 >= min_wave_atr * cur_atr and p0.price < c < p1.price:
                    ret = (p1.price - c) / max(w1, 1e-12)
                    if 0.236 <= ret <= 0.886:
                        rets = compute_retracements(p0.price, p1.price, 1)
                        exts = compute_extensions(p0.price, p1.price, c, 1)
                        bias = 1
                        phase = "W2_RETRACE"
                        conf = _fib_score(ret, 0.236, 0.50, 0.786, 0.886)
                        e_low, e_high = rets[0.786], rets[0.500]
                        inv = p0.price
                        tp1, tp2 = exts[1.272], exts[1.618]
                        matched = True
            elif p0.kind == 1 and p1.kind == -1:
                w1 = p0.price - p1.price
                if w1 >= min_wave_atr * cur_atr and p1.price < c < p0.price:
                    ret = (c - p1.price) / max(w1, 1e-12)
                    if 0.236 <= ret <= 0.886:
                        rets = compute_retracements(p0.price, p1.price, -1)
                        exts = compute_extensions(p0.price, p1.price, c, -1)
                        bias = -1
                        phase = "W2_RETRACE"
                        conf = _fib_score(ret, 0.236, 0.50, 0.786, 0.886)
                        e_low, e_high = rets[0.500], rets[0.786]
                        inv = p0.price
                        tp1, tp2 = exts[1.272], exts[1.618]
                        matched = True

        # --- Check ABC_CORRECT fallback if prior W5 was extended and price broke P4 ---
        if not matched and npiv >= 3:
            pa, pb, pc = pivots[-3:]
            if pa.kind == 1 and pb.kind == -1 and pc.kind == 1:
                wa = pa.price - pb.price
                if wa >= min_wave_atr * cur_atr and pc.price < pa.price and c < pc.price:
                    ret_b = (pc.price - pb.price) / max(wa, 1e-12)
                    if 0.30 <= ret_b <= 0.90:
                        bias = -1
                        phase = "ABC_CORRECT"
                        conf = 0.6 * _fib_score(ret_b, 0.30, 0.50, 0.786, 0.90)
                        inv = pc.price
                        exts = compute_extensions(pa.price, pb.price, pc.price, -1)
                        tp1, tp2 = exts[1.000], exts[1.618]
            elif pa.kind == -1 and pb.kind == 1 and pc.kind == -1:
                wa = pb.price - pa.price
                if wa >= min_wave_atr * cur_atr and pc.price > pa.price and c > pc.price:
                    ret_b = (pb.price - pc.price) / max(wa, 1e-12)
                    if 0.30 <= ret_b <= 0.90:
                        bias = 1
                        phase = "ABC_CORRECT"
                        conf = 0.6 * _fib_score(ret_b, 0.30, 0.50, 0.786, 0.90)
                        inv = pc.price
                        exts = compute_extensions(pa.price, pb.price, pc.price, 1)
                        tp1, tp2 = exts[1.000], exts[1.618]

        wave_bias[t] = bias
        wave_phase[t] = phase
        wave_conf[t] = conf
        fib_entry_low[t] = e_low
        fib_entry_high[t] = e_high
        fib_inv[t] = inv
        fib_tp1[t] = tp1
        fib_tp2[t] = tp2

    return pd.DataFrame(
        {
            "wave_bias": wave_bias,
            "wave_phase": wave_phase,
            "wave_conf": wave_conf,
            "fib_entry_low": fib_entry_low,
            "fib_entry_high": fib_entry_high,
            "fib_inv": fib_inv,
            "fib_tp1": fib_tp1,
            "fib_tp2": fib_tp2,
        },
        index=df.index,
    )
