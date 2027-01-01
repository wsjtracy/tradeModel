"""Strict non-lookahead multi-timeframe (HTF -> LTF) alignment and signal generator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.indicators.dow import compute_dow_structure
from src.indicators.elliott import compute_elliott_waves
from src.indicators.ict_smc import compute_ict_smc


def _prefix_cols(df: pd.DataFrame, prefix: str, keep: List[str]) -> pd.DataFrame:
    out = df[keep].copy()
    out.columns = [f"{prefix}_{c}" for c in keep]
    return out


def build_mtf_features(
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    cfg: Dict[str, Any],
    df_macro: Optional[pd.DataFrame] = None,
    df_funding: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute indicators independently on each timeframe and merge strictly causally.

    An LTF bar opening at `ltf.open_time` ONLY receives HTF / macro bars whose
    `close_time <= ltf.open_time`. Funding rate filter only sees funding settled
    at `funding_time <= ltf.open_time`.
    """
    dow_cfg = cfg["dow"]
    ew_cfg = cfg["elliott"]
    ict_cfg = cfg["ict"]

    # 1. HTF Dow + Elliott
    htf_dow = compute_dow_structure(
        df_htf,
        left_bars=dow_cfg.get("left_bars", 3),
        right_bars=dow_cfg.get("right_bars", 3),
        min_atr_mult=dow_cfg.get("min_atr_mult", 0.5),
    )
    htf_ew = compute_elliott_waves(
        df_htf,
        left_bars=ew_cfg.get("left_bars", 3),
        right_bars=ew_cfg.get("right_bars", 3),
        min_wave_atr=ew_cfg.get("min_wave_atr", 1.0),
        w4_overlap_tolerance=ew_cfg.get("w4_overlap_tolerance", 0.05),
    )
    htf_feat = pd.concat(
        [
            df_htf[["close_time"]].reset_index(drop=True),
            _prefix_cols(
                htf_dow.reset_index(drop=True),
                "htf",
                ["atr", "dow_trend", "range_high", "range_low", "equilibrium", "discount_pct", "last_sh", "last_sl"],
            ),
            _prefix_cols(
                htf_ew.reset_index(drop=True),
                "htf",
                ["wave_bias", "wave_phase", "wave_conf", "fib_entry_low", "fib_entry_high", "fib_inv", "fib_tp1", "fib_tp2"],
            ),
        ],
        axis=1,
    ).sort_values("close_time")

    # 2. LTF ICT/SMC
    ltf_ict = compute_ict_smc(
        df_ltf,
        left_bars=ict_cfg.get("left_bars", 2),
        right_bars=ict_cfg.get("right_bars", 2),
        displacement_atr=ict_cfg.get("displacement_atr", 1.0),
        min_fvg_atr=ict_cfg.get("min_fvg_atr", 0.25),
        sweep_lookback_bars=ict_cfg.get("sweep_lookback_bars", 40),
        sweep_recent_bars=ict_cfg.get("sweep_recent_bars", 8),
        fvg_max_age_bars=ict_cfg.get("fvg_max_age_bars", 24),
    )
    base = pd.concat(
        [df_ltf.reset_index(drop=True), ltf_ict.reset_index(drop=True)],
        axis=1,
    ).sort_values("open_time")

    # Strict backward merge: htf.close_time <= ltf.open_time
    merged = pd.merge_asof(
        base,
        htf_feat,
        left_on="open_time",
        right_on="close_time",
        direction="backward",
        suffixes=("", "_htf_drop"),
    )
    if "close_time_htf_drop" in merged.columns:
        merged = merged.drop(columns=["close_time_htf_drop"])

    # 3. Optional Macro TF (e.g. 1D)
    if df_macro is not None:
        m_dow = compute_dow_structure(df_macro, left_bars=2, right_bars=2, min_atr_mult=0.4)
        m_feat = pd.DataFrame(
            {
                "macro_close_time": df_macro["close_time"].to_numpy(dtype=np.int64),
                "macro_dow_trend": m_dow["dow_trend"].to_numpy(dtype=np.int8),
                "macro_discount_pct": m_dow["discount_pct"].to_numpy(dtype=np.float64),
            }
        ).sort_values("macro_close_time")
        merged = pd.merge_asof(
            merged,
            m_feat,
            left_on="open_time",
            right_on="macro_close_time",
            direction="backward",
        ).drop(columns=["macro_close_time"])
    else:
        merged["macro_dow_trend"] = 0
        merged["macro_discount_pct"] = 0.5

    # 4. Funding rate (latest settled <= ltf.open_time)
    if df_funding is not None and not df_funding.empty:
        f_feat = df_funding[["funding_time", "funding_rate"]].sort_values("funding_time").copy()
        merged = pd.merge_asof(
            merged,
            f_feat,
            left_on="open_time",
            right_on="funding_time",
            direction="backward",
        ).drop(columns=["funding_time"])
        merged["funding_rate"] = merged["funding_rate"].fillna(0.0)
    else:
        merged["funding_rate"] = 0.0

    # Fill initial NaNs cleanly
    merged["htf_dow_trend"] = merged["htf_dow_trend"].fillna(0).astype(np.int8)
    merged["htf_wave_bias"] = merged["htf_wave_bias"].fillna(0).astype(np.int8)
    merged["htf_wave_phase"] = merged["htf_wave_phase"].fillna("NONE")
    merged["htf_wave_conf"] = merged["htf_wave_conf"].fillna(0.0)
    merged["htf_discount_pct"] = merged["htf_discount_pct"].fillna(0.5)
    return merged.reset_index(drop=True)


def generate_signals(
    features: pd.DataFrame,
    cfg: Dict[str, Any],
    risk_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Generate causal entry signals on every closed LTF bar from merged MTF features.

    Returns a DataFrame indexed identically to `features` with columns:
      - signal_dir: +1 (Long), -1 (Short), 0 (None)
      - entry_price: proposed Limit (or Market) price
      - stop_price: structural invalidation SL price
      - tp_fib_price: optional HTF Fibonacci target price (NaN if unavailable)
      - trigger_type: string describing ICT trigger
      - wave_phase: HTF Elliott Wave phase at signal bar
    """
    n = len(features)
    ew_cfg = cfg["elliott"]
    ict_cfg = cfg["ict"]
    entry_cfg = cfg["entry"]

    allowed_phases = set(ew_cfg.get("allowed_phases", ["W2_RETRACE", "W3_IMPULSE", "W4_RETRACE"]))
    use_macro = bool(cfg.get("use_macro_filter", False))
    require_macro_agree = bool(cfg.get("require_macro_agree", False))
    use_killzones = bool(ict_cfg.get("use_killzones", False))
    require_sweep = bool(ict_cfg.get("require_sweep", False))
    require_fvg_fresh = bool(ict_cfg.get("require_fvg_fresh", False))
    require_discount = bool(cfg.get("require_discount", True))
    discount_max = float(cfg.get("discount_max", 0.55))
    premium_min = float(cfg.get("premium_min", 0.45))
    min_wave_conf = float(ew_cfg.get("min_conf", 0.0))
    order_type = entry_cfg.get("order_type", "limit")
    entry_depth = entry_cfg.get("entry_depth", "fvg_ce")
    sl_buffer_atr = float(entry_cfg.get("sl_buffer_atr", 0.25))
    max_fund_abs = float(risk_cfg.get("max_funding_rate_abs", 0.0006))
    min_sl_pct = float(risk_cfg.get("min_sl_pct", 0.0030))
    max_sl_pct = float(risk_cfg.get("max_sl_pct", 0.0120))
    allowed_dirs = set(cfg.get("allowed_dirs", [1, -1]))
    htf_mode = cfg.get("htf_mode", "both")  # "both", "dow_only", "wave_only", "either"

    close = features["close"].to_numpy(dtype=np.float64)
    high = features["high"].to_numpy(dtype=np.float64)
    low = features["low"].to_numpy(dtype=np.float64)
    atr = features["atr"].to_numpy(dtype=np.float64)
    in_kz = features["in_killzone"].to_numpy(dtype=bool)
    fund = features["funding_rate"].to_numpy(dtype=np.float64)

    htf_dow = features["htf_dow_trend"].to_numpy(dtype=np.int8)
    htf_wb = features["htf_wave_bias"].to_numpy(dtype=np.int8)
    htf_wp = features["htf_wave_phase"].to_numpy()
    htf_wc = features["htf_wave_conf"].to_numpy(dtype=np.float64)
    htf_disc = features["htf_discount_pct"].to_numpy(dtype=np.float64)
    htf_tp2 = features["htf_fib_tp2"].to_numpy(dtype=np.float64)
    macro_dow = features["macro_dow_trend"].to_numpy(dtype=np.int8)

    b_sweep = features["bull_sweep_recent"].to_numpy(dtype=bool)
    s_sweep = features["bear_sweep_recent"].to_numpy(dtype=bool)
    b_sweep_low = features["bull_sweep_low"].to_numpy(dtype=np.float64)
    s_sweep_high = features["bear_sweep_high"].to_numpy(dtype=np.float64)
    b_mss = features["bull_mss"].to_numpy(dtype=bool)
    s_mss = features["bear_mss"].to_numpy(dtype=bool)
    b_fvg = features["bull_fvg"].to_numpy(dtype=bool)
    s_fvg = features["bear_fvg"].to_numpy(dtype=bool)
    b_fvg_low = features["bull_fvg_low"].to_numpy(dtype=np.float64)
    b_fvg_high = features["bull_fvg_high"].to_numpy(dtype=np.float64)
    b_fvg_ce = features["bull_fvg_ce"].to_numpy(dtype=np.float64)
    b_fvg_age = features["bull_fvg_age"].to_numpy(dtype=np.int32)
    s_fvg_low = features["bear_fvg_low"].to_numpy(dtype=np.float64)
    s_fvg_high = features["bear_fvg_high"].to_numpy(dtype=np.float64)
    s_fvg_ce = features["bear_fvg_ce"].to_numpy(dtype=np.float64)
    s_fvg_age = features["bear_fvg_age"].to_numpy(dtype=np.int32)
    b_ob_low = features["bull_ob_low"].to_numpy(dtype=np.float64)
    b_ob_high = features["bull_ob_high"].to_numpy(dtype=np.float64)
    s_ob_low = features["bear_ob_low"].to_numpy(dtype=np.float64)
    s_ob_high = features["bear_ob_high"].to_numpy(dtype=np.float64)
    disp_bull = features["disp_bull"].to_numpy(dtype=bool)
    disp_bear = features["disp_bear"].to_numpy(dtype=bool)

    sig_dir = np.zeros(n, dtype=np.int8)
    sig_entry = np.full(n, np.nan, dtype=np.float64)
    sig_sl = np.full(n, np.nan, dtype=np.float64)
    sig_tp_fib = np.full(n, np.nan, dtype=np.float64)
    sig_trig = np.full(n, "", dtype=object)
    sig_phase = np.full(n, "", dtype=object)

    for t in range(30, n):
        if use_killzones and not in_kz[t]:
            continue

        c = close[t]
        a = max(atr[t], 1e-12)
        wp = htf_wp[t]
        wc = htf_wc[t]

        # HTF macro alignment
        long_htf = False
        short_htf = False
        if htf_mode == "both":
            long_htf = (htf_dow[t] == 1) and (htf_wb[t] == 1) and (wp in allowed_phases) and (wc >= min_wave_conf)
            short_htf = (htf_dow[t] == -1) and (htf_wb[t] == -1) and (wp in allowed_phases) and (wc >= min_wave_conf)
        elif htf_mode == "dow_only":
            long_htf = htf_dow[t] == 1
            short_htf = htf_dow[t] == -1
        elif htf_mode == "wave_only":
            long_htf = (htf_wb[t] == 1) and (wp in allowed_phases) and (wc >= min_wave_conf)
            short_htf = (htf_wb[t] == -1) and (wp in allowed_phases) and (wc >= min_wave_conf)
        elif htf_mode == "either":
            long_htf = (htf_dow[t] == 1 and htf_wb[t] >= 0) or (htf_wb[t] == 1 and wp in allowed_phases and htf_dow[t] >= 0)
            short_htf = (htf_dow[t] == -1 and htf_wb[t] <= 0) or (htf_wb[t] == -1 and wp in allowed_phases and htf_dow[t] <= 0)

        if use_macro:
            if require_macro_agree:
                long_htf = long_htf and (macro_dow[t] == 1)
                short_htf = short_htf and (macro_dow[t] == -1)
            else:
                long_htf = long_htf and (macro_dow[t] >= 0)
                short_htf = short_htf and (macro_dow[t] <= 0)

        if require_discount:
            # For W3 impulse momentum, allow slightly higher entry up to 0.75
            l_max = 0.75 if wp == "W3_IMPULSE" else discount_max
            s_min = 0.25 if wp == "W3_IMPULSE" else premium_min
            long_htf = long_htf and (htf_disc[t] <= l_max)
            short_htf = short_htf and (htf_disc[t] >= s_min)

        # --- LONG ---
        if long_htf and (1 in allowed_dirs) and fund[t] <= max_fund_abs:
            has_fvg = not np.isnan(b_fvg_ce[t]) and (not require_fvg_fresh or b_fvg_age[t] <= 2)
            has_ob = not np.isnan(b_ob_low[t])
            trig = None
            if b_mss[t] and b_sweep[t] and (has_fvg or has_ob):
                trig = "SWEEP+MSS+FVG" if has_fvg else "SWEEP+MSS+OB"
            elif not require_sweep:
                if b_mss[t] and (has_fvg or has_ob):
                    trig = "MSS+FVG" if has_fvg else "MSS+OB"
                elif b_sweep[t] and b_fvg[t] and disp_bull[t]:
                    trig = "SWEEP+DISP+FVG"
                elif b_fvg[t] and disp_bull[t] and b_sweep[t]:
                    trig = "SWEEP+DISP+FVG"

            if trig is not None:
                if order_type == "market":
                    entry_p = c
                elif entry_depth == "fvg_ce" and not np.isnan(b_fvg_ce[t]):
                    entry_p = min(b_fvg_ce[t], c)
                elif entry_depth == "fvg_edge" and not np.isnan(b_fvg_high[t]):
                    entry_p = min(b_fvg_high[t], c)
                elif entry_depth == "ob_edge" and not np.isnan(b_ob_high[t]):
                    entry_p = min(b_ob_high[t], c)
                elif not np.isnan(b_fvg_ce[t]):
                    entry_p = min(b_fvg_ce[t], c)
                else:
                    entry_p = min(b_ob_high[t], c)

                # Structural stop loss
                sl_candidates = [low[t], low[max(t - 1, 0)], low[max(t - 2, 0)]]
                if b_sweep[t] and not np.isnan(b_sweep_low[t]):
                    sl_candidates.append(b_sweep_low[t])
                if not np.isnan(b_ob_low[t]):
                    sl_candidates.append(b_ob_low[t])
                if not np.isnan(b_fvg_low[t]):
                    sl_candidates.append(b_fvg_low[t])
                # Choose tightest valid structural low strictly below entry_p
                below = [x for x in sl_candidates if x < entry_p]
                if below:
                    raw_sl = max(min(below), entry_p * (1.0 - max_sl_pct + 0.0005)) - sl_buffer_atr * a
                    sl_pct = (entry_p - raw_sl) / entry_p
                    if min_sl_pct <= sl_pct <= max_sl_pct:
                        sig_dir[t] = 1
                        sig_entry[t] = entry_p
                        sig_sl[t] = raw_sl
                        sig_tp_fib[t] = htf_tp2[t] if (not np.isnan(htf_tp2[t]) and htf_tp2[t] > entry_p) else np.nan
                        sig_trig[t] = trig
                        sig_phase[t] = wp
                        continue

        # --- SHORT ---
        if short_htf and (-1 in allowed_dirs) and fund[t] >= -max_fund_abs:
            has_fvg = not np.isnan(s_fvg_ce[t]) and (not require_fvg_fresh or s_fvg_age[t] <= 2)
            has_ob = not np.isnan(s_ob_high[t])
            trig = None
            if s_mss[t] and s_sweep[t] and (has_fvg or has_ob):
                trig = "SWEEP+MSS+FVG" if has_fvg else "SWEEP+MSS+OB"
            elif not require_sweep:
                if s_mss[t] and (has_fvg or has_ob):
                    trig = "MSS+FVG" if has_fvg else "MSS+OB"
                elif s_sweep[t] and s_fvg[t] and disp_bear[t]:
                    trig = "SWEEP+DISP+FVG"

            if trig is not None:
                if order_type == "market":
                    entry_p = c
                elif entry_depth == "fvg_ce" and not np.isnan(s_fvg_ce[t]):
                    entry_p = max(s_fvg_ce[t], c)
                elif entry_depth == "fvg_edge" and not np.isnan(s_fvg_low[t]):
                    entry_p = max(s_fvg_low[t], c)
                elif entry_depth == "ob_edge" and not np.isnan(s_ob_low[t]):
                    entry_p = max(s_ob_low[t], c)
                elif not np.isnan(s_fvg_ce[t]):
                    entry_p = max(s_fvg_ce[t], c)
                else:
                    entry_p = max(s_ob_low[t], c)

                sl_candidates = [high[t], high[max(t - 1, 0)], high[max(t - 2, 0)]]
                if s_sweep[t] and not np.isnan(s_sweep_high[t]):
                    sl_candidates.append(s_sweep_high[t])
                if not np.isnan(s_ob_high[t]):
                    sl_candidates.append(s_ob_high[t])
                if not np.isnan(s_fvg_high[t]):
                    sl_candidates.append(s_fvg_high[t])
                above = [x for x in sl_candidates if x > entry_p]
                if above:
                    raw_sl = min(max(above), entry_p * (1.0 + max_sl_pct - 0.0005)) + sl_buffer_atr * a
                    sl_pct = (raw_sl - entry_p) / entry_p
                    if min_sl_pct <= sl_pct <= max_sl_pct:
                        sig_dir[t] = -1
                        sig_entry[t] = entry_p
                        sig_sl[t] = raw_sl
                        sig_tp_fib[t] = htf_tp2[t] if (not np.isnan(htf_tp2[t]) and htf_tp2[t] < entry_p) else np.nan
                        sig_trig[t] = trig
                        sig_phase[t] = wp

    return pd.DataFrame(
        {
            "signal_dir": sig_dir,
            "entry_price": sig_entry,
            "stop_price": sig_sl,
            "tp_fib_price": sig_tp_fib,
            "trigger_type": sig_trig,
            "wave_phase": sig_phase,
        },
        index=features.index,
    )
