"""Strict non-lookahead intraday (1H/15m + 4H) ICT/SMC + Order-Flow + Dynamic Structural SL/TP engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.indicators.dow import compute_dow_structure
from src.indicators.elliott import compute_elliott_waves
from src.indicators.ict_smc import compute_ict_smc
from src.indicators.intraday_smc import compute_htf_regime, compute_intraday_smc


def build_intraday_features(
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    cfg: Dict[str, Any],
    df_funding: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build strictly causal merged feature frame on LTF bars aligned with closed HTF context."""
    dow_cfg = cfg.get("dow", {})
    ew_cfg = cfg.get("elliott", {})
    ict_cfg = cfg.get("ict", {})
    intra_cfg = cfg.get("intraday", {})

    # 1. HTF (4H) Dow + Elliott + Regime (ER + EMA slope)
    h_dow = compute_dow_structure(
        df_htf,
        left_bars=dow_cfg.get("left_bars", 3),
        right_bars=dow_cfg.get("right_bars", 3),
        min_atr_mult=dow_cfg.get("min_atr_mult", 0.5),
    )
    h_ew = compute_elliott_waves(
        df_htf,
        left_bars=ew_cfg.get("left_bars", 3),
        right_bars=ew_cfg.get("right_bars", 3),
        min_wave_atr=ew_cfg.get("min_wave_atr", 1.0),
        w4_overlap_tolerance=ew_cfg.get("w4_overlap_tolerance", 0.05),
    )
    h_reg = compute_htf_regime(
        df_htf,
        er_period=intra_cfg.get("er_period", 18),
        ema_fast=intra_cfg.get("ema_fast", 20),
        ema_slow=intra_cfg.get("ema_slow", 50),
    )
    htf_feat = pd.DataFrame(
        {
            "htf_close_time": df_htf["close_time"].to_numpy(dtype=np.int64),
            "htf_dow_trend": h_dow["dow_trend"].to_numpy(dtype=np.int8),
            "htf_discount_pct": h_dow["discount_pct"].to_numpy(dtype=np.float64),
            "htf_range_high": h_dow["range_high"].to_numpy(dtype=np.float64),
            "htf_range_low": h_dow["range_low"].to_numpy(dtype=np.float64),
            "htf_equilibrium": h_dow["equilibrium"].to_numpy(dtype=np.float64),
            "htf_last_sh": h_dow["last_sh"].to_numpy(dtype=np.float64),
            "htf_last_sl": h_dow["last_sl"].to_numpy(dtype=np.float64),
            "htf_wave_bias": h_ew["wave_bias"].to_numpy(dtype=np.int8),
            "htf_wave_phase": h_ew["wave_phase"].to_numpy(),
            "htf_wave_conf": h_ew["wave_conf"].to_numpy(dtype=np.float64),
            "htf_fib_tp1": h_ew["fib_tp1"].to_numpy(dtype=np.float64),
            "htf_fib_tp2": h_ew["fib_tp2"].to_numpy(dtype=np.float64),
            "htf_er": h_reg["er"].to_numpy(dtype=np.float64),
            "htf_ema_trend": h_reg["ema_trend"].to_numpy(dtype=np.int8),
            "htf_ema_spread_pct": h_reg["ema_spread_pct"].to_numpy(dtype=np.float64),
            "htf_atr_pct": h_reg["atr_pct"].to_numpy(dtype=np.float64),
        }
    ).sort_values("htf_close_time")

    # 2. LTF Intraday SMC + Order Flow + Classic ICT FVG/OB/MSS + LTF Dow Swings (for SL/Trail)
    l_intra = compute_intraday_smc(
        df_ltf,
        roll_short=intra_cfg.get("roll_short", 6),
        roll_long=intra_cfg.get("roll_long", 18),
        min_wick_ratio=intra_cfg.get("min_wick_ratio", 0.28),
        vol_z_window=intra_cfg.get("vol_z_window", 20),
    )
    l_ict = compute_ict_smc(
        df_ltf,
        left_bars=ict_cfg.get("left_bars", 2),
        right_bars=ict_cfg.get("right_bars", 2),
        displacement_atr=ict_cfg.get("displacement_atr", 1.0),
        min_fvg_atr=ict_cfg.get("min_fvg_atr", 0.25),
        sweep_lookback_bars=ict_cfg.get("sweep_lookback_bars", 40),
        sweep_recent_bars=ict_cfg.get("sweep_recent_bars", 8),
        fvg_max_age_bars=ict_cfg.get("fvg_max_age_bars", 16),
    ).drop(columns=["atr"])

    l_dow = compute_dow_structure(df_ltf, left_bars=2, right_bars=2, min_atr_mult=0.3)
    l_sw = pd.DataFrame(
        {
            "ltf_last_sh": l_dow["last_sh"].to_numpy(dtype=np.float64),
            "ltf_last_sl": l_dow["last_sl"].to_numpy(dtype=np.float64),
        }
    )

    base = pd.concat(
        [
            df_ltf.reset_index(drop=True),
            l_intra.reset_index(drop=True),
            l_ict.reset_index(drop=True),
            l_sw.reset_index(drop=True),
        ],
        axis=1,
    )
    # Remove duplicate columns (e.g. delta_ratio) keeping the first occurrence
    base = base.loc[:, ~base.columns.duplicated()].sort_values("open_time")

    merged = pd.merge_asof(
        base,
        htf_feat,
        left_on="open_time",
        right_on="htf_close_time",
        direction="backward",
    ).drop(columns=["htf_close_time"])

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

    merged["htf_dow_trend"] = merged["htf_dow_trend"].fillna(0).astype(np.int8)
    merged["htf_wave_bias"] = merged["htf_wave_bias"].fillna(0).astype(np.int8)
    merged["htf_wave_phase"] = merged["htf_wave_phase"].fillna("NONE")
    merged["htf_wave_conf"] = merged["htf_wave_conf"].fillna(0.0)
    merged["htf_discount_pct"] = merged["htf_discount_pct"].fillna(0.5)
    merged["htf_er"] = merged["htf_er"].fillna(0.0)
    merged["htf_ema_trend"] = merged["htf_ema_trend"].fillna(0).astype(np.int8)
    return merged.reset_index(drop=True)


def _filter_magnets(
    entry_px: float,
    risk_dist: float,
    d: int,
    raw_cands: List[Tuple[str, float]],
    min_rr: float,
    max_rr: float,
) -> List[Tuple[str, float, float]]:
    """Return sorted (name, price, rr) candidates strictly ahead of entry within [min_rr, max_rr]."""
    valid: List[Tuple[str, float, float]] = []
    for name, px in raw_cands:
        if px is None or np.isnan(px):
            continue
        dist = (px - entry_px) * d
        if dist <= 0:
            continue
        rr = dist / max(risk_dist, 1e-12)
        if min_rr <= rr <= max_rr:
            valid.append((name, float(px), float(rr)))
    valid.sort(key=lambda x: x[2])
    return valid


def resolve_dynamic_targets(
    entry_px: float,
    risk_dist: float,
    d: int,
    atr_val: float,
    htf_er: float,
    htf_dow: int,
    htf_wb: int,
    near_mags: List[Tuple[str, float]],
    major_mags: List[Tuple[str, float]],
    target_mode: str,
    min_rr: float,
    max_rr: float,
    min_tp1_rr: float = 1.0,
    max_tp1_rr: float = 1.9,
    fallback_rr: float = 2.0,
    er_split: float = 0.25,
    skip_if_no_magnet: bool = False,
    wave_tp_boost: float = 1.0,
) -> Tuple[float, float, float, str]:
    """Resolve strictly causal per-trade dynamic (tp1_price, tp2_price, planned_rr, target_source).

    When `target_mode == "fixed"`, returns (NaN, entry + d * fallback_rr * risk_dist, fallback_rr, "FIXED_RR").
    """
    if target_mode == "fixed":
        tp2 = entry_px + d * fallback_rr * risk_dist
        return np.nan, float(tp2), float(fallback_rr), "FIXED_RR"

    eff_max_rr = min(max_rr * (wave_tp_boost if (htf_wb == d or htf_dow == d) else 1.0), 8.0)
    all_mags = near_mags + major_mags

    near_valid = _filter_magnets(entry_px, risk_dist, d, near_mags, min_tp1_rr, max_tp1_rr)
    all_tp1_valid = _filter_magnets(entry_px, risk_dist, d, all_mags, min_tp1_rr, max_tp1_rr)
    maj_valid = _filter_magnets(entry_px, risk_dist, d, major_mags, min_rr, eff_max_rr)
    all_valid = _filter_magnets(entry_px, risk_dist, d, all_mags, min_rr, eff_max_rr)

    tp1_px = np.nan
    tp2_px = np.nan
    src = "FALLBACK"

    if target_mode == "pure_pool_nearest":
        if all_valid:
            src, tp2_px, _ = all_valid[0]
        elif skip_if_no_magnet:
            return np.nan, np.nan, 0.0, "NO_MAGNET"
        else:
            tp2_px = entry_px + d * fallback_rr * risk_dist
            src = "ATR_PROJ"

    elif target_mode == "pure_pool_major":
        if maj_valid:
            # Prefer a magnet in the sweet spot (>= 1.8R if available)
            src, tp2_px, _ = maj_valid[0]
        elif all_valid:
            src, tp2_px, _ = all_valid[-1]
        elif skip_if_no_magnet:
            return np.nan, np.nan, 0.0, "NO_MAGNET"
        else:
            tp2_px = entry_px + d * fallback_rr * risk_dist
            src = "ATR_PROJ"

    elif target_mode == "liquidity_pool":
        if maj_valid:
            # Pick nearest qualifying major pool; if very close, step to next if aligned with HTF
            idx = 0
            if len(maj_valid) >= 2 and (htf_wb == d or htf_dow == d):
                idx = 1
            src, tp2_px, _ = maj_valid[idx]
        elif all_valid:
            src, tp2_px, _ = all_valid[0]
        elif skip_if_no_magnet:
            return np.nan, np.nan, 0.0, "NO_MAGNET"
        else:
            # Volatility-scaled structural projection clamped inside [min_rr, eff_max_rr]
            proj_rr = float(np.clip((3.5 * atr_val) / max(risk_dist, 1e-12), min_rr, eff_max_rr))
            tp2_px = entry_px + d * proj_rr * risk_dist
            src = "ATR_PROJ"

    elif target_mode == "fib_liq_partial":
        if near_valid:
            _, tp1_px, _ = near_valid[0]
        elif all_tp1_valid:
            _, tp1_px, _ = all_tp1_valid[0]
        else:
            tp1_px = entry_px + d * max(min_tp1_rr, 1.25) * risk_dist

        if maj_valid:
            # Ensure TP2 is strictly beyond TP1
            beyond = [x for x in maj_valid if (x[1] - tp1_px) * d > 0.2 * risk_dist]
            if beyond:
                src, tp2_px, _ = beyond[0]
            else:
                src, tp2_px, _ = maj_valid[-1]
        elif all_valid:
            beyond = [x for x in all_valid if (x[1] - tp1_px) * d > 0.2 * risk_dist]
            if beyond:
                src, tp2_px, _ = beyond[0]
            else:
                tp2_px = entry_px + d * fallback_rr * risk_dist
                src = "ATR_PROJ"
        elif skip_if_no_magnet:
            return np.nan, np.nan, 0.0, "NO_MAGNET"
        else:
            tp2_px = entry_px + d * fallback_rr * risk_dist
            src = "ATR_PROJ"

    elif target_mode == "regime_adaptive":
        is_trend = (htf_er >= er_split) and (htf_dow == d or htf_wb == d)
        if is_trend:
            # Trend regime: aim for major opposing pool or 4H Fib extension
            if maj_valid:
                src, tp2_px, _ = maj_valid[-1] if len(maj_valid) >= 2 else maj_valid[0]
                src = f"TREND:{src}"
            else:
                proj_rr = float(np.clip(fallback_rr * 1.3, min_rr, eff_max_rr))
                tp2_px = entry_px + d * proj_rr * risk_dist
                src = "TREND:ATR_PROJ"
            if near_valid:
                _, tp1_px, _ = near_valid[0]
            else:
                tp1_px = entry_px + d * 1.4 * risk_dist
        else:
            # Range/Mean-Reversion regime: take nearer opposing liquidity / equilibrium for higher WR
            if all_valid:
                src, tp2_px, _ = all_valid[0]
                src = f"RNG:{src}"
            elif skip_if_no_magnet:
                return np.nan, np.nan, 0.0, "NO_MAGNET"
            else:
                tp2_px = entry_px + d * fallback_rr * risk_dist
                src = "RNG:ATR_PROJ"
            if near_valid:
                _, tp1_px, _ = near_valid[0]
            else:
                tp1_px = entry_px + d * min_tp1_rr * risk_dist
    else:
        tp2_px = entry_px + d * fallback_rr * risk_dist
        src = "FIXED_RR"

    planned_rr = abs(tp2_px - entry_px) / max(risk_dist, 1e-12)
    return float(tp1_px) if not np.isnan(tp1_px) else np.nan, float(tp2_px), float(planned_rr), src


def generate_intraday_signals(
    features: pd.DataFrame,
    cfg: Dict[str, Any],
    risk_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Generate causal intraday entry signals with per-trade dynamic SL/TP on closed LTF bars."""
    n = len(features)
    arch = cfg.get("archetype", "SWEEP_REV")
    htf_filter = cfg.get("htf_filter", "none")
    pool_mode = cfg.get("pool_mode", "any")
    require_absorb = bool(cfg.get("require_absorb", True))
    vol_z_min = float(cfg.get("vol_z_min", 0.8))
    require_wick = bool(cfg.get("require_wick", True))
    use_delta_align = bool(cfg.get("use_delta_align", False))
    min_er = float(cfg.get("min_er", 0.0))
    max_er = float(cfg.get("max_er", 1.0))
    er_trend_split = float(cfg.get("er_trend_split", 0.30))
    use_session = bool(cfg.get("use_session", False))
    retest_frac = float(cfg.get("retest_frac", 0.25))
    sl_mode = cfg.get("sl_mode", "wick_atr")  # "wick_atr", "struct_swing"
    sl_atr_mult = float(cfg.get("sl_atr_mult", 1.5))
    sl_buffer_atr = float(cfg.get("sl_buffer_atr", 0.15))
    min_sl_pct = float(risk_cfg.get("min_sl_pct", 0.0065))
    max_sl_pct = float(risk_cfg.get("max_sl_pct", 0.0130))
    max_fund_abs = float(risk_cfg.get("max_funding_rate_abs", 0.0008))
    min_gap_bars = int(cfg.get("min_gap_bars", 2))
    allowed_dirs = set(cfg.get("allowed_dirs", [1, -1]))

    # Dynamic TP parameters
    dyn = cfg.get("dynamic_tp", {})
    target_mode = dyn.get("target_mode", "fixed")
    min_dyn_rr = float(dyn.get("min_dynamic_rr", 1.3))
    max_dyn_rr = float(dyn.get("max_dynamic_rr", 4.5))
    min_tp1_rr = float(dyn.get("min_tp1_rr", 1.0))
    max_tp1_rr = float(dyn.get("max_tp1_rr", 1.9))
    fallback_rr = float(cfg.get("exit", {}).get("tp2_rr", 2.0))
    dyn_er_split = float(dyn.get("er_split", 0.25))
    skip_no_mag = bool(dyn.get("skip_if_no_magnet", False))
    wave_tp_boost = float(dyn.get("wave_tp_boost", 1.0))

    hi = features["high"].to_numpy(dtype=np.float64)
    lo = features["low"].to_numpy(dtype=np.float64)
    cl = features["close"].to_numpy(dtype=np.float64)
    atr = features["atr"].to_numpy(dtype=np.float64)
    vol_z = features["vol_z"].to_numpy(dtype=np.float64)
    close_pos = features["close_pos"].to_numpy(dtype=np.float64)
    fund = features["funding_rate"].to_numpy(dtype=np.float64)
    delta_r = features["delta_ratio"].to_numpy(dtype=np.float64)

    htf_dow = features["htf_dow_trend"].to_numpy(dtype=np.int8)
    htf_wb = features["htf_wave_bias"].to_numpy(dtype=np.int8)
    htf_wp = features["htf_wave_phase"].to_numpy()
    htf_ema = features["htf_ema_trend"].to_numpy(dtype=np.int8)
    htf_disc = features["htf_discount_pct"].to_numpy(dtype=np.float64)
    htf_er = features["htf_er"].to_numpy(dtype=np.float64)
    htf_eq = features["htf_equilibrium"].to_numpy(dtype=np.float64) if "htf_equilibrium" in features.columns else np.full(n, np.nan)
    htf_lsh = features["htf_last_sh"].to_numpy(dtype=np.float64) if "htf_last_sh" in features.columns else np.full(n, np.nan)
    htf_lsl = features["htf_last_sl"].to_numpy(dtype=np.float64) if "htf_last_sl" in features.columns else np.full(n, np.nan)
    htf_tp1 = features["htf_fib_tp1"].to_numpy(dtype=np.float64) if "htf_fib_tp1" in features.columns else np.full(n, np.nan)
    htf_tp2 = features["htf_fib_tp2"].to_numpy(dtype=np.float64) if "htf_fib_tp2" in features.columns else np.full(n, np.nan)

    ltf_lsh = features["ltf_last_sh"].to_numpy(dtype=np.float64) if "ltf_last_sh" in features.columns else np.full(n, np.nan)
    ltf_lsl = features["ltf_last_sl"].to_numpy(dtype=np.float64) if "ltf_last_sl" in features.columns else np.full(n, np.nan)

    pdh = features["pdh"].to_numpy(dtype=np.float64)
    pdl = features["pdl"].to_numpy(dtype=np.float64)
    p4h_hi = features["p4h_hi"].to_numpy(dtype=np.float64)
    p4h_lo = features["p4h_lo"].to_numpy(dtype=np.float64)
    asia_hi = features["asia_hi"].to_numpy(dtype=np.float64)
    asia_lo = features["asia_lo"].to_numpy(dtype=np.float64)
    r_hi_s = features["r_hi_s"].to_numpy(dtype=np.float64)
    r_lo_s = features["r_lo_s"].to_numpy(dtype=np.float64)
    r_hi_l = features["r_hi_l"].to_numpy(dtype=np.float64)
    r_lo_l = features["r_lo_l"].to_numpy(dtype=np.float64)
    r_hi_48 = features["r_hi_48"].to_numpy(dtype=np.float64) if "r_hi_48" in features.columns else np.full(n, np.nan)
    r_lo_48 = features["r_lo_48"].to_numpy(dtype=np.float64) if "r_lo_48" in features.columns else np.full(n, np.nan)
    r_hi_96 = features["r_hi_96"].to_numpy(dtype=np.float64) if "r_hi_96" in features.columns else np.full(n, np.nan)
    r_lo_96 = features["r_lo_96"].to_numpy(dtype=np.float64) if "r_lo_96" in features.columns else np.full(n, np.nan)

    if pool_mode == "any":
        b_sw = features["bull_any_sweep"].to_numpy(dtype=bool)
        s_sw = features["bear_any_sweep"].to_numpy(dtype=bool)
    elif pool_mode == "session":
        b_sw = features["bull_session_sweep"].to_numpy(dtype=bool)
        s_sw = features["bear_session_sweep"].to_numpy(dtype=bool)
    else:
        b_sw = features["bull_inst_sweep"].to_numpy(dtype=bool)
        s_sw = features["bear_inst_sweep"].to_numpy(dtype=bool)

    b_sess_sw = features["bull_session_sweep"].to_numpy(dtype=bool)
    s_sess_sw = features["bear_session_sweep"].to_numpy(dtype=bool)
    b_wick = features["bull_wick"].to_numpy(dtype=bool)
    s_wick = features["bear_wick"].to_numpy(dtype=bool)
    in_ses = features["in_london_ny"].to_numpy(dtype=bool)

    # Parameterized absorption (defaults to exact vol_z >= 0.8 match)
    b_abs = (vol_z >= vol_z_min) & (close_pos >= 0.50) & (delta_r >= -0.25)
    s_abs = (vol_z >= vol_z_min) & (close_pos <= 0.50) & (delta_r <= 0.25)

    b_mss = features["bull_mss"].to_numpy(dtype=bool)
    s_mss = features["bear_mss"].to_numpy(dtype=bool)
    b_fvg = features["bull_fvg"].to_numpy(dtype=bool)
    s_fvg = features["bear_fvg"].to_numpy(dtype=bool)
    b_fvg_ce = features["bull_fvg_ce"].to_numpy(dtype=np.float64)
    s_fvg_ce = features["bear_fvg_ce"].to_numpy(dtype=np.float64)
    b_fvg_hi = features["bull_fvg_high"].to_numpy(dtype=np.float64) if "bull_fvg_high" in features.columns else np.full(n, np.nan)
    s_fvg_lo = features["bear_fvg_low"].to_numpy(dtype=np.float64) if "bear_fvg_low" in features.columns else np.full(n, np.nan)
    b_ob_lo = features["bull_ob_low"].to_numpy(dtype=np.float64)
    b_ob_hi = features["bull_ob_high"].to_numpy(dtype=np.float64) if "bull_ob_high" in features.columns else np.full(n, np.nan)
    s_ob_lo = features["bear_ob_low"].to_numpy(dtype=np.float64) if "bear_ob_low" in features.columns else np.full(n, np.nan)
    s_ob_hi = features["bear_ob_high"].to_numpy(dtype=np.float64)
    disp_b = features["disp_bull"].to_numpy(dtype=bool)
    disp_s = features["disp_bear"].to_numpy(dtype=bool)

    sig_dir = np.zeros(n, dtype=np.int8)
    sig_ent = np.full(n, np.nan, dtype=np.float64)
    sig_sl = np.full(n, np.nan, dtype=np.float64)
    sig_tp_fib = np.full(n, np.nan, dtype=np.float64)
    sig_tp1 = np.full(n, np.nan, dtype=np.float64)
    sig_tp2 = np.full(n, np.nan, dtype=np.float64)
    sig_rr = np.full(n, np.nan, dtype=np.float64)
    sig_tsrc = np.full(n, "", dtype=object)
    sig_trig = np.full(n, "", dtype=object)
    sig_phase = np.full(n, "", dtype=object)

    last_sig_t = -min_gap_bars - 1

    def _htf_ok(t_i: int, d: int, mode: str) -> bool:
        if mode == "none":
            return True
        if mode == "dow":
            return int(htf_dow[t_i]) == d
        if mode == "wave":
            return int(htf_wb[t_i]) == d and str(htf_wp[t_i]) in ("W2_RETRACE", "W3_IMPULSE", "W4_RETRACE")
        if mode == "ema":
            return int(htf_ema[t_i]) == d
        if mode == "disc":
            return (htf_disc[t_i] <= 0.55) if d > 0 else (htf_disc[t_i] >= 0.45)
        if mode == "dow_or_wave":
            return (int(htf_dow[t_i]) == d) or (int(htf_wb[t_i]) == d)
        return True

    def _compute_sl(t_i: int, d: int, ent_px: float, a_val: float, base_wick: float) -> float:
        if sl_mode == "struct_swing":
            if d > 0:
                cands = [base_wick]
                if not np.isnan(ltf_lsl[t_i]) and ltf_lsl[t_i] < ent_px:
                    cands.append(ltf_lsl[t_i])
                if not np.isnan(b_ob_lo[t_i]) and b_ob_lo[t_i] < ent_px:
                    cands.append(b_ob_lo[t_i])
                # Pick deepest valid structural anchor that still fits inside max_sl_pct
                min_allowed = ent_px * (1.0 - max_sl_pct) + sl_buffer_atr * a_val
                valid = [x for x in cands if x >= min_allowed]
                anchor = min(valid) if valid else base_wick
                struct_sl = anchor - sl_buffer_atr * a_val
                sl_dist = min(max(ent_px - struct_sl, sl_atr_mult * a_val, ent_px * min_sl_pct), ent_px * max_sl_pct)
                return ent_px - sl_dist
            else:
                cands = [base_wick]
                if not np.isnan(ltf_lsh[t_i]) and ltf_lsh[t_i] > ent_px:
                    cands.append(ltf_lsh[t_i])
                if not np.isnan(s_ob_hi[t_i]) and s_ob_hi[t_i] > ent_px:
                    cands.append(s_ob_hi[t_i])
                max_allowed = ent_px * (1.0 + max_sl_pct) - sl_buffer_atr * a_val
                valid = [x for x in cands if x <= max_allowed]
                anchor = max(valid) if valid else base_wick
                struct_sl = anchor + sl_buffer_atr * a_val
                sl_dist = min(max(struct_sl - ent_px, sl_atr_mult * a_val, ent_px * min_sl_pct), ent_px * max_sl_pct)
                return ent_px + sl_dist
        else:
            if d > 0:
                struct_sl = base_wick - sl_buffer_atr * a_val
                sl_dist = min(max(ent_px - struct_sl, sl_atr_mult * a_val, ent_px * min_sl_pct), ent_px * max_sl_pct)
                return ent_px - sl_dist
            else:
                struct_sl = base_wick + sl_buffer_atr * a_val
                sl_dist = min(max(struct_sl - ent_px, sl_atr_mult * a_val, ent_px * min_sl_pct), ent_px * max_sl_pct)
                return ent_px + sl_dist

    for t in range(60, n):
        if (t - last_sig_t) < min_gap_bars:
            continue
        if use_session and not in_ses[t]:
            continue
        er = htf_er[t]
        if er < min_er or er > max_er:
            continue

        c = cl[t]
        a = max(atr[t], 1e-12)
        d_fire = 0
        trig = ""
        ent_px = c
        raw_sl = np.nan

        use_sweep = arch in ("SWEEP_REV", "SESSION_SWEEP") or (arch == "COMBINED" and er < er_trend_split)
        use_imp = arch == "IMPULSE_PB" or (arch == "COMBINED" and er >= er_trend_split)

        if use_sweep:
            l_sw = b_sess_sw[t] if arch == "SESSION_SWEEP" else b_sw[t]
            s_sw_f = s_sess_sw[t] if arch == "SESSION_SWEEP" else s_sw[t]

            l_ok = l_sw and (not require_wick or b_wick[t]) and (not require_absorb or b_abs[t]) and (not use_delta_align or delta_r[t] >= -0.10)
            s_ok = s_sw_f and (not require_wick or s_wick[t]) and (not require_absorb or s_abs[t]) and (not use_delta_align or delta_r[t] <= 0.10)

            if l_ok and (1 in allowed_dirs) and fund[t] <= max_fund_abs and _htf_ok(t, 1, htf_filter):
                d_fire = 1
                trig = "SESS_SWEEP" if arch == "SESSION_SWEEP" else ("SWEEP+ABSORB" if b_abs[t] else "SWEEP_REV")
                ent_px = c - retest_frac * max(c - lo[t], 0.0)
                raw_sl = _compute_sl(t, 1, ent_px, a, lo[t])
            elif s_ok and (-1 in allowed_dirs) and fund[t] >= -max_fund_abs and _htf_ok(t, -1, htf_filter):
                d_fire = -1
                trig = "SESS_SWEEP" if arch == "SESSION_SWEEP" else ("SWEEP+ABSORB" if s_abs[t] else "SWEEP_REV")
                ent_px = c + retest_frac * max(hi[t] - c, 0.0)
                raw_sl = _compute_sl(t, -1, ent_px, a, hi[t])

        if d_fire == 0 and use_imp:
            l_htf = _htf_ok(t, 1, "ema" if htf_filter == "none" else htf_filter)
            s_htf = _htf_ok(t, -1, "ema" if htf_filter == "none" else htf_filter)

            if l_htf and (1 in allowed_dirs) and fund[t] <= max_fund_abs and ((b_mss[t] and (not np.isnan(b_fvg_ce[t]) or not np.isnan(b_ob_lo[t]))) or (b_fvg[t] and disp_b[t])):
                d_fire = 1
                trig = "IMP_MSS+FVG" if b_mss[t] else "IMP_DISP+FVG"
                if not np.isnan(b_fvg_ce[t]) and b_fvg_ce[t] < c:
                    ent_px = b_fvg_ce[t]
                else:
                    ent_px = c - retest_frac * max(c - lo[t], 0.0)
                raw_sl = _compute_sl(t, 1, ent_px, a, min(lo[t], lo[t - 1]))
            elif s_htf and (-1 in allowed_dirs) and fund[t] >= -max_fund_abs and ((s_mss[t] and (not np.isnan(s_fvg_ce[t]) or not np.isnan(s_ob_hi[t]))) or (s_fvg[t] and disp_s[t])):
                d_fire = -1
                trig = "IMP_MSS+FVG" if s_mss[t] else "IMP_DISP+FVG"
                if not np.isnan(s_fvg_ce[t]) and s_fvg_ce[t] > c:
                    ent_px = s_fvg_ce[t]
                else:
                    ent_px = c + retest_frac * max(hi[t] - c, 0.0)
                raw_sl = _compute_sl(t, -1, ent_px, a, max(hi[t], hi[t - 1]))

        if d_fire != 0 and not np.isnan(raw_sl):
            risk_dist = abs(ent_px - raw_sl)
            sl_pct = risk_dist / max(ent_px, 1e-12)
            if min_sl_pct <= sl_pct <= max_sl_pct:
                if d_fire > 0:
                    near_mags = [
                        ("HTF_EQ", htf_eq[t]),
                        ("P4H_HI", p4h_hi[t]),
                        ("ASIA_HI", asia_hi[t]),
                        ("SWING_6H", r_hi_s[t]),
                        ("OPP_OB", s_ob_lo[t]),
                        ("OPP_FVG", s_fvg_lo[t]),
                    ]
                    major_mags = [
                        ("PDH", pdh[t]),
                        ("SWING_18H", r_hi_l[t]),
                        ("SWING_48H", r_hi_48[t]),
                        ("SWING_96H", r_hi_96[t]),
                        ("HTF_SH", htf_lsh[t]),
                        ("FIB_1.272", htf_tp1[t]),
                        ("FIB_1.618", htf_tp2[t]),
                    ]
                else:
                    near_mags = [
                        ("HTF_EQ", htf_eq[t]),
                        ("P4H_LO", p4h_lo[t]),
                        ("ASIA_LO", asia_lo[t]),
                        ("SWING_6H", r_lo_s[t]),
                        ("OPP_OB", b_ob_hi[t]),
                        ("OPP_FVG", b_fvg_hi[t]),
                    ]
                    major_mags = [
                        ("PDL", pdl[t]),
                        ("SWING_18H", r_lo_l[t]),
                        ("SWING_48H", r_lo_48[t]),
                        ("SWING_96H", r_lo_96[t]),
                        ("HTF_SL", htf_lsl[t]),
                        ("FIB_1.272", htf_tp1[t]),
                        ("FIB_1.618", htf_tp2[t]),
                    ]

                tp1_px, tp2_px, planned_rr, tsrc = resolve_dynamic_targets(
                    entry_px=ent_px,
                    risk_dist=risk_dist,
                    d=d_fire,
                    atr_val=a,
                    htf_er=er,
                    htf_dow=int(htf_dow[t]),
                    htf_wb=int(htf_wb[t]),
                    near_mags=near_mags,
                    major_mags=major_mags,
                    target_mode=target_mode,
                    min_rr=min_dyn_rr,
                    max_rr=max_dyn_rr,
                    min_tp1_rr=min_tp1_rr,
                    max_tp1_rr=max_tp1_rr,
                    fallback_rr=fallback_rr,
                    er_split=dyn_er_split,
                    skip_if_no_magnet=skip_no_mag,
                    wave_tp_boost=wave_tp_boost,
                )
                if np.isnan(tp2_px) or planned_rr < min_dyn_rr * (0.999 if target_mode != "fixed" else 0.0):
                    continue

                sig_dir[t] = d_fire
                sig_ent[t] = ent_px
                sig_sl[t] = raw_sl
                sig_tp_fib[t] = htf_tp2[t] if (not np.isnan(htf_tp2[t]) and ((d_fire > 0 and htf_tp2[t] > ent_px) or (d_fire < 0 and htf_tp2[t] < ent_px))) else np.nan
                sig_tp1[t] = tp1_px
                sig_tp2[t] = tp2_px
                sig_rr[t] = planned_rr
                sig_tsrc[t] = tsrc
                sig_trig[t] = trig
                sig_phase[t] = str(htf_wp[t])
                last_sig_t = t

    return pd.DataFrame(
        {
            "signal_dir": sig_dir,
            "entry_price": sig_ent,
            "stop_price": sig_sl,
            "tp_fib_price": sig_tp_fib,
            "tp1_price": sig_tp1,
            "tp2_price": sig_tp2,
            "planned_rr": sig_rr,
            "target_source": sig_tsrc,
            "trigger_type": sig_trig,
            "wave_phase": sig_phase,
        },
        index=features.index,
    )
