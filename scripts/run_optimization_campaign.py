"""Disciplined 8-round optimization campaign for Dynamic Technical-Structure SL/TP.

Strictly evaluates on:
  - IS   : 2021-01-01 -> 2024-07-01 (3.5Y)
  - OOS1 : 2024-07-01 -> 2025-10-01 (1.25Y)
Blind Holdout (2025-10-01 -> 2027-01-01) is NEVER touched in this script!

Automatically logs EVERY experiment to:
  - reports/experiment_log.csv
  - reports/experiment_log.md
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_metrics
from src.data.downloader import load_symbol_data
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

IS_S, IS_E = "2021-01-01", "2024-07-01"
O1_S, O1_E = "2024-07-01", "2025-10-01"
DAYS_IS = (pd.Timestamp(IS_E) - pd.Timestamp(IS_S)).days
DAYS_O1 = (pd.Timestamp(O1_E) - pd.Timestamp(O1_S)).days

BASE_CFG: Dict[str, Any] = {
    "exchange": {
        "maker_fee": 0.0002,
        "taker_fee": 0.0005,
        "slippage_map": {"BTCUSDT": 0.0002, "ETHUSDT": 0.0002, "SOLUSDT": 0.0003, "BNBUSDT": 0.0003},
        "mmr_map": {"BTCUSDT": 0.004, "ETHUSDT": 0.004, "SOLUSDT": 0.005, "BNBUSDT": 0.005},
        "clearance_fee": 0.0005,
    },
    "risk": {
        "leverage": 50,
        "risk_per_trade_pct": 0.01,
        "max_account_leverage": 12.5,
        "min_sl_pct": 0.0065,
        "max_sl_pct": 0.0130,
        "max_funding_rate_abs": 0.0008,
    },
    "strategy": {
        "engine": "intraday",
        "htf": "4h",
        "ltf": "1h",
        "archetype": "SWEEP_REV",
        "pool_mode": "any",
        "htf_filter": "none",
        "require_absorb": True,
        "vol_z_min": 0.8,
        "require_wick": True,
        "use_delta_align": False,
        "min_er": 0.0,
        "max_er": 1.0,
        "er_trend_split": 0.30,
        "use_session": False,
        "retest_frac": 0.25,
        "sl_mode": "wick_atr",
        "sl_atr_mult": 1.5,
        "sl_buffer_atr": 0.15,
        "min_gap_bars": 2,
        "dow": {"left_bars": 3, "right_bars": 3, "min_atr_mult": 0.5},
        "elliott": {"left_bars": 3, "right_bars": 3, "min_wave_atr": 1.0, "w4_overlap_tolerance": 0.05},
        "ict": {"left_bars": 2, "right_bars": 2, "displacement_atr": 1.0, "min_fvg_atr": 0.25, "sweep_lookback_bars": 40, "sweep_recent_bars": 8, "fvg_max_age_bars": 16},
        "intraday": {"roll_short": 6, "roll_long": 18, "min_wick_ratio": 0.28, "vol_z_window": 20, "er_period": 18, "ema_fast": 20, "ema_slow": 50},
        "dynamic_tp": {
            "target_mode": "fixed",
            "min_dynamic_rr": 1.5,
            "max_dynamic_rr": 4.5,
            "min_tp1_rr": 1.0,
            "max_tp1_rr": 1.8,
            "er_split": 0.25,
            "skip_if_no_magnet": False,
            "wave_tp_boost": 1.0,
        },
        "entry": {"order_type": "limit", "limit_expiry_bars": 4},
        "exit": {
            "mode": "single_rr",
            "tp1_rr": 1.5,
            "tp1_close_pct": 0.5,
            "tp2_rr": 2.0,
            "be_trigger_rr": 0.0,
            "be_offset_pct": 0.0008,
            "cooldown_bars": 2,
            "max_hold_bars": 48,
            "trail_mode": "chandelier",
            "trail_atr_mult": 2.0,
            "trail_activate_r": 0.0,
        },
    },
}


def set_nested(d: Dict[str, Any], path: str, val: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur[k]
    cur[keys[-1]] = val


def apply_overrides(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    c = copy.deepcopy(base)
    for k, v in overrides.items():
        set_nested(c, k, v)
    return c


def evaluate(
    cfg: Dict[str, Any],
    feat_map: Dict[str, pd.DataFrame],
    fund_map: Dict[str, pd.DataFrame],
    cost_mult: float = 1.0,
) -> Dict[str, Any]:
    prim = ["BTCUSDT", "ETHUSDT"]
    all_s = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

    sigs_map = {s: generate_intraday_signals(feat_map[s], cfg["strategy"], cfg["risk"]) for s in all_s}

    def _run_win(syms: List[str], s_t: str, e_t: str, n_days: int) -> Dict[str, float]:
        rets, pfs, exps, dds, wrs, trs, shs, liqs, payoffs, rrs = [], [], [], [], [], [], [], [], [], []
        for s in syms:
            r = run_backtest(s, feat_map[s], sigs_map[s], fund_map[s], cfg, initial_equity=10_000.0, cost_multiplier=cost_mult, start_time=s_t, end_time=e_t)
            m = compute_metrics(r)
            rets.append(m["net_return_pct"])
            pfs.append(m["profit_factor"])
            exps.append(m["expectancy_r"])
            dds.append(m["max_dd_pct"])
            wrs.append(m["win_rate_pct"])
            trs.append(m["trades"])
            shs.append(m["sharpe"])
            liqs.append(m["liquidations"])
            payoffs.append(m["payoff_ratio"])
            if r.trades:
                rrs.extend([t.planned_rr for t in r.trades if t.planned_rr > 0])
        tot_tr = int(sum(trs))
        return {
            "tr": tot_tr,
            "tr_d": tot_tr / max(n_days, 1),
            "ret": float(np.mean(rets)),
            "pf": float(np.mean(pfs)),
            "exp_r": float(np.mean(exps)),
            "dd": float(np.max(dds)),
            "wr": float(np.mean(wrs)),
            "payoff": float(np.mean(payoffs)),
            "sh": float(np.mean(shs)),
            "liqs": int(sum(liqs)),
            "rr_med": float(np.median(rrs)) if rrs else 0.0,
            "rr_std": float(np.std(rrs)) if rrs else 0.0,
        }

    p_is = _run_win(prim, IS_S, IS_E, DAYS_IS)
    p_o1 = _run_win(prim, O1_S, O1_E, DAYS_O1)
    a_is = _run_win(all_s, IS_S, IS_E, DAYS_IS)
    a_o1 = _run_win(all_s, O1_S, O1_E, DAYS_O1)

    avg_sh_p = 0.5 * (p_is["sh"] + p_o1["sh"])
    avg_sh_a = 0.5 * (a_is["sh"] + a_o1["sh"])
    avg_pf_p = 0.5 * (p_is["pf"] + p_o1["pf"])
    score = 0.45 * avg_sh_p + 0.35 * avg_sh_a + 0.20 * (avg_pf_p - 1.0) * 10.0

    # Penalty if too few trades or liquidations on BTC/ETH
    if (p_is["tr_d"] + p_o1["tr_d"]) * 0.5 < 0.5:
        score -= 0.5
    if p_is["liqs"] + p_o1["liqs"] > 0:
        score -= 0.5

    return {
        "score": round(score, 3),
        "p_is_tr": p_is["tr"],
        "p_is_ret": round(p_is["ret"], 1),
        "p_is_pf": round(p_is["pf"], 2),
        "p_is_expR": round(p_is["exp_r"], 3),
        "p_is_wr": round(p_is["wr"], 1),
        "p_is_pay": round(p_is["payoff"], 2),
        "p_is_dd": round(p_is["dd"], 1),
        "p_is_sh": round(p_is["sh"], 2),
        "p_o1_tr": p_o1["tr"],
        "p_o1_ret": round(p_o1["ret"], 1),
        "p_o1_pf": round(p_o1["pf"], 2),
        "p_o1_expR": round(p_o1["exp_r"], 3),
        "p_o1_wr": round(p_o1["wr"], 1),
        "p_o1_pay": round(p_o1["payoff"], 2),
        "p_o1_dd": round(p_o1["dd"], 1),
        "p_o1_sh": round(p_o1["sh"], 2),
        "a_is_ret": round(a_is["ret"], 1),
        "a_is_sh": round(a_is["sh"], 2),
        "a_o1_ret": round(a_o1["ret"], 1),
        "a_o1_sh": round(a_o1["sh"], 2),
        "tr_day_4s": round(0.5 * (a_is["tr_d"] + a_o1["tr_d"]), 2),
        "rr_med": round(p_is["rr_med"], 2),
        "rr_std": round(p_is["rr_std"], 2),
        "liqs_p": p_is["liqs"] + p_o1["liqs"],
        "liqs_a": a_is["liqs"] + a_o1["liqs"],
    }


def main() -> None:
    all_s = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    feat_map, fund_map = {}, {}
    print("Building 6-year 1H+4H causal features with multi-horizon liquidity magnets...")
    for s in all_s:
        kmap, fund = load_symbol_data(DATA_DIR, s, ["1h", "4h"])
        feat_map[s] = build_intraday_features(kmap["1h"], kmap["4h"], BASE_CFG["strategy"], df_funding=fund)
        fund_map[s] = fund

    log_rows: List[Dict[str, Any]] = []
    round_summaries: List[str] = []

    def run_round(round_name: str, base: Dict[str, Any], candidates: List[Tuple[str, Dict[str, Any], str]]) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        print(f"\n{'='*118}\n{round_name}\n{'='*118}")
        r_rows = []
        best_cfg = base
        best_name = ""
        best_score = -999.0
        for name, ov, note in candidates:
            c = apply_overrides(base, ov)
            m = evaluate(c, feat_map, fund_map)
            row = {"round": round_name.split(":")[0], "name": name, "note": note, **m}
            log_rows.append(row)
            r_rows.append(row)
            if m["score"] > best_score:
                best_score = m["score"]
                best_name = name
                best_cfg = c
        df_r = pd.DataFrame(r_rows).sort_values("score", ascending=False)
        cols = ["name", "score", "tr_day_4s", "rr_med", "rr_std", "p_is_ret", "p_is_pf", "p_is_wr", "p_is_pay", "p_is_sh", "p_o1_ret", "p_o1_pf", "p_o1_wr", "p_o1_sh", "a_is_ret", "a_o1_ret", "liqs_p"]
        print(df_r[cols].to_string(index=False))
        print(f"--> WINNER {round_name.split(':')[0]}: {best_name} (score={best_score:.3f})")
        round_summaries.append(f"### {round_name}\n**Winner**: `{best_name}` (`score = {best_score:.3f}`)\n\n" + df_r[cols].to_markdown(index=False) + "\n")
        return best_name, best_cfg, df_r.iloc[0].to_dict()

    # Round 0: Baseline Fixed 2:1
    _, r0_cfg, r0_m = run_round(
        "R0: Baseline (Fixed 2:1)",
        BASE_CFG,
        [("R0_FIXED_2R", {}, "Previous champion: fixed 2:1 Maker TP")],
    )

    # Round 1: Dynamic Target Magnet Architecture (replace fixed 2:1!)
    r1_name, r1_cfg, _ = run_round(
        "R1: Dynamic Target Architecture",
        BASE_CFG,
        [
            ("R1_liq_pool",      {"strategy.dynamic_tp.target_mode": "liquidity_pool", "strategy.exit.mode": "dynamic_single"}, "Nearest major opposing liquidity pool (HTF step-up)"),
            ("R1_pure_nearest",  {"strategy.dynamic_tp.target_mode": "pure_pool_nearest", "strategy.exit.mode": "dynamic_single"}, "Nearest opposing pool/magnet"),
            ("R1_pure_major",    {"strategy.dynamic_tp.target_mode": "pure_pool_major", "strategy.exit.mode": "dynamic_single"}, "Nearest major pool (PDH/18h/48h/96h/Fib)"),
            ("R1_fib_liq_pbe",   {"strategy.dynamic_tp.target_mode": "fib_liq_partial", "strategy.exit.mode": "dynamic_partial_be"}, "TP1 mid-magnet partial + BE, TP2 major pool/Fib"),
            ("R1_regime_adapt",  {"strategy.dynamic_tp.target_mode": "regime_adaptive", "strategy.exit.mode": "dynamic_single"}, "Range->nearest magnet, Trend->extended pool/Fib"),
            ("R1_regime_pbe",    {"strategy.dynamic_tp.target_mode": "regime_adaptive", "strategy.exit.mode": "dynamic_partial_be"}, "Regime-adaptive TP1 partial+BE + TP2"),
        ],
    )

    # Round 2: Dynamic Structural SL Geometry (keep best R1 target mode)
    r2_name, r2_cfg, _ = run_round(
        "R2: Dynamic Structural SL Geometry",
        r1_cfg,
        [
            ("R2_base_wick_15",  {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 1.5, "risk.min_sl_pct": 0.0065}, "Baseline wick + 1.5 ATR floor"),
            ("R2_wick_10",       {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 1.0, "risk.min_sl_pct": 0.0060}, "Tighter structural wick + 1.0 ATR"),
            ("R2_wick_05",       {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 0.5, "risk.min_sl_pct": 0.0055}, "Pure structural wick + 0.5 ATR"),
            ("R2_wick_00",       {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 0.0, "risk.min_sl_pct": 0.0050}, "Pure swept wick (no ATR floor)"),
            ("R2_wick_buf25",    {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 1.2, "strategy.sl_buffer_atr": 0.25, "risk.min_sl_pct": 0.0065}, "Wider ATR buffer 0.25"),
            ("R2_wick_min75",    {"strategy.sl_mode": "wick_atr", "strategy.sl_atr_mult": 1.5, "risk.min_sl_pct": 0.0075}, "Lower cost drag minSL 0.75%"),
            ("R2_struct_swing",  {"strategy.sl_mode": "struct_swing", "strategy.sl_atr_mult": 1.0, "risk.min_sl_pct": 0.0060}, "Anchor behind LTF swing/OB inside maxSL"),
            ("R2_struct_buf20",  {"strategy.sl_mode": "struct_swing", "strategy.sl_atr_mult": 1.2, "strategy.sl_buffer_atr": 0.20, "risk.min_sl_pct": 0.0065}, "Swing/OB anchor + 0.20 ATR buffer"),
        ],
    )

    # Round 3: Dynamic R:R Gate & Ceiling
    r3_name, r3_cfg, _ = run_round(
        "R3: Dynamic R:R Quality Gate & Ceiling",
        r2_cfg,
        [
            ("R3_min12_max35", {"strategy.dynamic_tp.min_dynamic_rr": 1.2, "strategy.dynamic_tp.max_dynamic_rr": 3.5}, "Wide acceptance, modest cap"),
            ("R3_min13_max40", {"strategy.dynamic_tp.min_dynamic_rr": 1.3, "strategy.dynamic_tp.max_dynamic_rr": 4.0}, "Balanced 1.3R-4.0R"),
            ("R3_min15_max40", {"strategy.dynamic_tp.min_dynamic_rr": 1.5, "strategy.dynamic_tp.max_dynamic_rr": 4.0}, "Quality 1.5R-4.0R"),
            ("R3_min15_max50", {"strategy.dynamic_tp.min_dynamic_rr": 1.5, "strategy.dynamic_tp.max_dynamic_rr": 5.0}, "Quality 1.5R-5.0R"),
            ("R3_min18_max45", {"strategy.dynamic_tp.min_dynamic_rr": 1.8, "strategy.dynamic_tp.max_dynamic_rr": 4.5}, "High-RR 1.8R-4.5R"),
            ("R3_min20_max50", {"strategy.dynamic_tp.min_dynamic_rr": 2.0, "strategy.dynamic_tp.max_dynamic_rr": 5.0}, "Strict 2.0R-5.0R"),
            ("R3_min15_skip",  {"strategy.dynamic_tp.min_dynamic_rr": 1.5, "strategy.dynamic_tp.max_dynamic_rr": 4.5, "strategy.dynamic_tp.skip_if_no_magnet": True}, "Skip trades with no real chart magnet"),
            ("R3_min13_skip",  {"strategy.dynamic_tp.min_dynamic_rr": 1.3, "strategy.dynamic_tp.max_dynamic_rr": 4.5, "strategy.dynamic_tp.skip_if_no_magnet": True}, "Skip trades w/o magnet (min 1.3R)"),
        ],
    )

    # Round 4: Dynamic Exit Management (Single vs Partial BE vs Partial Chandelier/Swing Trail)
    r4_name, r4_cfg, _ = run_round(
        "R4: Dynamic Exit & Trailing Management",
        r3_cfg,
        [
            ("R4_dyn_single",     {"strategy.exit.mode": "dynamic_single"}, "Full exit at dynamic TP2"),
            ("R4_pbe_50",         {"strategy.exit.mode": "dynamic_partial_be", "strategy.exit.tp1_close_pct": 0.50}, "50% at TP1 + BE -> TP2"),
            ("R4_pbe_35",         {"strategy.exit.mode": "dynamic_partial_be", "strategy.exit.tp1_close_pct": 0.35}, "35% at TP1 + BE -> TP2"),
            ("R4_trail_ch15_50",  {"strategy.exit.mode": "dynamic_partial_trail", "strategy.exit.tp1_close_pct": 0.50, "strategy.exit.trail_mode": "chandelier", "strategy.exit.trail_atr_mult": 1.5}, "50% TP1 + Chandelier 1.5 ATR"),
            ("R4_trail_ch20_50",  {"strategy.exit.mode": "dynamic_partial_trail", "strategy.exit.tp1_close_pct": 0.50, "strategy.exit.trail_mode": "chandelier", "strategy.exit.trail_atr_mult": 2.0}, "50% TP1 + Chandelier 2.0 ATR"),
            ("R4_trail_ch25_35",  {"strategy.exit.mode": "dynamic_partial_trail", "strategy.exit.tp1_close_pct": 0.35, "strategy.exit.trail_mode": "chandelier", "strategy.exit.trail_atr_mult": 2.5}, "35% TP1 + Chandelier 2.5 ATR"),
            ("R4_trail_swing_50", {"strategy.exit.mode": "dynamic_partial_trail", "strategy.exit.tp1_close_pct": 0.50, "strategy.exit.trail_mode": "swing"}, "50% TP1 + LTF Swing Trail"),
            ("R4_trail_act12_ch2",{"strategy.exit.mode": "dynamic_partial_trail", "strategy.exit.tp1_close_pct": 0.0, "strategy.exit.trail_activate_r": 1.2, "strategy.exit.trail_mode": "chandelier", "strategy.exit.trail_atr_mult": 2.0}, "No partial; trail at 1.2R (Chandelier 2.0)"),
        ],
    )

    # Round 5: Order-Flow Absorption, Retest Depth & HTF Wave TP Boost
    r5_name, r5_cfg, _ = run_round(
        "R5: Order-Flow, Entry Retest & Wave Boost",
        r4_cfg,
        [
            ("R5_vz05_r25",      {"strategy.vol_z_min": 0.5, "strategy.retest_frac": 0.25}, "More signals: vol_z >= 0.5"),
            ("R5_vz07_r25",      {"strategy.vol_z_min": 0.7, "strategy.retest_frac": 0.25}, "Moderate: vol_z >= 0.7"),
            ("R5_vz08_r25",      {"strategy.vol_z_min": 0.8, "strategy.retest_frac": 0.25}, "Current: vol_z >= 0.8"),
            ("R5_vz10_r25",      {"strategy.vol_z_min": 1.0, "strategy.retest_frac": 0.25}, "High conviction: vol_z >= 1.0"),
            ("R5_vz08_r20",      {"strategy.vol_z_min": 0.8, "strategy.retest_frac": 0.20}, "Higher fill rate: retest 0.20"),
            ("R5_vz08_r30",      {"strategy.vol_z_min": 0.8, "strategy.retest_frac": 0.30}, "Better entry price: retest 0.30"),
            ("R5_vz08_nowick",   {"strategy.vol_z_min": 0.8, "strategy.require_wick": False}, "Relax wick requirement"),
            ("R5_vz08_wboost13", {"strategy.vol_z_min": 0.8, "strategy.dynamic_tp.wave_tp_boost": 1.3}, "Extend max TP 1.3x w/ 4H Wave/Dow align"),
        ],
    )

    # Round 6: Pool Mode & Session/Multi-Regime Synergy
    r6_name, r6_cfg, _ = run_round(
        "R6: Liquidity Pool & Regime Synergy",
        r5_cfg,
        [
            ("R6_pool_any",     {"strategy.pool_mode": "any"}, "All pools (PDH/Asia/P4H/6h/18h)"),
            ("R6_pool_inst",    {"strategy.pool_mode": "inst"}, "Institutional pools (PDH/Asia/18h)"),
            ("R6_pool_session", {"strategy.pool_mode": "session"}, "Session pools only (PDH/Asia)"),
            ("R6_kz_filter",    {"strategy.use_session": True}, "London/NY UTC 07-20 only"),
            ("R6_comb_er28",    {"strategy.archetype": "COMBINED", "strategy.er_trend_split": 0.28}, "Dual: Sweep(range) + ImpulsePB(trend)"),
            ("R6_comb_er35",    {"strategy.archetype": "COMBINED", "strategy.er_trend_split": 0.35}, "Dual: Sweep(ER<0.35) + ImpulsePB(>=0.35)"),
        ],
    )

    # Round 7: Cost Stress (1.5x) & Final Selection among Top 3 distinct finalists + R0 Fixed
    print(f"\n{'='*118}\nR7: FINALIST 1.5x COST STRESS & HEAD-TO-HEAD (IS + OOS1 ONLY, HOLDOUT LOCKED)\n{'='*118}")
    finalists = [
        ("R0_FIXED_2R", r0_cfg),
        (r1_name, r1_cfg),
        (r4_name, r4_cfg),
        (r6_name, r6_cfg),
    ]
    seen_f = set()
    f_rows = []
    for fname, fcfg in finalists:
        if fname in seen_f:
            continue
        seen_f.add(fname)
        m10 = evaluate(fcfg, feat_map, fund_map, cost_mult=1.0)
        m15 = evaluate(fcfg, feat_map, fund_map, cost_mult=1.5)
        f_rows.append({
            "name": fname,
            "score_1x": m10["score"],
            "score_1.5x": m15["score"],
            "tr_day_4s": m10["tr_day_4s"],
            "rr_med": m10["rr_med"],
            "rr_std": m10["rr_std"],
            "p_is_ret": m10["p_is_ret"],
            "p_o1_ret": m10["p_o1_ret"],
            "p_is_pf": m10["p_is_pf"],
            "p_o1_pf": m10["p_o1_pf"],
            "p_o1_wr": m10["p_o1_wr"],
            "a_is_ret": m10["a_is_ret"],
            "a_o1_ret": m10["a_o1_ret"],
            "ret15_p_o1": m15["p_o1_ret"],
            "liqs_p": m10["liqs_p"],
        })
    df_f = pd.DataFrame(f_rows).sort_values("score_1.5x", ascending=False)
    print(df_f.to_string(index=False))

    # Write CSV & Markdown Experiment Log
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df_log = pd.DataFrame(log_rows)
    df_log.to_csv(REPORT_DIR / "experiment_log.csv", index=False)

    md_parts = [
        "# 动态 SL/TP 八轮优化实验记录日志\n",
        "> **严格遵守**：所有实验仅在 `IS (2021-01→2024-07)` 与 `OOS1 (2024-07→2025-10)` 上评估；**最终盲测期 `2025-10→2027-01` 全程锁定未触碰！**\n",
        f"- 累计完成实验组数：**{len(log_rows)}** 组（完整 CSV：[experiment_log.csv](file:///d:/tradeModel/reports/experiment_log.csv)）\n",
    ]
    md_parts.extend(round_summaries)
    md_parts.append("### R7: 决赛选手 1.5x 成本压力测试 (IS + OOS1)\n\n" + df_f.to_markdown(index=False) + "\n")
    (REPORT_DIR / "experiment_log.md").write_text("\n".join(md_parts), encoding="utf-8")

    # Save winning champion config JSON/YAML for review before locking
    import yaml
    win_name = df_f.iloc[0]["name"]
    win_cfg = dict(finalists)[win_name]
    (REPORT_DIR / "champion_candidate.yaml").write_text(yaml.safe_dump(win_cfg, sort_keys=False), encoding="utf-8")
    print(f"\nSaved experiment log to {REPORT_DIR / 'experiment_log.md'}")
    print(f"Saved champion candidate ({win_name}) to {REPORT_DIR / 'champion_candidate.yaml'}")


if __name__ == "__main__":
    main()
