"""Phase 3: Systematic 6-Year Intraday Archetype Research (IS: 2021-01 -> 2024-07, OOS1: 2024-07 -> 2025-10).

Blind Holdout (2025-10 -> 2026-12, including the entire 2026 -44% bear market) is LOCKED and NEVER touched here.
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path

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

IS_START, IS_END = "2021-01-01", "2024-07-01"
OOS1_START, OOS1_END = "2024-07-01", "2025-10-01"
DAYS_IS = (pd.Timestamp(IS_END) - pd.Timestamp(IS_START)).days
DAYS_OOS1 = (pd.Timestamp(OOS1_END) - pd.Timestamp(OOS1_START)).days

BASE_CFG = {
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
        "htf": "4h",
        "ltf": "15m",
        "dow": {"left_bars": 3, "right_bars": 3, "min_atr_mult": 0.5},
        "elliott": {"left_bars": 3, "right_bars": 3, "min_wave_atr": 1.0, "w4_overlap_tolerance": 0.05},
        "ict": {"left_bars": 2, "right_bars": 2, "displacement_atr": 1.0, "min_fvg_atr": 0.25, "sweep_lookback_bars": 40, "sweep_recent_bars": 8, "fvg_max_age_bars": 16},
        "intraday": {"roll_short": 16, "roll_long": 48, "min_wick_ratio": 0.28, "vol_z_window": 20, "er_period": 18, "ema_fast": 20, "ema_slow": 50},
        "archetype": "SWEEP_REV",
        "htf_filter": "none",
        "pool_mode": "inst",
        "require_absorb": False,
        "require_wick": True,
        "use_delta_align": False,
        "min_er": 0.0,
        "max_er": 1.0,
        "er_trend_split": 0.30,
        "use_session": False,
        "retest_frac": 0.25,
        "sl_atr_mult": 1.5,
        "sl_buffer_atr": 0.15,
        "min_gap_bars": 4,
        "entry": {"order_type": "limit", "limit_expiry_bars": 4},
        "exit": {
            "mode": "single_rr",
            "tp1_rr": 1.5,
            "tp1_close_pct": 0.5,
            "tp2_rr": 2.0,
            "be_trigger_rr": 0.0,
            "be_offset_pct": 0.0008,
            "cooldown_bars": 2,
            "max_hold_bars": 96,  # 24h max hold on 15m
        },
    },
}


def eval_cfg(cfg: dict, feat_cache: dict, fund_cache: dict, symbols, s_t: str, e_t: str, n_days: int) -> dict:
    rets, pfs, exps, g_exps, dds, wrs, trs, liqs, shs, fees_l = [], [], [], [], [], [], [], [], [], []
    for sym in symbols:
        feat = feat_cache[sym]
        fund = fund_cache[sym]
        sigs = generate_intraday_signals(feat, cfg["strategy"], cfg["risk"])
        res = run_backtest(sym, feat, sigs, fund, cfg, initial_equity=10_000.0, start_time=s_t, end_time=e_t)
        m = compute_metrics(res)
        rets.append(m["net_return_pct"])
        pfs.append(m["profit_factor"])
        exps.append(m["expectancy_r"])
        dds.append(m["max_dd_pct"])
        wrs.append(m["win_rate_pct"])
        trs.append(m["trades"])
        liqs.append(m["liquidations"])
        shs.append(m["sharpe"])
        fees_l.append(m["total_fees"])
        gr = float(np.mean([t.gross_pnl / max(t.risk_usd, 1e-9) for t in res.trades])) if res.trades else 0.0
        g_exps.append(gr)
    tot_tr = int(sum(trs))
    return {
        "trades": tot_tr,
        "tr_day": round(tot_tr / max(n_days * len(symbols), 1), 2),
        "avg_ret": round(float(np.mean(rets)), 1),
        "btc_ret": round(rets[0], 1),
        "eth_ret": round(rets[1], 1),
        "avg_pf": round(float(np.mean(pfs)), 2),
        "gross_R": round(float(np.mean(g_exps)), 3),
        "net_R": round(float(np.mean(exps)), 3),
        "wr": round(float(np.mean(wrs)), 1),
        "max_dd": round(float(np.max(dds)), 1),
        "sharpe": round(float(np.mean(shs)), 2),
        "liqs": int(sum(liqs)),
    }


def main() -> None:
    symbols = ["BTCUSDT", "ETHUSDT"]
    feat_cache, fund_cache = {}, {}
    for sym in symbols:
        print(f"Building 6y 15m+4H features for {sym}...")
        kmap, fund = load_symbol_data(DATA_DIR, sym, ["15m", "4h"])
        feat_cache[sym] = build_intraday_features(kmap["15m"], kmap["4h"], BASE_CFG["strategy"], df_funding=fund)
        fund_cache[sym] = fund

    # Structured 18-config hypothesis matrix across all 3 archetypes + COMBINED
    experiments = [
        # --- Archetype 1: SWEEP_REV (Institutional / Any pool sweeps) ---
        ("SW_inst_none_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_none_rr25", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none"}, {}, {"mode": "single_rr", "tp2_rr": 2.5}),
        ("SW_inst_disc_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "disc"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_dow_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "dow"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_wave_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "wave"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_ema_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "ema"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_abs_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none", "require_absorb": True}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_delta_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none", "use_delta_align": True}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_inst_rng_rr20", {"archetype": "SWEEP_REV", "pool_mode": "inst", "htf_filter": "none", "max_er": 0.30}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_any_ema_rr20", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "ema"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_any_disc_rr20", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "disc"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SW_any_abs_rr20", {"archetype": "SWEEP_REV", "pool_mode": "any", "htf_filter": "none", "require_absorb": True}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),

        # --- Archetype 2: SESSION_SWEEP (Judas swing during London/NY) ---
        ("SESS_none_rr20", {"archetype": "SESSION_SWEEP", "use_session": True, "htf_filter": "none"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SESS_ema_rr20", {"archetype": "SESSION_SWEEP", "use_session": True, "htf_filter": "ema"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("SESS_dow_rr20", {"archetype": "SESSION_SWEEP", "use_session": True, "htf_filter": "dow"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),

        # --- Archetype 3: IMPULSE_PB (Trend Pullback via FVG/OB/MSS) ---
        ("IMP_ema_rr20", {"archetype": "IMPULSE_PB", "htf_filter": "ema"}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("IMP_ema_er25_rr25", {"archetype": "IMPULSE_PB", "htf_filter": "ema", "min_er": 0.25}, {}, {"mode": "single_rr", "tp2_rr": 2.5}),
        ("IMP_wave_rr25", {"archetype": "IMPULSE_PB", "htf_filter": "wave"}, {}, {"mode": "single_rr", "tp2_rr": 2.5}),
        ("IMP_dow_rr25", {"archetype": "IMPULSE_PB", "htf_filter": "dow"}, {}, {"mode": "single_rr", "tp2_rr": 2.5}),
        ("IMP_ema_fib", {"archetype": "IMPULSE_PB", "htf_filter": "ema"}, {}, {"mode": "fib_target", "tp1_rr": 1.6, "tp2_rr": 3.0}),

        # --- Archetype 4: COMBINED (Regime-switched SWEEP_REV + IMPULSE_PB) ---
        ("COMB_er30_rr20", {"archetype": "COMBINED", "pool_mode": "inst", "htf_filter": "none", "er_trend_split": 0.30}, {}, {"mode": "single_rr", "tp2_rr": 2.0}),
        ("COMB_er30_pbe", {"archetype": "COMBINED", "pool_mode": "inst", "htf_filter": "none", "er_trend_split": 0.30}, {}, {"mode": "partial_be", "tp1_rr": 1.6, "tp2_rr": 3.0}),
    ]

    is_rows, oos_rows = [], []
    for name, st_u, rk_u, ex_u in experiments:
        c = copy.deepcopy(BASE_CFG)
        c["strategy"].update(st_u)
        c["risk"].update(rk_u)
        c["strategy"]["exit"].update(ex_u)
        im = eval_cfg(c, feat_cache, fund_cache, symbols, IS_START, IS_END, DAYS_IS)
        im["name"] = name
        is_rows.append(im)
        om = eval_cfg(c, feat_cache, fund_cache, symbols, OOS1_START, OOS1_END, DAYS_OOS1)
        om["name"] = name
        oos_rows.append(om)

    cols = ["name", "trades", "tr_day", "avg_ret", "btc_ret", "eth_ret", "avg_pf", "gross_R", "net_R", "wr", "max_dd", "sharpe", "liqs"]
    df_is = pd.DataFrame(is_rows).sort_values("net_R", ascending=False)
    df_oo = pd.DataFrame(oos_rows).sort_values("net_R", ascending=False)

    print(f"\n{'='*118}")
    print(f"INTRADAY 15m+4H — IN-SAMPLE (2021-01 -> 2024-07, 3.5Y) RANKED BY NET EXPECTANCY (R)")
    print(f"{'='*118}")
    print(df_is[cols].to_string(index=False))

    print(f"\n{'='*118}")
    print(f"INTRADAY 15m+4H — OOS1 VALIDATION (2024-07 -> 2025-10, 1.25Y) [BLIND HOLDOUT 2025-10->2026-12 UNTOUCHED]")
    print(f"{'='*118}")
    print(df_oo[cols].to_string(index=False))


if __name__ == "__main__":
    main()
