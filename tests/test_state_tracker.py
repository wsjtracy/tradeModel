"""Unit tests for the stateful full-lifecycle tracker & vision feed parser."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.live_feed import _kline_rows_to_df
from src.live.state_tracker import advance_symbol_tf_state


def _make_cfg() -> dict:
    return {
        "exchange": {
            "maker_fee": 0.0002,
            "taker_fee": 0.0005,
            "slippage_map": {"BTCUSDT": 0.0},
            "mmr_map": {"BTCUSDT": 0.004},
        },
        "risk": {
            "leverage": 50,
            "risk_per_trade_pct": 0.01,
            "max_account_leverage": 12.5,
            "min_sl_pct": 0.005,
            "max_sl_pct": 0.015,
        },
        "strategy": {
            "entry": {"order_type": "limit", "limit_expiry_bars": 4},
            "exit": {
                "mode": "dynamic_partial_trail",
                "tp2_rr": 3.0,
                "max_hold_bars": 48,
                "trail_mode": "chandelier",
                "trail_atr_mult": 2.0,
                "trail_activate_r": 1.2,
            },
        },
    }


def _make_feat_bars(rows):
    dt = pd.date_range("2026-12-01 00:00", periods=len(rows), freq="1h", tz="UTC")
    open_ms = np.array([int(x.timestamp() * 1000) for x in dt], dtype=np.int64)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["open_time"] = open_ms
    df["close_time"] = open_ms + 3_600_000
    df["datetime"] = dt
    df["atr"] = 0.4
    df["ltf_last_sh"] = np.nan
    df["ltf_last_sl"] = np.nan
    df["wave_phase"] = "W3_IMPULSE"
    return df


def _empty_sigs(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "signal_dir": np.zeros(n, dtype=np.int8),
        "entry_price": np.full(n, np.nan),
        "stop_price": np.full(n, np.nan),
        "tp2_price": np.full(n, np.nan),
        "planned_rr": np.full(n, np.nan),
        "target_source": np.full(n, "", dtype=object),
        "wave_phase": np.full(n, "W3_IMPULSE", dtype=object),
    })


def test_full_lifecycle_and_idempotency() -> None:
    cfg = _make_cfg()
    tier_fn = lambda sr, fr, d: "A+"

    # Step 1: First bar produces NEW_SIGNAL (Long limit @ 100.0, SL @ 99.0, TP @ 104.0)
    feat1 = _make_feat_bars([(100.2, 100.5, 100.1, 100.3)])
    sigs1 = _empty_sigs(1)
    sigs1.loc[0, ["signal_dir", "entry_price", "stop_price", "tp2_price", "planned_rr", "target_source"]] = [
        1, 100.0, 99.0, 104.0, 4.0, "PDH"
    ]
    st, ev1 = advance_symbol_tf_state(None, feat1, sigs1, cfg, "BTCUSDT", "1H+4H", "主力日内", tier_fn, 10000, 0.01, 50)
    assert [e["event"] for e in ev1] == ["NEW_SIGNAL"]
    assert st["pending"] is not None

    # Idempotency check: re-running same bar emits zero duplicate events
    st_idem, ev_idem = advance_symbol_tf_state(st, feat1, sigs1, cfg, "BTCUSDT", "1H+4H", "主力日内", tier_fn, 10000, 0.01, 50)
    assert ev_idem == []
    assert st_idem == st

    # Step 2: Bar 2 penetrates 99.9 -> ORDER_FILLED
    feat2 = _make_feat_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.4, 99.9, 100.2),
    ])
    sigs2 = _empty_sigs(2)
    st, ev2 = advance_symbol_tf_state(st, feat2, sigs2, cfg, "BTCUSDT", "1H+4H", "主力日内", tier_fn, 10000, 0.01, 50)
    assert [e["event"] for e in ev2] == ["ORDER_FILLED"]
    assert st["position"] is not None

    # Step 3: Bar 3 rallies to 102.0 (>= 1.2R) -> activates chandelier trail (102.0 - 0.8 = 101.2) -> SL_TP_UPDATED
    feat3 = _make_feat_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.4, 99.9, 100.2),
        (100.2, 102.0, 100.1, 101.9),
    ])
    sigs3 = _empty_sigs(3)
    st, ev3 = advance_symbol_tf_state(st, feat3, sigs3, cfg, "BTCUSDT", "1H+4H", "主力日内", tier_fn, 10000, 0.01, 50)
    assert [e["event"] for e in ev3] == ["SL_TP_UPDATED"]
    assert abs(ev3[0]["new_sl"] - 101.2) < 1e-6

    # Step 4: Bar 4 drops to 101.0 -> hits TRAIL_STOP -> POSITION_CLOSED (positive R!)
    feat4 = _make_feat_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.4, 99.9, 100.2),
        (100.2, 102.0, 100.1, 101.9),
        (101.8, 101.9, 101.0, 101.1),
    ])
    sigs4 = _empty_sigs(4)
    st, ev4 = advance_symbol_tf_state(st, feat4, sigs4, cfg, "BTCUSDT", "1H+4H", "主力日内", tier_fn, 10000, 0.01, 50)
    assert [e["event"] for e in ev4] == ["POSITION_CLOSED"]
    assert ev4[0]["reason"] == "TRAIL_STOP"
    assert ev4[0]["r_multiple"] > 0.5
    assert st["position"] is None


def test_vision_kline_rows_parser() -> None:
    rows = [
        [1704067200000, "42000", "42500", "41900", "42300", "100", 1704070799999, "4220000", 500, "60", "2532000", "0"],
    ]
    df = _kline_rows_to_df(rows, 3_600_000)
    assert len(df) == 1
    assert abs(df["taker_delta"].iloc[0] - 20.0) < 1e-9
    assert abs(df["delta_ratio"].iloc[0] - 0.2) < 1e-9
