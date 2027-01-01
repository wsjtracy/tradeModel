"""Unit tests verifying exact fees, funding payments, limit fills, SL/TP ordering, and 50x liquidation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.strategy.risk_manager import compute_liq_price


def _make_cfg(order_type: str = "limit", exit_mode: str = "single_rr", leverage: int = 50, risk_pct: float = 0.02):
    return {
        "exchange": {
            "maker_fee": 0.0002,
            "taker_fee": 0.0005,
            "slippage_map": {"BTCUSDT": 0.0},
            "mmr_map": {"BTCUSDT": 0.004},
            "clearance_fee": 0.0005,
        },
        "risk": {
            "leverage": leverage,
            "risk_per_trade_pct": risk_pct,
            "max_account_leverage": 20.0,
            "min_sl_pct": 0.002,
            "max_sl_pct": 0.015,
            "max_funding_rate_abs": 0.01,
        },
        "strategy": {
            "entry": {"order_type": order_type, "limit_expiry_bars": 5},
            "exit": {
                "mode": exit_mode,
                "tp1_rr": 1.5,
                "tp1_close_pct": 0.5,
                "tp2_rr": 2.0,
                "be_trigger_rr": 0.0,
                "be_offset_pct": 0.0008,
                "cooldown_bars": 0,
                "max_hold_bars": 50,
            },
        },
    }


def _make_bars(rows):
    dt = pd.date_range("2025-01-01 00:00", periods=len(rows), freq="15min", tz="UTC")
    open_ms = np.array([int(x.timestamp() * 1000) for x in dt], dtype=np.int64)
    step_ms = 15 * 60 * 1000
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["open_time"] = open_ms
    df["close_time"] = open_ms + step_ms
    df["datetime"] = dt
    return df


def _empty_signals(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal_dir": np.zeros(n, dtype=np.int8),
            "entry_price": np.full(n, np.nan),
            "stop_price": np.full(n, np.nan),
            "tp_fib_price": np.full(n, np.nan),
            "trigger_type": np.full(n, "", dtype=object),
            "wave_phase": np.full(n, "", dtype=object),
        }
    )


def test_exact_limit_fill_maker_fees_and_funding() -> None:
    # Bar 0: signal Long limit @ 100.0, SL @ 99.0 (1%), TP @ 102.0 (2R)
    # Bar 1: low penetrates 99.9 < 100.0 -> limit fills!
    # Bar 2: positive funding event of +0.001 (0.1%) hits -> Long PAYS!
    # Bar 3: high hits 102.5 -> TP fills at 102.0 (maker)
    bars = _make_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.4, 99.9, 100.1),
        (100.1, 100.5, 100.0, 100.0),
        (100.0, 102.5, 99.9, 102.2),
    ])
    sigs = _empty_signals(len(bars))
    sigs.loc[0, ["signal_dir", "entry_price", "stop_price", "trigger_type", "wave_phase"]] = [
        1, 100.0, 99.0, "TEST", "W2_RETRACE"
    ]
    # Funding settled inside bar 2
    fund_ts = int(bars["open_time"].iloc[2] + 60_000)
    funding = pd.DataFrame({"funding_time": [fund_ts], "funding_rate": [0.001]})

    cfg = _make_cfg(order_type="limit", exit_mode="single_rr", leverage=50, risk_pct=0.02)
    res = run_backtest("BTCUSDT", bars, sigs, funding, cfg, initial_equity=10_000.0)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.exit_reason == "TP"
    assert abs(tr.entry_price - 100.0) < 1e-9
    assert abs(tr.exit_price - 102.0) < 1e-9

    # Verify exact math:
    # effective_stop_pct = 0.01 + 0.0002 (maker) + 0.0005 (taker SL) + 0 = 0.0107
    # notional = 200 / 0.0107 = 18691.588785...
    expected_notional = 200.0 / 0.0107
    expected_qty = expected_notional / 100.0
    expected_gross = expected_qty * (102.0 - 100.0)
    expected_fees = expected_qty * 100.0 * 0.0002 + expected_qty * 102.0 * 0.0002
    # Funding at bar 2 close (100.0): -1 * qty * 100.0 * 0.001
    expected_funding = -expected_qty * 100.0 * 0.001
    expected_net = expected_gross - expected_fees + expected_funding

    assert abs(tr.notional - expected_notional) < 1e-4
    assert abs(tr.gross_pnl - expected_gross) < 1e-4
    assert abs(tr.fees_paid - expected_fees) < 1e-4
    assert abs(tr.funding_pnl - expected_funding) < 1e-4
    assert abs(tr.net_pnl - expected_net) < 1e-4


def test_conservative_same_bar_sl_before_tp() -> None:
    bars = _make_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.3, 99.8, 100.1),  # fills limit @ 100.0
        (100.1, 105.0, 98.5, 103.0),  # BOTH TP (102) and SL (99) inside bar!
    ])
    sigs = _empty_signals(len(bars))
    sigs.loc[0, ["signal_dir", "entry_price", "stop_price", "trigger_type", "wave_phase"]] = [
        1, 100.0, 99.0, "TEST", "W2_RETRACE"
    ]
    cfg = _make_cfg(order_type="limit", exit_mode="single_rr", leverage=50, risk_pct=0.02)
    res = run_backtest("BTCUSDT", bars, sigs, None, cfg, initial_equity=10_000.0)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "SL"
    assert res.trades[0].net_pnl < 0


def test_50x_isolated_liquidation_price_and_trigger() -> None:
    # At 50x, MMR=0.4%, long entry=100 -> base liq ≈ 100 * (1 - 0.02 + 0.004) = 98.40
    liq = compute_liq_price(100.0, 1, 50, 0.004)
    assert abs(liq - 98.40) < 1e-9

    # True gap bar opens BELOW liq (~98.42) -> liquidation triggers
    bars_gap = _make_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.3, 99.8, 100.1),  # fills @ 100.0
        (97.5, 98.0, 97.0, 97.5),     # gap open past SL & liq!
    ])
    sigs = _empty_signals(len(bars_gap))
    sigs.loc[0, ["signal_dir", "entry_price", "stop_price", "trigger_type", "wave_phase"]] = [
        1, 100.0, 99.0, "TEST", "W2_RETRACE"
    ]
    cfg = _make_cfg(order_type="limit", exit_mode="single_rr", leverage=50, risk_pct=0.02)
    res_gap = run_backtest("BTCUSDT", bars_gap, sigs, None, cfg, initial_equity=10_000.0)
    assert res_gap.liquidation_count == 1
    assert res_gap.trades[0].exit_reason == "LIQUIDATION"
    assert res_gap.trades[0].net_pnl < -res_gap.trades[0].isolated_margin

    # Normal wick opens above SL (99.5) and sweeps to 97.0 -> SL triggers BEFORE liq!
    bars_wick = _make_bars([
        (100.2, 100.5, 100.1, 100.3),
        (100.2, 100.3, 99.8, 100.1),  # fills @ 100.0
        (99.5, 99.6, 97.0, 97.5),     # wick through SL then liq
    ])
    res_wick = run_backtest("BTCUSDT", bars_wick, sigs, None, cfg, initial_equity=10_000.0)
    assert res_wick.liquidation_count == 0
    assert res_wick.trades[0].exit_reason == "SL"


def test_dynamic_partial_tp_and_chandelier_trail() -> None:
    # Bar 0: signal Long @ 100.0, SL @ 99.0, dynamic TP1 @ 101.4 (1.4R), TP2 @ 104.0 (4.0R)
    # Bar 1: fills limit @ 100.0
    # Bar 2: hits TP1 (101.5) -> closes 50% @ 101.4, moves SL to BE+fees & activates trail
    # Bar 3: rallies to 103.0 -> chandelier SL trails up to 103.0 - 2.0*0.4 = 102.2
    # Bar 4: drops to 102.0 -> hits TRAIL_STOP @ 102.2!
    bars = _make_bars([
        (100.2, 100.4, 100.1, 100.2),
        (100.1, 100.3, 99.9, 100.1),
        (100.1, 101.5, 100.0, 101.4),
        (101.4, 103.0, 101.3, 102.8),
        (102.7, 102.8, 102.0, 102.1),
    ])
    bars["atr"] = 0.4
    sigs = _empty_signals(len(bars))
    sigs["tp1_price"] = np.nan
    sigs["tp2_price"] = np.nan
    sigs["planned_rr"] = np.nan
    sigs["target_source"] = ""
    sigs.loc[0, ["signal_dir", "entry_price", "stop_price", "tp1_price", "tp2_price", "planned_rr", "target_source", "trigger_type", "wave_phase"]] = [
        1, 100.0, 99.0, 101.4, 104.0, 4.0, "PDH", "TEST", "W3_IMPULSE"
    ]
    cfg = _make_cfg(order_type="limit", exit_mode="dynamic_partial_trail", leverage=50, risk_pct=0.02)
    cfg["strategy"]["exit"]["trail_mode"] = "chandelier"
    cfg["strategy"]["exit"]["trail_atr_mult"] = 2.0
    res = run_backtest("BTCUSDT", bars, sigs, None, cfg, initial_equity=10_000.0)
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.tp1_hit is True
    assert tr.exit_reason == "TRAIL_STOP"
    assert abs(tr.planned_rr - 4.0) < 1e-9
    assert tr.target_source == "PDH"
    assert abs(tr.exit_price - 102.2) < 1e-6
    assert tr.net_pnl > 0
