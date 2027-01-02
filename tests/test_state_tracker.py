"""Unit tests for the stateful full-lifecycle tracker & vision feed parser."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.live_feed import _kline_rows_to_df
from src.live.state_tracker import COLOR_SL_TP, advance_symbol_tf_state, build_discord_embeds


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


def test_discord_embeds_highlight_sltp_and_show_all_active() -> None:
    entries = {
        "BTCUSDT:1H+4H": {
            "position": {
                "dir": 1,
                "tier": "A+",
                "entry_price": 50000.0,
                "last_price": 51000.0,
                "init_sl": 49500.0,
                "cur_sl": 50200.0,
                "last_old_sl": 49500.0,
                "sl_move_count": 1,
                "sl_changed_this_bar": True,
                "tp2_price": 52000.0,
                "tp_changed_this_bar": False,
                "unrealized_r": 2.0,
                "mfe_r": 2.2,
                "bars_held": 5,
            }
        },
        "ADAUSDT:15M+1H": {
            "pending": {
                "dir": -1,
                "tier": "B-15M",
                "entry_price": 0.45,
                "last_price": 0.448,
                "stop_price": 0.455,
                "tp2_price": 0.435,
                "planned_rr": 3.0,
                "target_source": "RNG:OPP_OB",
                "distance_to_fill_pct": -0.44,
                "expiry_remaining": 3,
            }
        },
    }
    sltp_ev = [{
        "event": "SL_TP_UPDATED",
        "symbol": "BTCUSDT",
        "tf": "1H+4H",
        "role": "主力日内",
        "tier": "A+",
        "direction": "LONG",
        "bar_time": "2027-01-01 18:00",
        "entry_price": 50000.0,
        "current_price": 51000.0,
        "old_sl": 49500.0,
        "new_sl": 50200.0,
        "sl_change_pct": 1.4,
        "sl_move_count": 1,
        "tp_price": 52000.0,
        "tp_changed": False,
        "locked_r": 0.4,
        "mfe_r": 2.2,
        "activated": True,
    }]

    # Case 1: SL/TP update event + overview board
    embeds = build_discord_embeds(sltp_ev, entries, "2027-01-01 18:00 UTC", pages_url="https://example.com/")
    assert len(embeds) == 2
    assert embeds[0]["color"] == COLOR_SL_TP
    assert "SL/TP" in embeds[0]["title"]
    assert "49,500.00" in embeds[0]["fields"][0]["value"]
    assert "-1.00%" in embeds[0]["fields"][0]["value"]
    assert "50,200.00" in embeds[0]["fields"][0]["value"]
    assert "+0.40%" in embeds[0]["fields"][0]["value"]
    assert "+4.00%" in embeds[0]["fields"][2]["value"]
    # Overview board lists BOTH open & pending with SL/TP % distances
    board = embeds[1]
    assert "全部活跃信号总览" in board["title"]
    full_board_text = " ".join(f["value"] for f in board["fields"])
    assert "BTCUSDT" in full_board_text and "ADAUSDT" in full_board_text
    assert "+2.00%" in full_board_text  # BTC floating price %
    assert "+0.40%" in full_board_text and "+4.00%" in full_board_text  # BTC SL/TP %
    assert "-1.11%" in full_board_text and "+3.33%" in full_board_text  # ADA short SL/TP %
    assert "本轮SL已改" in full_board_text
    for em in embeds:
        assert len(em["title"]) <= 256
        for f in em.get("fields", []):
            assert len(f["value"]) <= 1024

    # Case 2: No new events, STILL outputs overview board listing ALL active signals!
    embeds_quiet = build_discord_embeds([], entries, "2027-01-01 18:15 UTC")
    assert len(embeds_quiet) == 1
    assert "全部活跃信号总览" in embeds_quiet[0]["title"]

    # Case 3: NEW_SIGNAL, ORDER_FILLED, POSITION_CLOSED all include % distances
    lifecycle_evs = [
        {
            "event": "NEW_SIGNAL",
            "symbol": "ETHUSDT",
            "tf": "1H+4H",
            "role": "主力日内",
            "tier": "A+",
            "direction": "LONG",
            "bar_time": "2027-01-01 18:00",
            "entry_price": 2000.0,
            "current_price": 2005.0,
            "stop_price": 1980.0,
            "sl_pct": 1.0,
            "tp_price": 2060.0,
            "rr": 3.0,
            "target_source": "PDH",
            "est_liq": 1968.0,
            "isolated_margin": 100.0,
            "risk_usd": 50.0,
            "expiry_bars": 4,
        },
        {
            "event": "ORDER_FILLED",
            "symbol": "ETHUSDT",
            "tf": "1H+4H",
            "role": "主力日内",
            "tier": "A+",
            "direction": "SHORT",
            "bar_time": "2027-01-01 19:00",
            "entry_price": 2000.0,
            "stop_price": 2020.0,
            "tp_price": 1940.0,
            "rr": 3.0,
            "target_source": "PDL",
            "est_liq": 2032.0,
            "isolated_margin": 100.0,
        },
        {
            "event": "POSITION_CLOSED",
            "symbol": "ETHUSDT",
            "tf": "1H+4H",
            "role": "主力日内",
            "tier": "A+",
            "direction": "SHORT",
            "bar_time": "2027-01-01 21:00",
            "entry_price": 2000.0,
            "exit_price": 1940.0,
            "reason": "TP2",
            "r_multiple": 2.95,
            "margin_roi_pct": 147.5,
            "bars_held": 2,
        },
    ]
    lc_embeds = build_discord_embeds(lifecycle_evs, {}, "2027-01-01 21:00 UTC")
    assert "-1.00%" in lc_embeds[0]["fields"][1]["value"]
    assert "+3.00%" in lc_embeds[0]["fields"][2]["value"]
    assert "-1.00%" in lc_embeds[1]["fields"][1]["value"]
    assert "+3.00%" in lc_embeds[1]["fields"][2]["value"]
    assert "+3.00%" in lc_embeds[2]["fields"][0]["value"]


def test_interactive_html_tf_buttons_and_sync(tmp_path) -> None:
    from src.research.tv_chart import build_interactive_tv_html

    sample_tf = lambda desc: {
        "desc": desc,
        "candles": [["2027-01-01 00:00", 100.0, 102.0, 99.0, 101.0, 1000.0]],
        "trades": [],
        "pending": [],
        "levels": {"pdh": 103.0, "pdl": 98.0, "asia_hi": 102.0, "asia_lo": 99.0, "dow": "BULL", "wave_phase": "W3_IMPULSE"},
    }
    payload = {
        "symbols": {
            "BTCUSDT": {
                "is_major": True,
                "timeframes": {
                    "1H+4H": {
                        **sample_tf("主力日内"),
                        "pending": [{
                            "status": "OPEN",
                            "dir": 1,
                            "entry": 100.0,
                            "last_px": 101.2,
                            "sl": 99.0,
                            "tp2": 103.0,
                            "sl_pct": -1.0,
                            "tp_pct": 3.0,
                            "unrealized_r": 1.2,
                            "float_pct": 1.2,
                            "rr": 3.0,
                            "src": "OPEN:PDH",
                        }],
                    },
                    "4H+1D": sample_tf("A++狙击"),
                },
            },
            "ADAUSDT": {
                "is_major": False,
                "timeframes": {
                    "15M+1H": {
                        **sample_tf("山寨短线"),
                        "pending": [{
                            "status": "PENDING",
                            "dir": -1,
                            "entry": 0.45,
                            "last_px": 0.448,
                            "sl": 0.455,
                            "tp2": 0.435,
                            "sl_pct": -1.11,
                            "tp_pct": 3.33,
                            "dist_pct": -0.44,
                            "exp_rem": 3,
                            "rr": 3.0,
                            "src": "RNG:OPP_OB",
                        }],
                    },
                    "1H+4H": sample_tf("主力日内"),
                    "4H+1D": sample_tf("A++狙击"),
                },
            },
        }
    }
    out = tmp_path / "chart.html"
    build_interactive_tv_html(payload, out)
    html = out.read_text(encoding="utf-8")
    assert 'id="tf-btns"' in html
    assert "function selectTF(" in html
    assert "function renderTfButtons(" in html
    assert '"15M+1H"' in html and '"1H+4H"' in html and '"4H+1D"' in html
    assert "15M → 15M+1H" in html
    assert "1H → 1H+4H" in html
    assert "4H → 4H+1D" in html
    assert 'id="bottom-dock"' in html
    assert "function renderBottomDock(" in html
    assert "function selectSymbolAndTF(" in html
    assert "当前持仓与活跃信号" in html
    assert '"status":"OPEN"' in html
    assert "@media (max-width: 900px)" in html
    assert 'id="mob-nav"' in html
    assert "touchstart" in html and "touchmove" in html
    assert "function setMobileTab(" in html


def test_fetch_klines_paginated_dedup_and_order(monkeypatch) -> None:
    import src.data.live_feed as lf

    step = 3_600_000
    base_ms = 1704067200000

    def _row(i: int):
        t = base_ms + i * step
        return [t, "100", "105", "99", "102", "10", t + step - 1, "1020", 5, "6", "612", "0"]

    calls = []

    def _fake_get(url, params, timeout=15, retries=4):
        calls.append(dict(params))
        if "endTime" not in params:
            # First page: newest 1000 bars (indices 200..1199)
            return [_row(i) for i in range(200, 1200)]
        # Second page: overlapping bars (indices 0..204)
        return [_row(i) for i in range(0, 205)]

    monkeypatch.setattr(lf, "_get_json_with_retries", _fake_get)
    monkeypatch.setattr(lf, "_data_source_mode", lambda: "vision")

    df = lf.fetch_klines_paginated("BTCUSDT", interval="1h", total_bars=1200)
    assert len(calls) == 2
    assert len(df) == 1200
    assert df["open_time"].is_monotonic_increasing
    assert df["open_time"].is_unique
    assert int(df["open_time"].iloc[0]) == base_ms
    assert int(df["open_time"].iloc[-1]) == base_ms + 1199 * step


def test_interactive_html_split_json_mode(tmp_path) -> None:
    import json
    from src.research.tv_chart import build_interactive_tv_html

    sample_tf = lambda desc, px: {
        "desc": desc,
        "candles": [["2027-01-01 00:00", px, px + 2.0, px - 1.0, px + 1.0, 1000.0]],
        "trades": [],
        "pending": [],
        "levels": {"pdh": px + 3.0, "pdl": px - 2.0, "asia_hi": px + 2.0, "asia_lo": px - 1.0, "dow": "BULL", "wave_phase": "W3_IMPULSE"},
    }
    payload = {
        "updated_at_utc": "2027-01-01 20:00 UTC",
        "symbols": {
            "BTCUSDT": {
                "is_major": True,
                "timeframes": {
                    "1H+4H": {
                        **sample_tf("主力日内", 100.0),
                        "pending": [{"status": "OPEN", "dir": 1, "entry": 100.0, "last_px": 101.0, "sl": 99.0, "tp2": 103.0, "rr": 3.0, "src": "OPEN:PDH"}],
                    },
                    "4H+1D": sample_tf("A++狙击", 100.0),
                },
            },
            "ADAUSDT": {
                "is_major": False,
                "timeframes": {
                    "15M+1H": sample_tf("山寨短线", 0.5),
                    "1H+4H": sample_tf("主力日内", 0.5),
                    "4H+1D": sample_tf("A++狙击", 0.5),
                },
            },
        },
    }
    data_dir = tmp_path / "data"
    index_path = tmp_path / "index.html"
    build_interactive_tv_html(payload, index_path, split_data_dir=data_dir)

    btc_json = data_dir / "BTCUSDT.json"
    ada_json = data_dir / "ADAUSDT.json"
    assert btc_json.exists() and ada_json.exists()
    btc_obj = json.loads(btc_json.read_text(encoding="utf-8"))
    assert "candles" in btc_obj["timeframes"]["1H+4H"]
    assert "htf_overlays" in btc_obj["timeframes"]["1H+4H"]

    html = index_path.read_text(encoding="utf-8")
    assert '"split_mode":true' in html
    assert "async function ensureSymbolLoaded(" in html
    assert '"active_items"' in html
    assert '"candles":' not in html
