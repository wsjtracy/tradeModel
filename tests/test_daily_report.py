"""Unit tests for daily trading summary aggregation & formatters."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.live.daily_report import (
    aggregate_daily_stats,
    build_daily_summary_embeds,
    format_daily_markdown,
    resolve_report_window,
)


def test_resolve_report_window_modes() -> None:
    # 00:05 BJT (16:05 UTC previous day) -> auto selects yesterday's full 24h
    now_midnight_bjt = datetime(2027, 1, 1, 16, 5, tzinfo=timezone.utc)
    lbl, s_utc, e_utc, desc = resolve_report_window("auto", now_utc=now_midnight_bjt)
    assert lbl == "2027-01-01"
    assert s_utc == pd.Timestamp("2026-12-31 16:00:00+00:00")
    assert e_utc == pd.Timestamp("2027-01-01 16:00:00+00:00")
    assert "2027-01-01 00:00 ~ 24:00" in desc

    # 15:30 BJT (07:30 UTC) -> auto selects today so far
    now_midday_bjt = datetime(2027, 1, 2, 7, 30, tzinfo=timezone.utc)
    lbl2, s2, e2, desc2 = resolve_report_window("auto", now_utc=now_midday_bjt)
    assert lbl2 == "2027-01-02"
    assert s2 == pd.Timestamp("2027-01-01 16:00:00+00:00")
    assert e2 == pd.Timestamp("2027-01-02 07:30:00+00:00")
    assert "00:00 ~ 15:30" in desc2

    # Explicit date
    lbl3, s3, e3, _ = resolve_report_window("2026-12-25", now_utc=now_midday_bjt)
    assert lbl3 == "2026-12-25"
    assert s3 == pd.Timestamp("2026-12-24 16:00:00+00:00")
    assert e3 == pd.Timestamp("2026-12-25 16:00:00+00:00")


def test_aggregate_daily_stats_and_embeds() -> None:
    s_utc = pd.Timestamp("2026-12-31 16:00:00+00:00")
    e_utc = pd.Timestamp("2027-01-01 16:00:00+00:00")
    symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT"]

    trades = [
        {
            "symbol": "BTCUSDT",
            "tf": "1H+4H",
            "direction": 1,
            "entry_time": pd.Timestamp("2027-01-01 01:00:00+00:00"),
            "exit_time": pd.Timestamp("2027-01-01 05:00:00+00:00"),
            "entry_price": 50000.0,
            "exit_price": 51000.0,
            "net_pnl": 100.0,
            "r_multiple": 2.0,
            "planned_rr": 2.5,
            "exit_reason": "TP2",
        },
        {
            "symbol": "ADAUSDT",
            "tf": "15M+1H",
            "direction": -1,
            "entry_time": pd.Timestamp("2027-01-01 03:00:00+00:00"),
            "exit_time": pd.Timestamp("2027-01-01 04:00:00+00:00"),
            "entry_price": 0.50,
            "exit_price": 0.505,
            "net_pnl": -50.0,
            "r_multiple": -1.0,
            "planned_rr": 2.0,
            "exit_reason": "SL",
        },
        {
            # Outside window -> ignored
            "symbol": "ETHUSDT",
            "tf": "4H+1D",
            "direction": 1,
            "entry_time": pd.Timestamp("2026-12-30 01:00:00+00:00"),
            "exit_time": pd.Timestamp("2026-12-30 12:00:00+00:00"),
            "entry_price": 2000.0,
            "exit_price": 2050.0,
            "net_pnl": 120.0,
            "r_multiple": 2.4,
            "planned_rr": 3.0,
            "exit_reason": "TP2",
        },
    ]

    state = {
        "entries": {
            "BTCUSDT:1H+4H": {"position": {"dir": 1}, "pending": None},
            "ADAUSDT:4H+1D": {"position": None, "pending": {"dir": -1}},
        }
    }

    st = aggregate_daily_stats(trades, symbols, s_utc, e_utc, active_state=state)
    assert st["opened_count"] == 2
    assert st["closed_count"] == 2
    assert st["wins"] == 1 and st["losses"] == 1
    assert st["win_rate_pct"] == 50.0
    assert st["total_r"] == 1.0
    assert st["total_pnl"] == 50.0
    assert st["payoff_ratio"] == 2.0
    assert st["profit_factor"] == 2.0
    assert st["avg_planned_rr"] == 2.25
    assert st["avg_move_pct"] == 0.5  # (+2.0% + (-1.0%)) / 2
    assert [x["symbol"] for x in st["active_symbols"]] == ["BTCUSDT", "ADAUSDT"]
    assert st["quiet_symbols"] == ["ETHUSDT"]
    assert st["open_now_count"] == 1
    assert st["pending_now_count"] == 1

    embeds = build_daily_summary_embeds(st, "2027-01-01", "2027-01-01 00:00 ~ 24:00 (UTC+8)", pages_url="https://example.com/")
    assert len(embeds) == 2
    assert "每日交易复盘总览" in embeds[0]["title"]
    assert "各交易对开单明细 (2/3 币有开单)" in embeds[1]["title"]
    for em in embeds:
        assert len(em["title"]) <= 256
        for f in em.get("fields", []):
            assert len(f["value"]) <= 1024

    md = format_daily_markdown(st, "2027-01-01", "2027-01-01 00:00 ~ 24:00 (UTC+8)")
    assert "BTCUSDT" in md and "ADAUSDT" in md and "ETHUSDT" in md
    assert "2.00" in md


def test_update_daily_excel_idempotent_and_multi_day(tmp_path) -> None:
    from openpyxl import load_workbook
    from src.live.daily_report import update_daily_excel

    s_utc = pd.Timestamp("2026-12-31 16:00:00+00:00")
    e_utc = pd.Timestamp("2027-01-01 16:00:00+00:00")
    symbols = ["BTCUSDT", "ADAUSDT"]
    trades_d1 = [
        {
            "symbol": "BTCUSDT",
            "tf": "1H+4H",
            "direction": 1,
            "entry_time": pd.Timestamp("2027-01-01 01:00:00+00:00"),
            "exit_time": pd.Timestamp("2027-01-01 05:00:00+00:00"),
            "entry_price": 50000.0,
            "exit_price": 51000.0,
            "net_pnl": 100.0,
            "r_multiple": 2.0,
            "planned_rr": 2.5,
            "exit_reason": "TP2",
            "target_source": "PDH",
        },
        {
            "symbol": "ADAUSDT",
            "tf": "15M+1H",
            "direction": -1,
            "entry_time": pd.Timestamp("2027-01-01 03:00:00+00:00"),
            "exit_time": pd.Timestamp("2027-01-01 04:00:00+00:00"),
            "entry_price": 0.50,
            "exit_price": 0.505,
            "net_pnl": -50.0,
            "r_multiple": -1.0,
            "planned_rr": 2.0,
            "exit_reason": "SL",
            "target_source": "PDL",
        },
    ]
    st1 = aggregate_daily_stats(trades_d1, symbols, s_utc, e_utc)
    xlsx = tmp_path / "daily_trading_log.xlsx"

    # First write
    update_daily_excel(xlsx, st1, "2027-01-01", "2027-01-01 00:00 ~ 24:00 (UTC+8)")
    # Re-write same date -> must NOT duplicate
    update_daily_excel(xlsx, st1, "2027-01-01", "2027-01-01 00:00 ~ 24:00 (UTC+8)")

    wb = load_workbook(xlsx, data_only=False)
    assert wb.sheetnames == ["每日总览", "交易对明细", "逐笔成交"]
    assert wb["每日总览"].max_row == 2  # header + 1 day
    assert wb["交易对明细"].max_row == 3  # header + 2 symbols
    assert wb["逐笔成交"].max_row == 3  # header + 2 trades
    assert wb["每日总览"]["J2"].value == "=SUM($H$2:H2)"
    assert wb["每日总览"]["K2"].value == "=SUM($I$2:I2)"

    # Add Day 2
    trades_d2 = [
        {
            "symbol": "BTCUSDT",
            "tf": "1H+4H",
            "direction": 1,
            "entry_time": pd.Timestamp("2027-01-02 01:00:00+00:00"),
            "exit_time": pd.Timestamp("2027-01-02 03:00:00+00:00"),
            "entry_price": 51000.0,
            "exit_price": 52020.0,
            "net_pnl": 75.0,
            "r_multiple": 1.5,
            "planned_rr": 2.0,
            "exit_reason": "TP2",
            "target_source": "PDH",
        },
    ]
    st2 = aggregate_daily_stats(
        trades_d2,
        symbols,
        pd.Timestamp("2027-01-01 16:00:00+00:00"),
        pd.Timestamp("2027-01-02 16:00:00+00:00"),
    )
    update_daily_excel(xlsx, st2, "2027-01-02", "2027-01-02 00:00 ~ 24:00 (UTC+8)")
    wb2 = load_workbook(xlsx, data_only=False)
    assert wb2["每日总览"].max_row == 3
    assert wb2["每日总览"]["A2"].value == "2027-01-01"
    assert wb2["每日总览"]["A3"].value == "2027-01-02"
    assert wb2["每日总览"]["J3"].value == "=SUM($H$2:H3)"
    assert wb2["每日总览"]["K3"].value == "=SUM($I$2:I3)"

    # Export GitHub-previewable CSV & Markdown views
    from src.live.daily_report import export_daily_github_views
    csv_p, md_p = export_daily_github_views(xlsx, tmp_path / "daily_trading_log.csv", tmp_path / "daily_trading_log.md")
    assert csv_p.exists() and md_p.exists()
    csv_txt = csv_p.read_text(encoding="utf-8-sig")
    md_txt = md_p.read_text(encoding="utf-8")
    assert "2027-01-01" in csv_txt and "2027-01-02" in csv_txt
    assert "2.5" in csv_txt and "125.0" in csv_txt
    assert "2027-01-01" in md_txt and "2027-01-02" in md_txt
    assert "+2.50R" in md_txt and "$+125.00" in md_txt
