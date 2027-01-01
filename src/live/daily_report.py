"""Daily trading summary aggregator & Discord / Markdown formatter.

Summarizes a Beijing-time (UTC+8) trading day across all monitored symbols & timeframes:
  - Total opened & closed trades, win rate, net R, net USD PnL, avg directional price move %
  - Overall actual payoff ratio (Avg Win R / |Avg Loss R|), profit factor, avg planned R:R
  - Per-timeframe breakdown (4H+1D, 1H+4H, 15M+1H)
  - Per-symbol breakdown (opened/closed counts, W/L, WR%, net R, payoff ratio, planned R:R)
  - Live snapshot of currently OPEN positions and PENDING limit orders
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.live.state_tracker import COLOR_BOARD, COLOR_LONG, COLOR_SHORT, _chunk_lines_to_fields, _dir_pct, _fmt_px

TF_ORDER = ("4H+1D", "1H+4H", "15M+1H")
TF_ICONS = {
    "4H+1D": "🟦 4H+1D (A++狙击)",
    "1H+4H": "🟨 1H+4H (主力日内)",
    "15M+1H": "🟪 15M+1H (山寨短线)",
}


def _to_utc_ts(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _fmt_ratio(val: Optional[float], has_wins: bool = False) -> str:
    if val is None:
        return "∞" if has_wins else "—"
    return f"{val:.2f}"


def resolve_report_window(
    date_arg: str = "auto",
    now_utc: Optional[datetime] = None,
    tz_offset_hours: int = 8,
) -> Tuple[str, pd.Timestamp, pd.Timestamp, str]:
    """Return `(date_label, start_utc, end_utc, window_desc)` for the target UTC+8 day."""
    ref_utc = now_utc or datetime.now(timezone.utc)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    local_tz = timezone(timedelta(hours=tz_offset_hours))
    now_local = ref_utc.astimezone(local_tz)
    tz_label = f"UTC{tz_offset_hours:+d}" if tz_offset_hours else "UTC"

    arg = str(date_arg or "auto").strip().lower()
    if arg == "auto":
        if now_local.hour == 0:
            target_date = (now_local - timedelta(days=1)).date()
            start_local = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=local_tz)
            end_local = start_local + timedelta(days=1)
            desc = f"{target_date.isoformat()} 00:00 ~ 24:00 ({tz_label})"
        else:
            target_date = now_local.date()
            start_local = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=local_tz)
            end_local = now_local
            desc = f"{target_date.isoformat()} 00:00 ~ {now_local.strftime('%H:%M')} ({tz_label})"
    elif arg == "yesterday":
        target_date = (now_local - timedelta(days=1)).date()
        start_local = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=local_tz)
        end_local = start_local + timedelta(days=1)
        desc = f"{target_date.isoformat()} 00:00 ~ 24:00 ({tz_label})"
    elif arg == "today":
        target_date = now_local.date()
        start_local = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=local_tz)
        end_local = now_local
        desc = f"{target_date.isoformat()} 00:00 ~ {now_local.strftime('%H:%M')} ({tz_label})"
    else:
        target_date = datetime.strptime(arg, "%Y-%m-%d").date()
        start_local = datetime(target_date.year, target_date.month, target_date.day, 0, 0, tzinfo=local_tz)
        end_local = start_local + timedelta(days=1)
        desc = f"{target_date.isoformat()} 00:00 ~ 24:00 ({tz_label})"

    return (
        target_date.isoformat(),
        pd.Timestamp(start_local.astimezone(timezone.utc)),
        pd.Timestamp(end_local.astimezone(timezone.utc)),
        desc,
    )


def _compute_group_metrics(opened: List[Dict[str, Any]], closed: List[Dict[str, Any]]) -> Dict[str, Any]:
    wins = [t for t in closed if float(t.get("net_pnl", 0.0)) > 0]
    losses = [t for t in closed if float(t.get("net_pnl", 0.0)) <= 0]

    closed_cnt = len(closed)
    win_cnt = len(wins)
    loss_cnt = len(losses)
    wr = (win_cnt / closed_cnt * 100.0) if closed_cnt else 0.0

    total_r = sum(float(t.get("r_multiple", 0.0)) for t in closed)
    total_pnl = sum(float(t.get("net_pnl", 0.0)) for t in closed)

    avg_win_r = float(np.mean([float(t.get("r_multiple", 0.0)) for t in wins])) if wins else 0.0
    avg_loss_r = float(np.mean([float(t.get("r_multiple", 0.0)) for t in losses])) if losses else 0.0
    if wins and losses and abs(avg_loss_r) > 1e-12:
        payoff_ratio: Optional[float] = avg_win_r / abs(avg_loss_r)
    else:
        payoff_ratio = None

    gross_win_usd = sum(float(t.get("net_pnl", 0.0)) for t in wins)
    gross_loss_usd = sum(float(t.get("net_pnl", 0.0)) for t in losses)
    if gross_loss_usd < -1e-12:
        profit_factor: Optional[float] = gross_win_usd / abs(gross_loss_usd)
    else:
        profit_factor = None

    rr_src = opened if opened else closed
    avg_planned_rr = float(np.mean([float(t.get("planned_rr", 0.0)) for t in rr_src if float(t.get("planned_rr", 0.0)) > 0])) if any(float(t.get("planned_rr", 0.0)) > 0 for t in rr_src) else 0.0

    move_pcts = [
        _dir_pct(float(t["exit_price"]), float(t["entry_price"]), int(t["direction"]))
        for t in closed
        if "entry_price" in t and "exit_price" in t and float(t["entry_price"]) != 0
    ]
    avg_move_pct = float(np.mean(move_pcts)) if move_pcts else 0.0

    return {
        "opened": len(opened),
        "closed": closed_cnt,
        "wins": win_cnt,
        "losses": loss_cnt,
        "win_rate_pct": round(wr, 1),
        "net_r": round(total_r, 2),
        "net_pnl": round(total_pnl, 2),
        "avg_win_r": round(avg_win_r, 2),
        "avg_loss_r": round(avg_loss_r, 2),
        "payoff_ratio": round(payoff_ratio, 2) if payoff_ratio is not None else None,
        "profit_factor": round(profit_factor, 2) if profit_factor is not None else None,
        "avg_planned_rr": round(avg_planned_rr, 2),
        "avg_move_pct": round(avg_move_pct, 2),
    }


def aggregate_daily_stats(
    trades: List[Dict[str, Any]],
    symbols: List[str],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    active_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate overall, per-timeframe, and per-symbol daily trading statistics."""
    s_ts = _to_utc_ts(start_utc)
    e_ts = _to_utc_ts(end_utc)

    opened_all: List[Dict[str, Any]] = []
    closed_all: List[Dict[str, Any]] = []

    for tr in trades:
        ent = _to_utc_ts(tr["entry_time"])
        ext = _to_utc_ts(tr["exit_time"])
        if s_ts <= ent < e_ts:
            opened_all.append(tr)
        if s_ts <= ext < e_ts:
            closed_all.append(tr)

    overall = _compute_group_metrics(opened_all, closed_all)

    # Per-timeframe stats
    tf_stats: Dict[str, Dict[str, Any]] = {}
    for tf in TF_ORDER:
        op_tf = [t for t in opened_all if t.get("tf") == tf]
        cl_tf = [t for t in closed_all if t.get("tf") == tf]
        tf_stats[tf] = _compute_group_metrics(op_tf, cl_tf)

    # Per-symbol stats across ALL configured symbols
    per_symbol: List[Dict[str, Any]] = []
    for sym in symbols:
        op_s = [t for t in opened_all if t.get("symbol") == sym]
        cl_s = [t for t in closed_all if t.get("symbol") == sym]
        m = _compute_group_metrics(op_s, cl_s)
        m["symbol"] = sym
        per_symbol.append(m)

    active_symbols = [x for x in per_symbol if x["opened"] > 0 or x["closed"] > 0]
    active_symbols.sort(key=lambda x: (-(x["opened"] + x["closed"]), -x["net_r"], x["symbol"]))
    quiet_symbols = [x["symbol"] for x in per_symbol if x["opened"] == 0 and x["closed"] == 0]

    best_trade = max(closed_all, key=lambda t: float(t.get("r_multiple", 0.0))) if closed_all else None
    worst_trade = min(closed_all, key=lambda t: float(t.get("r_multiple", 0.0))) if closed_all else None

    open_now = 0
    pending_now = 0
    if active_state:
        for val in active_state.get("entries", {}).values():
            if val.get("position"):
                open_now += 1
            elif val.get("pending"):
                pending_now += 1

    return {
        "symbols_total": len(symbols),
        "opened_count": overall["opened"],
        "closed_count": overall["closed"],
        "wins": overall["wins"],
        "losses": overall["losses"],
        "win_rate_pct": overall["win_rate_pct"],
        "total_r": overall["net_r"],
        "total_pnl": overall["net_pnl"],
        "avg_win_r": overall["avg_win_r"],
        "avg_loss_r": overall["avg_loss_r"],
        "payoff_ratio": overall["payoff_ratio"],
        "profit_factor": overall["profit_factor"],
        "avg_planned_rr": overall["avg_planned_rr"],
        "avg_move_pct": overall["avg_move_pct"],
        "tf_stats": tf_stats,
        "per_symbol": per_symbol,
        "active_symbols": active_symbols,
        "quiet_symbols": quiet_symbols,
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "open_now_count": open_now,
        "pending_now_count": pending_now,
    }


def _fmt_trade_brief(t: Dict[str, Any]) -> str:
    d = int(t.get("direction", 1))
    d_ico = "▲ LONG" if d > 0 else "▼ SHORT"
    mv = _dir_pct(float(t["exit_price"]), float(t["entry_price"]), d) if float(t.get("entry_price", 0)) else 0.0
    return (
        f"**{t['symbol']}** `[{t.get('tf', '')}]` {d_ico} | "
        f"`{float(t['r_multiple']):+.2f}R` (`{mv:+.2f}%`, `${float(t['net_pnl']):+.1f}`) · {t.get('exit_reason', '')}"
    )


def build_daily_summary_embeds(
    stats: Dict[str, Any],
    date_label: str,
    window_desc: str,
    pages_url: str = "",
) -> List[Dict[str, Any]]:
    """Build polished Discord Rich Embeds for the daily summary report."""
    tot_r = float(stats["total_r"])
    color = COLOR_LONG if tot_r > 0 else (COLOR_SHORT if tot_r < 0 else COLOR_BOARD)
    payoff_str = _fmt_ratio(stats["payoff_ratio"], has_wins=stats["wins"] > 0)
    pf_str = _fmt_ratio(stats["profit_factor"], has_wins=stats["wins"] > 0)

    overview_fields: List[Dict[str, Any]] = [
        {
            "name": "开单与平仓",
            "value": f"开单 **`{stats['opened_count']}`** · 平仓 **`{stats['closed_count']}`**\n当前持仓 `{stats['open_now_count']}` / 挂单 `{stats['pending_now_count']}`",
            "inline": True,
        },
        {
            "name": "胜率 (WR)",
            "value": f"**`{stats['win_rate_pct']:.1f}%`**\n`{stats['wins']}胜 / {stats['losses']}负`",
            "inline": True,
        },
        {
            "name": "当日净收益",
            "value": f"**`{tot_r:+.2f}R`** (`${stats['total_pnl']:+.1f}`)\n均价差 `{stats['avg_move_pct']:+.2f}%`",
            "inline": True,
        },
        {
            "name": "整体盈亏比",
            "value": f"实际盈亏比 **`{payoff_str}`**\n盈利因子 PF **`{pf_str}`** · 计划均 R:R `{stats['avg_planned_rr']:.2f}R`",
            "inline": False,
        },
    ]

    tf_lines: List[str] = []
    for tf in TF_ORDER:
        tm = stats["tf_stats"].get(tf, {})
        tf_payoff = _fmt_ratio(tm.get("payoff_ratio"), has_wins=tm.get("wins", 0) > 0)
        tf_lines.append(
            f"{TF_ICONS.get(tf, tf)} | 开单 `{tm.get('opened', 0)}` · 平仓 `{tm.get('closed', 0)}` "
            f"(`{tm.get('wins', 0)}W/{tm.get('losses', 0)}L`, WR `{tm.get('win_rate_pct', 0.0):.1f}%`) | "
            f"`{tm.get('net_r', 0.0):+.2f}R` | 盈亏比 `{tf_payoff}`"
        )
    overview_fields.append({"name": "按周期统计", "value": "\n".join(tf_lines), "inline": False})

    bw_lines: List[str] = []
    if stats.get("best_trade"):
        bw_lines.append(f"🏆 最佳: {_fmt_trade_brief(stats['best_trade'])}")
    if stats.get("worst_trade") and stats["closed_count"] > 1:
        bw_lines.append(f"⚠️ 最差: {_fmt_trade_brief(stats['worst_trade'])}")
    if bw_lines:
        overview_fields.append({"name": "当日最佳 / 最差交易", "value": "\n".join(bw_lines), "inline": False})

    desc = f"统计窗口: `{window_desc}` · 覆盖 `{stats['symbols_total']}` 币种 · 50x 逐仓"
    if pages_url:
        desc += f"\n📈 **[点击打开实时交互 TradingView 图表]({pages_url})**"

    embeds: List[Dict[str, Any]] = [
        {
            "title": f"📅 每日交易复盘总览 · {date_label}",
            "description": desc,
            "color": color,
            "fields": overview_fields[:25],
            "footer": {"text": "已扣除双边手续费与滑点 · Payoff = 平均盈利R / |平均亏损R|"},
        }
    ]

    # Embed 2: Per-symbol breakdown
    active_syms = stats.get("active_symbols", [])
    quiet_syms = stats.get("quiet_symbols", [])
    sym_fields: List[Dict[str, Any]] = []
    if active_syms:
        lines: List[str] = []
        for s in active_syms:
            s_pay = _fmt_ratio(s.get("payoff_ratio"), has_wins=s.get("wins", 0) > 0)
            ico = "🟢" if s["net_r"] > 0 else ("🔴" if s["net_r"] < 0 else "⚪")
            lines.append(
                f"{ico} **{s['symbol']}** | 开 `{s['opened']}` 平 `{s['closed']}` (`{s['wins']}W/{s['losses']}L`, WR `{s['win_rate_pct']:.0f}%`) "
                f"| **`{s['net_r']:+.2f}R`** (`${s['net_pnl']:+.1f}`) | 盈亏比 `{s_pay}` · 计划 `{s['avg_planned_rr']:.2f}R` · 均差 `{s['avg_move_pct']:+.2f}%`"
            )
        sym_fields.extend(_chunk_lines_to_fields("活跃交易对明细", lines))
    else:
        sym_fields.append({"name": "活跃交易对明细", "value": "当日无开单或平仓记录。", "inline": False})

    if quiet_syms:
        short_quiet = ", ".join(s.replace("USDT", "") for s in quiet_syms)
        sym_fields.append({"name": f"当日无开单币种 ({len(quiet_syms)})", "value": f"`{short_quiet}`", "inline": False})

    embeds.append(
        {
            "title": f"📊 各交易对开单明细 ({len(active_syms)}/{stats['symbols_total']} 币有开单)",
            "color": COLOR_BOARD,
            "fields": sym_fields[:25],
            "footer": {"text": f"{date_label} · 统计口径: 当日 UTC+8"},
        }
    )
    return embeds


def format_daily_markdown(stats: Dict[str, Any], date_label: str, window_desc: str) -> str:
    """Format daily summary as GitHub-flavored Markdown (console & $GITHUB_STEP_SUMMARY)."""
    payoff_str = _fmt_ratio(stats["payoff_ratio"], has_wins=stats["wins"] > 0)
    pf_str = _fmt_ratio(stats["profit_factor"], has_wins=stats["wins"] > 0)

    lines = [
        f"## 📅 每日交易复盘 · {date_label}",
        f"- 统计窗口: `{window_desc}`",
        f"- 当日开单: **{stats['opened_count']}** | 当日平仓: **{stats['closed_count']}** | 胜率: **{stats['win_rate_pct']:.1f}%** ({stats['wins']}W/{stats['losses']}L)",
        f"- 当日净收益: **{stats['total_r']:+.2f}R** (`${stats['total_pnl']:+.2f}`) | 均价差: **{stats['avg_move_pct']:+.2f}%**",
        f"- 整体盈亏比 (Payoff): **{payoff_str}** | 盈利因子 (PF): **{pf_str}** | 计划均 R:R: **{stats['avg_planned_rr']:.2f}R**",
        f"- 当前实时状态: 持仓 **{stats['open_now_count']}** | 挂单 **{stats['pending_now_count']}**",
        "",
        "### 按周期统计",
        "| 周期 | 开单 | 平仓 | 胜/负 | 胜率 | 净 R | 净盈亏($) | 盈亏比 | PF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tf in TF_ORDER:
        tm = stats["tf_stats"].get(tf, {})
        lines.append(
            f"| {tf} | {tm.get('opened', 0)} | {tm.get('closed', 0)} | {tm.get('wins', 0)}/{tm.get('losses', 0)} "
            f"| {tm.get('win_rate_pct', 0.0):.1f}% | {tm.get('net_r', 0.0):+.2f}R | ${tm.get('net_pnl', 0.0):+.2f} "
            f"| {_fmt_ratio(tm.get('payoff_ratio'), tm.get('wins', 0) > 0)} | {_fmt_ratio(tm.get('profit_factor'), tm.get('wins', 0) > 0)} |"
        )

    lines.extend([
        "",
        f"### 各交易对明细 ({len(stats['active_symbols'])}/{stats['symbols_total']} 币有开单)",
        "| 交易对 | 开单 | 平仓 | 胜/负 | 胜率 | 净 R | 净盈亏($) | 盈亏比 | 计划R:R | 均价差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in stats["active_symbols"]:
        lines.append(
            f"| {s['symbol']} | {s['opened']} | {s['closed']} | {s['wins']}/{s['losses']} "
            f"| {s['win_rate_pct']:.1f}% | {s['net_r']:+.2f}R | ${s['net_pnl']:+.2f} "
            f"| {_fmt_ratio(s.get('payoff_ratio'), s.get('wins', 0) > 0)} | {s['avg_planned_rr']:.2f}R | {s['avg_move_pct']:+.2f}% |"
        )
    if not stats["active_symbols"]:
        lines.append("| (无开单) | 0 | 0 | 0/0 | 0.0% | +0.00R | $0.00 | — | 0.00R | +0.00% |")

    if stats["quiet_symbols"]:
        lines.append("")
        lines.append(f"今日无开单币种 ({len(stats['quiet_symbols'])}): `{'`, `'.join(stats['quiet_symbols'])}`")

    return "\n".join(lines)
