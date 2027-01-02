"""TradingView-style Interactive HTML & High-Res Static PNG Signal Chart Generator.

Features:
  - TradingView Dark Theme (#131722)
  - Long Entry   : Bright green upward triangle (▲) + period label
  - Short Entry  : Bright red downward triangle (▼) + period label
  - Winning Exit : Bright green '+' marker (+X.XR)
  - Losing Exit  : Bright red '−' marker (-X.XR)
  - HTF Overlays : On lower timeframes (15M / 1H), clearly displays higher-TF markers:
      * [1H] (1H+4H 主力日内) in Amber/Gold (#f59e0b)
      * [4H] (4H+1D A++狙击) in Bright Cyan (#22d3ee) with vertical guide line
  - Per-Row TF Bar: Every timeframe (4H+1D, 1H+4H, 15M+1H) occupies its own dedicated row.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HTF_HIERARCHY = {
    "15M+1H": ["4H+1D", "1H+4H"],
    "1H+4H": ["4H+1D"],
    "4H+1D": [],
}

TF_SHORT = {
    "15M+1H": "15M",
    "1H+4H": "1H",
    "4H+1D": "4H",
}

TF_COLOR = {
    "4H+1D": "#22d3ee",  # Bright cyan for A++ sniper 4H+1D
    "1H+4H": "#f59e0b",  # Amber/gold for 1H+4H intraday
    "15M+1H": "#c084fc", # Purple for 15M+1H altcoin scalp
}


def _dir_pct(target_px: float, entry_px: float, direction: int) -> float:
    return ((target_px - entry_px) * direction / max(abs(entry_px), 1e-12)) * 100.0


def attach_htf_overlays(html_payload: Dict[str, Any]) -> None:
    """In-place map higher-timeframe closed trades & pending setups onto lower-TF candle indices."""
    for sym, s_obj in html_payload.get("symbols", {}).items():
        tfs = s_obj.get("timeframes", {})
        for tf_label, tf_data in tfs.items():
            higher_list = HTF_HIERARCHY.get(tf_label, [])
            candles = tf_data.get("candles", [])
            if not candles or not higher_list:
                tf_data["htf_overlays"] = []
                tf_data["htf_pending"] = []
                continue

            c_times = [c[0] for c in candles]  # sorted 'YYYY-MM-DD HH:MM' strings
            t_min, t_max = c_times[0], c_times[-1]

            def _map_idx(ts_str: str) -> int:
                s = str(ts_str)[:16]
                pos = bisect.bisect_left(c_times, s)
                return min(max(pos, 0), len(c_times) - 1)

            overlays: List[Dict[str, Any]] = []
            h_pending: List[Dict[str, Any]] = []

            for h_tf in higher_list:
                h_data = tfs.get(h_tf)
                if not h_data:
                    continue
                h_short = TF_SHORT.get(h_tf, h_tf)
                h_role = h_data.get("desc", h_tf)
                for tr in h_data.get("trades", []):
                    if tr["xt"] < t_min or tr["et"] > t_max:
                        continue
                    ov = dict(tr)
                    ov["tf"] = h_tf
                    ov["tf_short"] = h_short
                    ov["role"] = h_role
                    ov["ei"] = _map_idx(tr["et"])
                    ov["xi"] = _map_idx(tr["xt"])
                    overlays.append(ov)
                for p in h_data.get("pending", []):
                    hp = dict(p)
                    hp["tf"] = h_tf
                    hp["tf_short"] = h_short
                    hp["role"] = h_role
                    h_pending.append(hp)

            tf_data["htf_overlays"] = overlays
            tf_data["htf_pending"] = h_pending


def render_static_tv_png(
    symbol: str,
    df_bars: pd.DataFrame,
    trades: List[Dict[str, Any]],
    pending_signals: List[Dict[str, Any]],
    levels: Dict[str, Any],
    out_path: Path,
    lookback_bars: int = 360,
    tf_label: str = "1H+4H",
    tf_desc: str = "",
    htf_overlays: Optional[List[Dict[str, Any]]] = None,
    htf_pending: Optional[List[Dict[str, Any]]] = None,
    tf_status_lines: Optional[List[str]] = None,
) -> None:
    sub = df_bars.iloc[-lookback_bars:].reset_index(drop=True)
    if sub.empty:
        return

    n = len(sub)
    t_min = sub["datetime"].iloc[0]
    t_max = sub["datetime"].iloc[-1]
    dt_to_idx = {ts: i for i, ts in enumerate(sub["datetime"])}

    def _find_idx(ts_val: pd.Timestamp) -> int:
        if ts_val.tzinfo is None:
            ts_val = ts_val.tz_localize("UTC")
        if ts_val in dt_to_idx:
            return dt_to_idx[ts_val]
        pos = int(sub["datetime"].searchsorted(ts_val, side="left"))
        return min(max(pos, 0), n - 1)

    fig = plt.figure(figsize=(16.5, 9.4), facecolor="#131722")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.3, 1.0], hspace=0.05)
    ax = fig.add_subplot(gs[0], facecolor="#131722")
    ax_v = fig.add_subplot(gs[1], facecolor="#131722", sharex=ax)

    op = sub["open"].to_numpy(dtype=np.float64)
    hi = sub["high"].to_numpy(dtype=np.float64)
    lo = sub["low"].to_numpy(dtype=np.float64)
    cl = sub["close"].to_numpy(dtype=np.float64)
    vol = sub["volume"].to_numpy(dtype=np.float64)
    xs = np.arange(n)

    up = cl >= op
    colors = np.where(up, "#26a69a", "#ef5350")
    ax.vlines(xs, lo, hi, color=colors, linewidth=0.9, zorder=2)
    body_lo = np.minimum(op, cl)
    body_h = np.maximum(np.abs(cl - op), max(hi.max() - lo.min(), 1e-9) * 0.0008)
    for i in range(n):
        ax.add_patch(
            mpatches.Rectangle(
                (i - 0.34, body_lo[i]),
                0.68,
                body_h[i],
                facecolor=colors[i],
                edgecolor=colors[i],
                linewidth=0.5,
                zorder=3,
            )
        )

    ax_v.bar(xs, vol, width=0.68, color=colors, alpha=0.45)

    for lvl_key, lbl, col in [
        ("pdh", "PDH", "#f59e0b"),
        ("pdl", "PDL", "#f59e0b"),
        ("asia_hi", "Asia H", "#38bdf8"),
        ("asia_lo", "Asia L", "#38bdf8"),
    ]:
        val = levels.get(lvl_key)
        if val is not None and not np.isnan(val):
            ax.axhline(val, color=col, ls=":", lw=1.0, alpha=0.65, zorder=1)
            px_s = f"{val:,.4f}" if val < 10 else f"{val:,.1f}"
            ax.text(n + 1.0, val, f"{lbl} {px_s}", color=col, fontsize=7.5, va="center", fontweight="bold")

    y_span = max(hi.max() - lo.min(), 1e-9)
    pad_px = y_span * 0.025
    cur_short = TF_SHORT.get(tf_label, tf_label)

    # Current TF trades
    win_cnt, loss_cnt, sum_r = 0, 0, 0.0
    for tr in trades:
        ent_dt = pd.Timestamp(tr["entry_time"])
        ex_dt = pd.Timestamp(tr["exit_time"])
        if ex_dt < t_min or ent_dt > t_max:
            continue
        i_ent = _find_idx(ent_dt)
        i_ex = max(_find_idx(ex_dt), i_ent)
        d = int(tr["direction"])
        e_px = float(tr["entry_price"])
        sl_px = float(tr["stop_price"])
        tp2_px = float(tr.get("tp2_price", float("nan")))
        if np.isnan(tp2_px):
            tp2_px = e_px + d * 2.0 * abs(e_px - sl_px)
        ex_px = float(tr["exit_price"])
        net_r = float(tr["r_multiple"])
        is_win = float(tr["net_pnl"]) > 0
        if is_win:
            win_cnt += 1
        else:
            loss_cnt += 1
        sum_r += net_r

        w = max(i_ex - i_ent, 2)
        ax.add_patch(mpatches.Rectangle((i_ent, min(e_px, sl_px)), w, abs(e_px - sl_px), facecolor="#ef5350", alpha=0.14, edgecolor="#ef5350", linewidth=0.5, zorder=1))
        ax.add_patch(mpatches.Rectangle((i_ent, min(e_px, tp2_px)), w, abs(tp2_px - e_px), facecolor="#26a69a", alpha=0.14, edgecolor="#26a69a", linewidth=0.5, zorder=1))
        line_col = "#00e676" if is_win else "#ff5252"
        ax.plot([i_ent, i_ex], [e_px, ex_px], color=line_col, ls="--", lw=0.9, alpha=0.75, zorder=4)

        if d > 0:
            ax.scatter([i_ent], [lo[i_ent] - pad_px], marker="^", s=95, color="#00e676", edgecolor="#0f172a", linewidth=0.7, zorder=6)
            ax.text(i_ent, lo[i_ent] - pad_px * 1.9, cur_short, color="#69f0ae", fontsize=6.5, ha="center", va="top", fontweight="bold", zorder=6)
        else:
            ax.scatter([i_ent], [hi[i_ent] + pad_px], marker="v", s=95, color="#ff5252", edgecolor="#0f172a", linewidth=0.7, zorder=6)
            ax.text(i_ent, hi[i_ent] + pad_px * 1.9, cur_short, color="#ff8a80", fontsize=6.5, ha="center", va="bottom", fontweight="bold", zorder=6)

        ex_y = hi[i_ex] + pad_px if is_win else lo[i_ex] - pad_px
        move_pct = _dir_pct(ex_px, e_px, d)
        if is_win:
            ax.text(i_ex, ex_y, "+", color="#00e676", fontsize=16, fontweight="bold", ha="center", va="center", zorder=7)
            ax.text(i_ex, ex_y + pad_px * 0.9, f"{net_r:+.1f}R\n{move_pct:+.2f}%", color="#69f0ae", fontsize=6.6, fontweight="bold", ha="center", va="bottom", linespacing=1.15, zorder=7)
        else:
            ax.text(i_ex, ex_y, "−", color="#ff5252", fontsize=18, fontweight="bold", ha="center", va="center", zorder=7)
            ax.text(i_ex, ex_y - pad_px * 0.9, f"{net_r:+.1f}R\n{move_pct:+.2f}%", color="#ff8a80", fontsize=6.6, fontweight="bold", ha="center", va="top", linespacing=1.15, zorder=7)

    # Higher-Timeframe Overlays ([1H] amber, [4H] cyan)
    for ov in (htf_overlays or []):
        ent_dt = pd.Timestamp(ov["et"])
        ex_dt = pd.Timestamp(ov["xt"])
        if ent_dt.tzinfo is None:
            ent_dt = ent_dt.tz_localize("UTC")
        if ex_dt.tzinfo is None:
            ex_dt = ex_dt.tz_localize("UTC")
        if ex_dt < t_min or ent_dt > t_max:
            continue
        i_ent = _find_idx(ent_dt)
        i_ex = max(_find_idx(ex_dt), i_ent)
        h_tf = str(ov.get("tf", ""))
        h_short = str(ov.get("tf_short", TF_SHORT.get(h_tf, h_tf)))
        h_col = TF_COLOR.get(h_tf, "#22d3ee")
        d = int(ov["dir"])
        e_px = float(ov["entry"])
        ex_px = float(ov["exit"])
        is_win = float(ov["pnl"]) > 0
        net_r = float(ov["r"])

        if h_tf == "4H+1D":
            ax.axvline(i_ent, color=h_col, ls=":", lw=0.85, alpha=0.45, zorder=1)
        ax.plot([i_ent, i_ex], [e_px, ex_px], color=h_col, ls="-.", lw=1.15, alpha=0.75, zorder=5)

        m_pad = pad_px * (3.1 if h_tf == "4H+1D" else 2.4)
        mk_sz = 190 if h_tf == "4H+1D" else 145
        if d > 0:
            ax.scatter([i_ent], [lo[i_ent] - m_pad], marker="^", s=mk_sz, color="#00e676", edgecolor=h_col, linewidth=2.0, zorder=8)
            ax.text(i_ent, lo[i_ent] - m_pad - pad_px * 1.1, f"[{h_short}]", color="#0f172a", fontsize=7.0, fontweight="bold", ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=h_col, edgecolor="none", alpha=0.95), zorder=9)
        else:
            ax.scatter([i_ent], [hi[i_ent] + m_pad], marker="v", s=mk_sz, color="#ff5252", edgecolor=h_col, linewidth=2.0, zorder=8)
            ax.text(i_ent, hi[i_ent] + m_pad + pad_px * 1.1, f"[{h_short}]", color="#0f172a", fontsize=7.0, fontweight="bold", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=h_col, edgecolor="none", alpha=0.95), zorder=9)

        ex_y = hi[i_ex] + m_pad if is_win else lo[i_ex] - m_pad
        ov_pct = float(ov.get("pct", _dir_pct(ex_px, e_px, d)))
        ex_lbl = f"{'+' if is_win else '−'}{h_short} {net_r:+.1f}R ({ov_pct:+.2f}%)"
        ax.text(i_ex, ex_y, ex_lbl, color=h_col, fontsize=7.0, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#131722", edgecolor=h_col, linewidth=0.9, alpha=0.92), zorder=9)

    # Pending setups (current TF + overlaid HTF)
    all_pend = [(cur_short, "#fde047", ps) for ps in pending_signals]
    for hp in (htf_pending or []):
        h_tf = str(hp.get("tf", ""))
        all_pend.append((str(hp.get("tf_short", h_tf)), TF_COLOR.get(h_tf, "#22d3ee"), hp))

    used_label_ys: List[float] = []
    min_label_gap = y_span * 0.062
    for p_lbl, p_col, ps in all_pend:
        d = int(ps["dir"])
        ep = float(ps.get("entry_price", ps.get("entry", 0)))
        sp = float(ps.get("stop_price", ps.get("sl", 0)))
        tp = float(ps.get("tp2_price", ps.get("tp2", 0)))
        rr = float(ps.get("planned_rr", ps.get("rr", 2.0)))
        sl_pct = float(ps.get("sl_pct", _dir_pct(sp, ep, d)))
        tp_pct = float(ps.get("tp_pct", _dir_pct(tp, ep, d)))
        i_s = max(n - 6, 0)
        ax.add_patch(mpatches.Rectangle((i_s, min(ep, sp)), 10, abs(ep - sp), facecolor="#ef5350", alpha=0.16, edgecolor=p_col, ls="--", lw=0.8, zorder=5))
        ax.add_patch(mpatches.Rectangle((i_s, min(ep, tp)), 10, abs(tp - ep), facecolor="#26a69a", alpha=0.16, edgecolor=p_col, ls="--", lw=0.8, zorder=5))
        ax.plot([i_s, i_s + 10], [ep, ep], color=p_col, lw=1.3, zorder=6)
        ep_s = f"{ep:,.4f}" if ep < 10 else f"{ep:,.1f}"
        lbl_y = ep
        for prev_y in used_label_ys:
            if abs(lbl_y - prev_y) < min_label_gap:
                lbl_y = prev_y + (min_label_gap if lbl_y >= prev_y else -min_label_gap)
        used_label_ys.append(lbl_y)
        ax.text(
            i_s + 10.5, lbl_y,
            f"LIVE [{p_lbl}] {'LONG' if d > 0 else 'SHORT'} {ep_s}\n{rr:.1f}R | SL {sl_pct:+.2f}% TP {tp_pct:+.2f}%",
            color=p_col, fontsize=6.6, fontweight="bold", va="center", linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#131722", edgecolor=p_col, linewidth=0.8, alpha=0.92),
            zorder=10,
        )

    step = max(n // 10, 1)
    ticks = list(range(0, n, step))
    ax_v.set_xticks(ticks)
    ax_v.set_xticklabels([sub["datetime"].iloc[i].strftime("%m-%d %H:%M") for i in ticks], color="#94a3b8", fontsize=8.5)
    plt.setp(ax.get_xticklabels(), visible=False)
    for a in (ax, ax_v):
        a.grid(True, color="#2a2e39", linewidth=0.6, alpha=0.7)
        a.tick_params(colors="#94a3b8", labelsize=8.5)
        for sp in ("top", "left"):
            a.spines[sp].set_visible(False)
        for sp in ("bottom", "right"):
            a.spines[sp].set_color("#2a2e39")
        a.yaxis.tick_right()
        a.yaxis.set_label_position("right")

    ax.set_xlim(-2, n + 36)
    ax.set_ylim(lo.min() - y_span * 0.17, hi.max() + y_span * 0.19)
    ax_v.set_ylabel("Vol", color="#787b86", fontsize=8.5)

    phase_str = f"HTF {levels.get('dow', 'RNG')} | {levels.get('wave_phase', 'NONE')}"
    tot = win_cnt + loss_cnt
    wr = (win_cnt / tot * 100.0) if tot else 0.0
    role_en = {"A++狙击": "A++ Sniper", "主力日内": "Intraday", "山寨短线": "Alt Scalp"}.get(tf_desc, tf_desc)
    title = f"{symbol} · {tf_label} ({role_en})  |  Trades: {tot} ({win_cnt}W/{loss_cnt}L, WR {wr:.1f}%, {sum_r:+.1f}R)  |  {phase_str}"
    if tf_status_lines:
        title += "\n" + "\n".join(tf_status_lines)
    ax.set_title(title, color="#e2e8f0", fontsize=10.5, fontweight="bold", loc="left", pad=10, linespacing=1.35)

    legend_handles = [
        plt.Line2D([0], [0], marker="^", color="w", label=f"Long ({cur_short})", markerfacecolor="#00e676", markeredgecolor="#0f172a", markersize=9, linestyle="None"),
        plt.Line2D([0], [0], marker="v", color="w", label=f"Short ({cur_short})", markerfacecolor="#ff5252", markeredgecolor="#0f172a", markersize=9, linestyle="None"),
        plt.Line2D([0], [0], marker="+", color="#00e676", label="Win (+)", markersize=11, markeredgewidth=2.2, linestyle="None"),
        plt.Line2D([0], [0], marker="_", color="#ff5252", label="Loss (−)", markersize=11, markeredgewidth=2.2, linestyle="None"),
        mpatches.Patch(facecolor="#22d3ee", edgecolor="#22d3ee", label="[4H] HTF 4H+1D"),
        mpatches.Patch(facecolor="#f59e0b", edgecolor="#f59e0b", label="[1H] Mid 1H+4H"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", facecolor="#1e222d", edgecolor="#363a45", labelcolor="#d1d4dc", fontsize=8.0, ncol=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#131722")
    plt.close(fig)


def build_interactive_tv_html(
    payload: Dict[str, Any],
    out_path: Path,
    split_data_dir: Optional[Path] = None,
) -> None:
    """Write a TradingView-dark interactive HTML chart.

    When `split_data_dir` is provided, writes one compact JSON file per symbol under
    `split_data_dir/<SYMBOL>.json` and embeds only a lightweight manifest + active
    positions/signals list in `out_path` for fast lazy-loaded GitHub Pages viewing.
    """
    attach_htf_overlays(payload)
    if split_data_dir is not None:
        split_data_dir.mkdir(parents=True, exist_ok=True)
        tf_rank = {"4H+1D": 0, "1H+4H": 1, "15M+1H": 2}
        active_items: List[Dict[str, Any]] = []
        manifest_symbols: Dict[str, Any] = {}
        for sym, s_obj in payload.get("symbols", {}).items():
            sym_path = split_data_dir / f"{sym}.json"
            sym_path.write_text(json.dumps(s_obj, separators=(",", ":")), encoding="utf-8")
            tf_meta: Dict[str, Any] = {}
            for tf_k, tf_v in s_obj.get("timeframes", {}).items():
                candles = tf_v.get("candles", [])
                fallback_last = candles[-1][4] if candles else None
                tf_meta[tf_k] = {
                    "desc": tf_v.get("desc", tf_k),
                    "trades_count": len(tf_v.get("trades", [])),
                }
                for p in tf_v.get("pending", []):
                    item = dict(p)
                    item["sym"] = sym
                    item["tf"] = tf_k
                    item["role"] = tf_v.get("desc", tf_k)
                    item["isOpen"] = (p.get("status") == "OPEN") or str(p.get("src", "")).startswith("OPEN:")
                    if item.get("last_px") is not None:
                        item["lastPx"] = item["last_px"]
                    else:
                        item["lastPx"] = fallback_last
                    item["tfOrder"] = tf_rank.get(tf_k, 9)
                    active_items.append(item)
            manifest_symbols[sym] = {
                "is_major": bool(s_obj.get("is_major", False)),
                "loaded": False,
                "timeframes": tf_meta,
            }
        active_items.sort(key=lambda x: (0 if x.get("isOpen") else 1, x.get("tfOrder", 9), x.get("sym", "")))
        embedded_payload: Dict[str, Any] = {
            "split_mode": True,
            "data_dir": split_data_dir.name,
            "updated_at_utc": payload.get("updated_at_utc", ""),
            "active_items": active_items,
            "symbols": manifest_symbols,
        }
        data_json = json.dumps(embedded_payload, separators=(",", ":"))
    else:
        embedded_payload = dict(payload)
        embedded_payload["split_mode"] = False
        data_json = json.dumps(embedded_payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<meta name="theme-color" content="#0e131d" />
<title>TradingView MTF Signal Chart — 13 Coins · 15M/1H/4H Dynamic SL/TP</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }}
  :root {{
    --bg-canvas: #0e131d;
    --bg-panel: #161b26;
    --bg-elev: #1e2536;
    --border: #262e40;
    --text: #d8dee9;
    --muted: #8b95a7;
    --accent: #38bdf8;
    --blue: #2962ff;
    --green: #00e676;
    --red: #ff5252;
    --amber: #f59e0b;
  }}
  html, body {{ height: 100%; height: 100dvh; background: var(--bg-canvas); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", Roboto, sans-serif; font-variant-numeric: tabular-nums; overflow: hidden; }}
  body {{ display: flex; flex-direction: column; }}
  /* Subtle custom scrollbars */
  ::-webkit-scrollbar {{ width: 5px; height: 5px; }}
  ::-webkit-scrollbar-track {{ background: transparent; }}
  ::-webkit-scrollbar-thumb {{ background: #2c3548; border-radius: 99px; }}
  ::-webkit-scrollbar-thumb:hover {{ background: #3b4760; }}

  /* Topbar */
  .topbar {{ display: flex; align-items: center; gap: 6px; padding: 7px 12px; background: var(--bg-panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; flex-shrink: 0; }}
  .tb-row {{ display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }}
  .brand {{ font-weight: 800; color: var(--accent); font-size: 13px; letter-spacing: 0.2px; margin-right: 4px; white-space: nowrap; display: inline-flex; align-items: center; gap: 5px; }}
  .brand-dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px rgba(0,230,118,0.65); }}
  .btn {{ background: var(--bg-elev); color: var(--text); border: 1px solid #303a4f; border-radius: 6px; padding: 4px 9px; font-size: 11.5px; cursor: pointer; white-space: nowrap; transition: background 0.14s, border-color 0.14s, color 0.14s; }}
  .btn:hover:not(:disabled) {{ background: #283247; border-color: #3f4d69; }}
  .btn.active {{ background: var(--blue); border-color: #4f7cff; color: #fff; font-weight: 600; box-shadow: 0 0 0 1px rgba(56,189,248,0.28); }}
  .btn.htf-on {{ background: #0e7490; border-color: #22d3ee; color: #ecfeff; font-weight: 600; }}
  .btn:disabled {{ opacity: 0.35; cursor: not-allowed; }}
  .sep {{ width: 1px; height: 18px; background: var(--border); margin: 0 2px; flex-shrink: 0; }}

  /* Timeframe panel */
  .tf-mob-summary {{ display: none; }}
  .tf-panel {{ display: flex; flex-direction: column; gap: 2px; background: #121722; border-bottom: 1px solid var(--border); padding: 4px 12px; flex-shrink: 0; }}
  .tf-row {{ display: flex; align-items: center; gap: 10px; padding: 3px 8px; border-radius: 6px; font-size: 11.5px; color: #94a3b8; cursor: pointer; border: 1px solid transparent; transition: background 0.12s; }}
  .tf-row:hover {{ background: #1d2433; }}
  .tf-row.row-active {{ background: #1a2436; border-color: rgba(56,189,248,0.55); color: #f1f5f9; }}
  .tf-row.row-disabled {{ opacity: 0.38; cursor: not-allowed; }}
  .tf-pill {{ display: inline-flex; align-items: center; justify-content: center; min-width: 44px; padding: 1px 7px; border-radius: 4px; font-weight: 700; font-size: 10.5px; letter-spacing: 0.2px; white-space: nowrap; }}
  .p-4h {{ background: rgba(8,51,68,0.9); color: #22d3ee; border: 1px solid #0891b2; }}
  .p-1h {{ background: rgba(69,26,3,0.9); color: #fbbf24; border: 1px solid #d97706; }}
  .p-15m {{ background: rgba(59,7,100,0.9); color: #d8b4fe; border: 1px solid #9333ea; }}
  .tf-role {{ min-width: 68px; font-weight: 600; }}
  .tf-htf {{ min-width: 155px; color: #cbd5e1; }}
  .tf-stat {{ min-width: 108px; }}
  .tf-live {{ color: #fde047; font-weight: 700; }}
  .legend {{ margin-left: auto; font-size: 11px; display: flex; gap: 10px; align-items: center; color: #94a3b8; }}
  .g {{ color: var(--green); font-weight: 700; }}
  .r {{ color: var(--red); font-weight: 700; }}
  .c {{ color: #22d3ee; font-weight: 700; }}
  .a {{ color: var(--amber); font-weight: 700; }}

  /* Main layout */
  .main {{ flex: 1; display: flex; min-height: 0; position: relative; }}
  .chart-wrap {{ flex: 1; position: relative; min-width: 0; min-height: 0; touch-action: none; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }}
  .hud {{ position: absolute; top: 8px; left: 10px; right: 72px; pointer-events: none; font-size: 11.5px; line-height: 1.5; background: rgba(14,19,29,0.86); backdrop-filter: blur(6px); padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border); display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px; width: fit-content; max-width: calc(100% - 76px); }}
  .mob-live-bar {{ display: none; }}
  .tooltip {{ position: absolute; display: none; pointer-events: none; background: rgba(22,27,38,0.97); backdrop-filter: blur(8px); border: 1px solid #3c4861; border-radius: 8px; padding: 10px 12px; font-size: 12px; line-height: 1.55; z-index: 30; min-width: 245px; max-width: calc(100vw - 24px); box-shadow: 0 12px 32px rgba(0,0,0,0.55); }}
  .tooltip.pinned {{ pointer-events: auto; border-color: var(--accent); }}
  .tip-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 4px; }}
  .tip-close {{ display: none; background: #263044; color: #cbd5e1; border: none; border-radius: 5px; width: 22px; height: 22px; font-size: 12px; cursor: pointer; align-items: center; justify-content: center; }}
  .tooltip.pinned .tip-close {{ display: inline-flex; }}
  .tip-jump {{ margin-top: 7px; width: 100%; background: #0e7490; color: #ecfeff; border: 1px solid #22d3ee; border-radius: 6px; padding: 5px 8px; font-size: 11.5px; font-weight: 600; cursor: pointer; }}

  /* Sidebar */
  .sidebar {{ width: 310px; background: var(--bg-panel); border-left: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }}
  .sb-head {{ padding: 9px 11px; font-size: 12px; font-weight: 700; border-bottom: 1px solid var(--border); color: #e2e8f0; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0; }}
  .sb-list {{ flex: 1; overflow-y: auto; -webkit-overflow-scrolling: touch; }}
  .t-item {{ padding: 8px 11px; border-bottom: 1px solid #202736; font-size: 11.5px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; gap: 8px; transition: background 0.12s; }}
  .t-item:hover {{ background: #1f2738; }}
  .t-sub {{ color: var(--muted); font-size: 10.5px; margin-top: 2px; }}

  /* Bottom dock (Desktop table + Mobile cards) */
  .bottom-dock {{ background: #121722; border-top: 1px solid var(--border); display: flex; flex-direction: column; flex-shrink: 0; }}
  .bd-head {{ display: flex; align-items: center; gap: 10px; padding: 6px 12px; background: var(--bg-panel); border-bottom: 1px solid var(--border); font-size: 12px; flex-shrink: 0; }}
  .bd-title {{ font-weight: 700; color: #e2e8f0; white-space: nowrap; }}
  .bd-counts {{ color: #94a3b8; font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .bd-actions {{ margin-left: auto; display: flex; gap: 4px; flex-shrink: 0; }}
  .bd-body {{ max-height: 170px; overflow: auto; -webkit-overflow-scrolling: touch; }}
  .bottom-dock.collapsed .bd-body {{ display: none; }}
  .bd-table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  .bd-table th {{ position: sticky; top: 0; background: #121722; color: var(--muted); font-weight: 600; text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  .bd-table td {{ padding: 6px 10px; border-bottom: 1px solid #1e2535; white-space: nowrap; }}
  .bd-row {{ cursor: pointer; transition: background 0.12s; }}
  .bd-row:hover {{ background: #1e2738; }}
  .bd-row.bd-current {{ background: #172536; box-shadow: inset 3px 0 0 var(--accent); }}
  .bd-cards {{ display: none; }}
  .bd-badge-open {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700; background: #064e3b; color: #34d399; border: 1px solid #10b981; }}
  .bd-badge-pend {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700; background: #422006; color: #fde047; border: 1px solid #ca8a04; }}
  .bd-empty {{ padding: 18px 12px; color: #64748b; font-size: 12px; text-align: center; }}

  /* Mobile bottom navigation bar */
  .mob-nav {{ display: none; }}

  /* ========= Mobile Responsive Layout (<= 900px) ========= */
  @media (max-width: 900px) {{
    .topbar {{ padding: 6px 8px; gap: 5px; flex-direction: column; align-items: stretch; }}
    .tb-row {{ flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; -webkit-overflow-scrolling: touch; padding-bottom: 1px; gap: 5px; }}
    .tb-row::-webkit-scrollbar {{ display: none; }}
    .brand {{ font-size: 12px; padding-right: 4px; }}
    .btn {{ padding: 5px 10px; font-size: 12px; min-height: 30px; border-radius: 7px; }}
    .sep {{ height: 16px; }}
    .legend {{ display: none; }}

    /* Collapsible compact TF summary bar on mobile */
    .tf-mob-summary {{ display: flex; align-items: center; gap: 8px; padding: 5px 10px; background: #121722; border-bottom: 1px solid var(--border); font-size: 11.5px; color: #cbd5e1; cursor: pointer; flex-shrink: 0; }}
    .tf-mob-summary .tf-mob-chev {{ margin-left: auto; color: var(--accent); font-size: 11px; font-weight: 600; white-space: nowrap; }}
    .tf-panel {{ display: none; padding: 5px 8px; gap: 4px; }}
    .tf-panel.mob-open {{ display: flex; }}
    .tf-row {{ flex-wrap: wrap; gap: 6px; padding: 7px 8px; font-size: 11.5px; background: #171d2a; }}
    .tf-htf, .tf-stat, .tf-role {{ min-width: 0; }}

    /* Tabbed mobile views */
    .main {{ flex: 1; min-height: 0; overflow: hidden; }}
    body[data-mob-tab="chart"] .chart-wrap {{ display: block; width: 100%; height: 100%; }}
    body[data-mob-tab="chart"] .sidebar {{ display: none; }}
    body[data-mob-tab="chart"] .bottom-dock {{ display: none; }}

    body[data-mob-tab="signals"] .chart-wrap {{ display: none; }}
    body[data-mob-tab="signals"] .sidebar {{ display: flex; width: 100%; height: 100%; border-left: none; }}
    body[data-mob-tab="signals"] .bottom-dock {{ display: none; }}

    body[data-mob-tab="positions"] .main {{ display: none; }}
    body[data-mob-tab="positions"] .bottom-dock {{ display: flex; flex: 1; min-height: 0; border-top: none; }}
    body[data-mob-tab="positions"] .bd-body {{ flex: 1; max-height: none; display: block !important; padding: 8px; }}
    body[data-mob-tab="positions"] #bd-toggle {{ display: none; }}

    .hud {{ top: 6px; left: 6px; right: 60px; max-width: calc(100% - 66px); font-size: 10.5px; padding: 4px 7px; gap: 4px; }}
    .mob-live-bar {{ display: flex; align-items: center; justify-content: space-between; position: absolute; left: 8px; right: 64px; bottom: 28px; background: rgba(22,27,38,0.92); backdrop-filter: blur(8px); border: 1px solid #303c52; border-radius: 8px; padding: 5px 10px; font-size: 11px; color: #e2e8f0; z-index: 12; cursor: pointer; box-shadow: 0 4px 14px rgba(0,0,0,0.4); }}
    .mob-live-bar.empty {{ opacity: 0.72; }}

    /* Card layout for positions on mobile */
    .bd-table {{ display: none; }}
    .bd-cards {{ display: flex; flex-direction: column; gap: 8px; }}
    .bd-card {{ background: var(--bg-panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; cursor: pointer; }}
    .bd-card.bd-current {{ border-color: var(--accent); background: #162336; }}
    .bdc-top {{ display: flex; align-items: center; gap: 7px; margin-bottom: 7px; }}
    .bdc-sym {{ font-size: 14px; font-weight: 800; color: #f8fafc; }}
    .bdc-dir {{ font-size: 12px; font-weight: 700; margin-left: auto; }}
    .bdc-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5px 10px; font-size: 11.5px; }}
    .bdc-lbl {{ color: var(--muted); font-size: 10.5px; }}
    .bdc-foot {{ margin-top: 6px; padding-top: 6px; border-top: 1px dashed #263044; display: flex; justify-content: space-between; font-size: 11.5px; color: #cbd5e1; }}

    .bd-head {{ padding: 8px 10px; flex-wrap: wrap; gap: 6px; }}
    .bd-counts {{ order: 3; width: 100%; font-size: 11px; }}
    .t-item {{ padding: 10px 12px; font-size: 12.5px; }}
    .t-sub {{ font-size: 11px; }}

    /* Bottom tab navigation bar */
    .mob-nav {{ display: grid; grid-template-columns: repeat(3, 1fr); background: #141925; border-top: 1px solid var(--border); padding: 4px 6px max(6px, env(safe-area-inset-bottom)); gap: 4px; flex-shrink: 0; z-index: 40; }}
    .mob-tab {{ background: transparent; border: none; color: var(--muted); border-radius: 8px; padding: 6px 4px; font-size: 12px; font-weight: 600; display: flex; align-items: center; justify-content: center; gap: 4px; cursor: pointer; }}
    .mob-tab.active {{ background: rgba(41,98,255,0.18); color: #60a5fa; }}
    .mob-badge {{ display: inline-block; min-width: 18px; padding: 0 5px; border-radius: 99px; font-size: 10px; font-weight: 700; background: #263044; color: #cbd5e1; }}
    .mob-tab.active .mob-badge {{ background: var(--blue); color: #fff; }}
    .mob-badge.has-open {{ background: #059669; color: #ecfdf5; }}
  }}
</style>
</head>
<body data-mob-tab="chart">
<div class="topbar">
  <div class="tb-row tb-syms">
    <span class="brand"><span class="brand-dot"></span>TV MTF · 50x</span>
    <div id="sym-btns" style="display:flex;gap:4px;"></div>
  </div>
  <div class="tb-row tb-tools">
    <div id="tf-btns" style="display:flex;gap:4px;" title="周期切换：15M=15M+1H / 1H=1H+4H / 4H=4H+1D"></div>
    <div class="sep"></div>
    <div id="rng-btns" style="display:flex;gap:4px;">
      <button class="btn" data-bars="168">Short</button>
      <button class="btn active" data-bars="360">Mid</button>
      <button class="btn" data-bars="720">Long</button>
      <button class="btn" data-bars="2000">2000</button>
      <button class="btn" data-bars="99999">ALL</button>
    </div>
    <div class="sep"></div>
    <button class="btn active" id="toggle-boxes">SL/TP</button>
    <button class="btn active" id="toggle-lvls">PDH/Asia</button>
    <button class="btn htf-on" id="toggle-htf">HTF大级别</button>
  </div>
  <div class="legend">
    <span><span class="g">▲</span>多</span>
    <span><span class="r">▼</span>空</span>
    <span><span class="g">+</span>盈</span>
    <span><span class="r">−</span>亏</span>
    <span><span class="c">[4H]</span>4H+1D</span>
    <span><span class="a">[1H]</span>1H+4H</span>
  </div>
</div>
<!-- Compact mobile timeframe summary toggle -->
<div class="tf-mob-summary" id="tf-mob-summary">
  <span id="tf-mob-text">加载中...</span>
  <span class="tf-mob-chev" id="tf-mob-chev">展开周期 ▾</span>
</div>
<!-- Each timeframe rendered on its OWN dedicated row! -->
<div class="tf-panel" id="tf-panel"></div>
<div class="main">
  <div class="chart-wrap">
    <canvas id="cv"></canvas>
    <div class="hud" id="hud"></div>
    <div class="mob-live-bar empty" id="mob-live-bar"><span>当前暂无活跃持仓/挂单</span><span style="color:var(--accent)">查看 ▸</span></div>
    <div class="tooltip" id="tip"></div>
  </div>
  <div class="sidebar">
    <div class="sb-head"><span id="sb-title">信号列表</span><span id="sb-stat"></span></div>
    <div class="sb-list" id="sb-list"></div>
  </div>
</div>
<div class="bottom-dock" id="bottom-dock">
  <div class="bd-head">
    <span class="bd-title">📌 当前持仓与活跃信号</span>
    <span id="bd-counts" class="bd-counts"></span>
    <div class="bd-actions">
      <button class="btn active" id="bd-filter-all">全部币种</button>
      <button class="btn" id="bd-filter-cur">仅当前币种</button>
      <button class="btn" id="bd-toggle">收起 ▾</button>
    </div>
  </div>
  <div class="bd-body" id="bd-body"></div>
</div>
<nav class="mob-nav" id="mob-nav">
  <button class="mob-tab active" data-tab="chart">📈 图表</button>
  <button class="mob-tab" data-tab="signals">📋 信号 <span class="mob-badge" id="mob-sig-badge">0</span></button>
  <button class="mob-tab" data-tab="positions">📌 持仓 <span class="mob-badge" id="mob-pos-badge">0</span></button>
</nav>

<script>
const DATA = {data_json};
const ALL_TFS = ["4H+1D", "1H+4H", "15M+1H"];
const BTN_TFS = ["15M+1H", "1H+4H", "4H+1D"];
const TF_SHORT = {{"4H+1D":"4H","1H+4H":"1H","15M+1H":"15M"}};
const TF_TITLES = {{"15M+1H":"15M → 15M+1H (山寨短线)","1H+4H":"1H → 1H+4H (主力日内)","4H+1D":"4H → 4H+1D (A++狙击)"}};
const TF_COLOR = {{"4H+1D":"#22d3ee","1H+4H":"#f59e0b","15M+1H":"#c084fc"}};
const syms = Object.keys(DATA.symbols);
const LOADED_SYMS = {{}};
if (!DATA.split_mode) {{
  syms.forEach(s => {{ LOADED_SYMS[s] = true; }});
}}
let curSym = syms[0];
let curTF = "1H+4H";
let selectedBars = 360;
let viewStart = 0, viewCount = 360;
let showBoxes = true, showLvls = true, showHTF = true;
let bdScope = 'all';
let isDrag = false, dragX = 0, dragStart = 0, downX = 0, downY = 0;
let mouseX = -1, mouseY = -1;
let hitTrades = [];
let pinnedTip = false;
let mobTab = 'chart';
let touchPan = false, touchStartX = 0, touchStartBar = 0, touchDownX = 0, touchDownY = 0;
let pinchActive = false, pinchDist = 0, pinchViewCount = 0, pinchCenterRatio = 0.5, pinchAnchorBar = 0;

function isMobile() {{
  return window.innerWidth <= 900;
}}

function setMobileTab(tab) {{
  mobTab = tab;
  document.body.setAttribute('data-mob-tab', tab);
  document.querySelectorAll('#mob-nav .mob-tab').forEach(b => {{
    b.classList.toggle('active', b.dataset.tab === tab);
  }});
  if (tab === 'chart') {{
    setTimeout(resize, 16);
  }}
}}

function hidePinnedTip() {{
  pinnedTip = false;
  tip.classList.remove('pinned');
  tip.style.display = 'none';
}}

function showTradeTooltip(best, anchorX, anchorY, pin = false) {{
  const W = cv.parentElement.clientWidth, H = cv.parentElement.clientHeight;
  const wc = best.pnl > 0 ? 'g' : 'r';
  const slPct = (best.sl_pct != null) ? best.sl_pct : dirPct(best.sl, best.entry, best.dir);
  const tpPct = (best.tp_pct != null) ? best.tp_pct : dirPct(best.tp2, best.entry, best.dir);
  const movePct = (best.pct != null) ? best.pct : dirPct(best.exit, best.entry, best.dir);
  const jumpBtn = (pin && best.tf && best.tf !== curTF)
    ? `<button class="tip-jump" id="tip-jump-btn">切换到 [${{TF_SHORT[best.tf] || best.tf}}] 查看 →</button>`
    : '';
  tip.innerHTML = `<div class="tip-head"><span class="tf-pill ${{pillCls(best.tf)}}">${{best.tf}} · ${{best.role || ''}}</span><button class="tip-close" id="tip-close-btn" aria-label="关闭">✕</button></div>`
    + `<b class="${{best.dir>0?'g':'r'}}">${{best.dir>0?'▲ LONG':'▼ SHORT'}}</b> · ${{best.trig}} (${{best.phase}})<br>`
    + `目标形态: <b>${{best.src}}</b> · 动态R:R: <b>${{best.rr.toFixed(2)}}R</b><br>`
    + `入场: <b>${{fmtPx(best.entry)}}</b> (${{best.et.slice(0,16)}})<br>`
    + `止损: <b>${{fmtPx(best.sl)}} (${{fmtPct(slPct, 2)}})</b> &nbsp; 止盈: <b>${{fmtPx(best.tp2)}} (${{fmtPct(tpPct, 2)}})</b><br>`
    + `出场: <b>${{fmtPx(best.exit)}}</b> (${{best.reason}})<br>`
    + `入场→出场价差: <b class="${{wc}}">${{fmtPct(movePct, 2)}}</b><br>`
    + `结果: <b class="${{wc}}">${{best.pnl>0?'+':'−'}} ${{best.r>=0?'+':''}}${{best.r.toFixed(2)}}R (${{best.pnl>=0?'+':''}}$${{best.pnl.toFixed(1)}})</b>`
    + jumpBtn;
  tip.style.display = 'block';
  tip.classList.toggle('pinned', pin);
  pinnedTip = pin;
  const tw = tip.offsetWidth || 255;
  const th = tip.offsetHeight || 175;
  if (isMobile()) {{
    tip.style.left = Math.max(8, Math.min(W - tw - 8, (W - tw) / 2)) + 'px';
    tip.style.top = Math.max(44, Math.min(H - th - 68, anchorY - th * 0.5)) + 'px';
  }} else {{
    tip.style.left = Math.max(8, Math.min(W - tw - 8, anchorX + 14)) + 'px';
    tip.style.top = Math.max(12, Math.min(H - th - 12, anchorY - th * 0.55)) + 'px';
  }}
  if (pin) {{
    const closeBtn = document.getElementById('tip-close-btn');
    if (closeBtn) closeBtn.onclick = (ev) => {{ ev.stopPropagation(); hidePinnedTip(); }};
    const jBtn = document.getElementById('tip-jump-btn');
    if (jBtn) jBtn.onclick = (ev) => {{ ev.stopPropagation(); hidePinnedTip(); selectTF(best.tf, best.et); }};
  }}
}}

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const hud = document.getElementById('hud');
const tip = document.getElementById('tip');

async function ensureSymbolLoaded(sym) {{
  if (!DATA.split_mode || LOADED_SYMS[sym]) return;
  hud.innerHTML = `⏳ 正在加载 <b>${{sym}}</b> 历史K线与信号...`;
  const v = encodeURIComponent(DATA.updated_at_utc || '');
  const url = `${{DATA.data_dir || 'data'}}/${{sym}}.json` + (v ? `?v=${{v}}` : '');
  try {{
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
    DATA.symbols[sym] = await resp.json();
    LOADED_SYMS[sym] = true;
  }} catch (err) {{
    hud.innerHTML = `<span class="r">加载 ${{sym}} 数据失败: ${{err.message || err}}</span>`;
    throw err;
  }}
}}

function curData() {{
  if (!LOADED_SYMS[curSym]) return null;
  const sObj = DATA.symbols[curSym];
  if (!sObj || !sObj.timeframes) return null;
  if (!sObj.timeframes[curTF]) {{
    curTF = sObj.timeframes["1H+4H"] ? "1H+4H" : Object.keys(sObj.timeframes)[0];
  }}
  return sObj.timeframes[curTF];
}}

function pillCls(tf) {{
  return tf === "4H+1D" ? "p-4h" : (tf === "15M+1H" ? "p-15m" : "p-1h");
}}

function fmtPx(p) {{
  return p < 1 ? p.toFixed(4) : (p < 100 ? p.toFixed(3) : p.toFixed(1));
}}

function dirPct(target, entry, dir) {{
  return ((target - entry) * dir / Math.max(Math.abs(entry), 1e-12)) * 100;
}}

function fmtPct(v, dp = 2) {{
  return (v >= 0 ? '+' : '') + v.toFixed(dp) + '%';
}}

function renderTfButtons() {{
  const box = document.getElementById('tf-btns');
  if (!box) return;
  box.innerHTML = '';
  const avail = DATA.symbols[curSym].timeframes;
  BTN_TFS.forEach(tf => {{
    const b = document.createElement('button');
    const exists = !!avail[tf];
    b.className = 'btn' + (curTF === tf ? ' active' : '');
    b.dataset.tf = tf;
    b.textContent = TF_SHORT[tf] || tf;
    b.title = TF_TITLES[tf] || tf;
    b.disabled = !exists;
    if (exists) {{
      b.onclick = () => selectTF(tf);
    }}
    box.appendChild(b);
  }});
}}

function selectTF(tf, focusTime = null) {{
  const avail = DATA.symbols[curSym].timeframes;
  if (!avail[tf]) {{
    tf = avail["1H+4H"] ? "1H+4H" : Object.keys(avail)[0];
  }}
  curTF = tf;
  renderTfButtons();
  if (!LOADED_SYMS[curSym]) {{
    renderTfPanel();
    renderBottomDock();
    return;
  }}
  renderTfPanel();
  setRange(selectedBars);
  if (focusTime) {{
    const cs = curData().candles;
    const targetKey = String(focusTime).slice(0, 16);
    let idx = cs.findIndex(c => c[0] >= targetKey);
    if (idx < 0) idx = Math.max(0, cs.length - 1);
    const n = cs.length;
    viewCount = Math.min(Math.max(selectedBars, 200), n);
    viewStart = Math.max(0, Math.min(n - viewCount, idx - Math.floor(viewCount * 0.45)));
  }}
  buildSidebar();
  renderBottomDock();
  draw();
}}

async function selectSymbolAndTF(sym, tf) {{
  if (!DATA.symbols[sym]) return;
  curSym = sym;
  document.querySelectorAll('#sym-btns .btn').forEach(b => {{
    b.classList.toggle('active', b.textContent === sym.replace('USDT', ''));
  }});
  try {{
    await ensureSymbolLoaded(sym);
  }} catch (_e) {{
    return;
  }}
  selectTF(tf);
  setRange(Math.min(selectedBars, 200));
  if (isMobile()) setMobileTab('chart');
  draw();
}}

function collectActiveItems() {{
  if (DATA.split_mode && Array.isArray(DATA.active_items)) {{
    return DATA.active_items;
  }}
  const items = [];
  const tfRank = {{ "4H+1D": 0, "1H+4H": 1, "15M+1H": 2 }};
  syms.forEach(sym => {{
    const tfs = DATA.symbols[sym].timeframes || {{}};
    ALL_TFS.forEach(tf => {{
      const tObj = tfs[tf];
      if (!tObj) return;
      const lastCandle = (tObj.candles && tObj.candles.length) ? tObj.candles[tObj.candles.length - 1] : null;
      const fallbackLast = lastCandle ? lastCandle[4] : null;
      (tObj.pending || []).forEach(p => {{
        const isOpen = (p.status === 'OPEN') || String(p.src || '').startsWith('OPEN:');
        const lastPx = (p.last_px != null) ? p.last_px : fallbackLast;
        items.push({{
          ...p,
          sym,
          tf,
          role: tObj.desc || tf,
          isOpen,
          lastPx,
          tfOrder: tfRank[tf] != null ? tfRank[tf] : 9,
        }});
      }});
    }});
  }});
  items.sort((a, b) => (a.isOpen === b.isOpen ? (a.tfOrder - b.tfOrder || a.sym.localeCompare(b.sym)) : (a.isOpen ? -1 : 1)));
  return items;
}}

function renderBottomDock() {{
  const countsEl = document.getElementById('bd-counts');
  const bodyEl = document.getElementById('bd-body');
  if (!countsEl || !bodyEl) return;
  const allItems = collectActiveItems();
  const openCnt = allItems.filter(x => x.isOpen).length;
  const pendCnt = allItems.length - openCnt;
  const updTxt = DATA.updated_at_utc ? ` · 更新: ${{DATA.updated_at_utc}}` : '';
  countsEl.textContent = `🔥 持仓 ${{openCnt}} · ⏳ 挂单信号 ${{pendCnt}}${{updTxt}}`;

  // Update mobile bottom-nav badge & floating live bar
  const posBadge = document.getElementById('mob-pos-badge');
  if (posBadge) {{
    posBadge.textContent = String(allItems.length);
    posBadge.classList.toggle('has-open', openCnt > 0);
  }}
  const liveBar = document.getElementById('mob-live-bar');
  if (liveBar) {{
    if (allItems.length) {{
      liveBar.classList.remove('empty');
      liveBar.innerHTML = `<span>🔥 持仓 <b>${{openCnt}}</b> · ⏳ 挂单 <b>${{pendCnt}}</b></span><span style="color:#38bdf8;font-weight:700">查看详情 ▸</span>`;
    }} else {{
      liveBar.classList.add('empty');
      liveBar.innerHTML = `<span>当前全市场空仓 · 无活跃挂单</span><span style="color:#38bdf8">持仓 ▸</span>`;
    }}
  }}

  const shown = bdScope === 'cur' ? allItems.filter(x => x.sym === curSym) : allItems;
  if (!shown.length) {{
    bodyEl.innerHTML = `<div class="bd-empty">${{bdScope === 'cur' ? `当前币种 ${{curSym}} 暂无活跃持仓或挂单信号` : '当前全部 13 个币种暂无活跃持仓或挂单信号'}}</div>`;
    return;
  }}

  const cardsHtml = shown.map(item => {{
    const isCur = item.sym === curSym && item.tf === curTF;
    const badge = item.isOpen ? '<span class="bd-badge-open">🔥 持仓</span>' : '<span class="bd-badge-pend">⏳ 挂单</span>';
    const dc = item.dir > 0 ? 'g' : 'r';
    const dirTxt = item.dir > 0 ? '▲ LONG' : '▼ SHORT';
    const slPct = (item.sl_pct != null) ? item.sl_pct : dirPct(item.sl, item.entry, item.dir);
    const tpPct = (item.tp_pct != null) ? item.tp_pct : dirPct(item.tp2, item.entry, item.dir);
    const lastStr = item.lastPx != null ? fmtPx(item.lastPx) : '—';
    let metricHtml = '';
    if (item.isOpen) {{
      const ur = item.unrealized_r != null ? item.unrealized_r : 0;
      const fp = item.float_pct != null ? item.float_pct : (item.lastPx != null ? dirPct(item.lastPx, item.entry, item.dir) : 0);
      const mc = ur >= 0 ? 'g' : 'r';
      const mvTag = item.sl_moved ? ' ⚡SL已移' : '';
      metricHtml = `<b class="${{mc}}">浮盈 ${{ur >= 0 ? '+' : ''}}${{ur.toFixed(2)}}R (${{fmtPct(fp, 2)}})${{mvTag}}</b>`;
    }} else {{
      const distTxt = item.dist_pct != null ? ` · 距现 ${{fmtPct(item.dist_pct, 2)}}` : '';
      metricHtml = `<b style="color:#fde047">${{item.rr.toFixed(2)}}R</b>${{distTxt}}`;
    }}
    const srcTxt = String(item.src || '').replace(/^OPEN:/, '');
    return `<div class="bd-card${{isCur ? ' bd-current' : ''}}" data-sym="${{item.sym}}" data-tf="${{item.tf}}">`
      + `<div class="bdc-top">${{badge}}<span class="bdc-sym">${{item.sym.replace('USDT', '')}}</span><span class="tf-pill ${{pillCls(item.tf)}}">${{TF_SHORT[item.tf]}}</span><span class="bdc-dir ${{dc}}">${{dirTxt}}</span></div>`
      + `<div class="bdc-grid">`
      + `<div><div class="bdc-lbl">入场 / 现价</div><b>${{fmtPx(item.entry)}}</b> <span style="color:#94a3b8">/ ${{lastStr}}</span></div>`
      + `<div><div class="bdc-lbl">止损 (SL)</div>${{fmtPx(item.sl)}} <span class="${{slPct >= 0 ? 'g' : 'r'}}">(${{fmtPct(slPct, 2)}})</span></div>`
      + `<div><div class="bdc-lbl">动态止盈 (TP)</div>${{fmtPx(item.tp2)}} <span class="g">(${{fmtPct(tpPct, 2)}})</span></div>`
      + `<div><div class="bdc-lbl">形态</div><span style="color:#cbd5e1">${{srcTxt}}</span></div>`
      + `</div>`
      + `<div class="bdc-foot"><span>${{metricHtml}}</span><span style="color:#38bdf8">点击查看 K 线 →</span></div>`
      + `</div>`;
  }}).join('');

  const rowsHtml = shown.map(item => {{
    const isCur = item.sym === curSym && item.tf === curTF;
    const badge = item.isOpen ? '<span class="bd-badge-open">🔥 持仓</span>' : '<span class="bd-badge-pend">⏳ 挂单</span>';
    const dc = item.dir > 0 ? 'g' : 'r';
    const dirTxt = item.dir > 0 ? '▲ LONG' : '▼ SHORT';
    const slPct = (item.sl_pct != null) ? item.sl_pct : dirPct(item.sl, item.entry, item.dir);
    const tpPct = (item.tp_pct != null) ? item.tp_pct : dirPct(item.tp2, item.entry, item.dir);
    const lastStr = item.lastPx != null ? ` / ${{fmtPx(item.lastPx)}}` : '';
    let metricHtml = '';
    if (item.isOpen) {{
      const ur = item.unrealized_r != null ? item.unrealized_r : 0;
      const fp = item.float_pct != null ? item.float_pct : (item.lastPx != null ? dirPct(item.lastPx, item.entry, item.dir) : 0);
      const mc = ur >= 0 ? 'g' : 'r';
      const mvTag = item.sl_moved ? ' <span style="color:#fbbf24">⚡SL已移</span>' : '';
      metricHtml = `<b class="${{mc}}">${{ur >= 0 ? '+' : ''}}${{ur.toFixed(2)}}R (${{fmtPct(fp, 2)}})</b>${{mvTag}}`;
    }} else {{
      const distTxt = item.dist_pct != null ? ` · 距现 ${{fmtPct(item.dist_pct, 2)}}` : '';
      const expTxt = item.exp_rem != null ? ` · 余${{item.exp_rem}}根` : '';
      metricHtml = `<b style="color:#fde047">${{item.rr.toFixed(2)}}R</b><span style="color:#94a3b8">${{distTxt}}${{expTxt}}</span>`;
    }}
    const srcTxt = String(item.src || '').replace(/^OPEN:/, '');
    const tierTxt = item.tier ? ` · ${{item.tier}}` : '';
    return `<tr class="bd-row${{isCur ? ' bd-current' : ''}}" data-sym="${{item.sym}}" data-tf="${{item.tf}}">`
      + `<td>${{badge}}</td>`
      + `<td><b>${{item.sym.replace('USDT', '')}}</b><span style="color:#64748b;font-size:10px;">USDT</span></td>`
      + `<td><span class="tf-pill ${{pillCls(item.tf)}}">${{TF_SHORT[item.tf]}} (${{item.tf}})</span></td>`
      + `<td class="${{dc}}"><b>${{dirTxt}}</b></td>`
      + `<td><b>${{fmtPx(item.entry)}}</b><span style="color:#94a3b8">${{lastStr}}</span></td>`
      + `<td>${{fmtPx(item.sl)}} <span class="${{slPct >= 0 ? 'g' : 'r'}}">(${{fmtPct(slPct, 2)}})</span></td>`
      + `<td>${{fmtPx(item.tp2)}} <span class="g">(${{fmtPct(tpPct, 2)}})</span></td>`
      + `<td>${{metricHtml}}</td>`
      + `<td style="color:#94a3b8">${{srcTxt}}${{tierTxt}}</td>`
      + `</tr>`;
  }}).join('');

  bodyEl.innerHTML = `<table class="bd-table"><thead><tr>`
    + `<th>状态</th><th>币种</th><th>周期</th><th>方向</th><th>入场 / 现价</th><th>止损 (SL)</th><th>动态止盈 (TP)</th><th>浮盈 / 计划R:R</th><th>形态 / 级别</th>`
    + `</tr></thead><tbody>${{rowsHtml}}</tbody></table>`
    + `<div class="bd-cards">${{cardsHtml}}</div>`;

  bodyEl.querySelectorAll('.bd-row, .bd-card').forEach(el => {{
    el.onclick = () => selectSymbolAndTF(el.dataset.sym, el.dataset.tf);
  }});
}}

function renderTfPanel() {{
  const panel = document.getElementById('tf-panel');
  const mobText = document.getElementById('tf-mob-text');
  panel.innerHTML = '';
  if (!LOADED_SYMS[curSym]) {{
    panel.innerHTML = `<div class="tf-row"><span>⏳ 正在加载 ${{curSym}} 多周期历史数据...</span></div>`;
    if (mobText) mobText.textContent = `⏳ 正在加载 ${{curSym}}...`;
    return;
  }}
  const avail = DATA.symbols[curSym].timeframes;
  if (mobText && avail[curTF]) {{
    const curLv = avail[curTF].levels || {{}};
    mobText.innerHTML = `<span class="tf-pill ${{pillCls(curTF)}}">${{TF_SHORT[curTF]}} (${{curTF}})</span> <b>${{curSym.replace('USDT','')}}</b> · 大级别 <b>${{curLv.dow || '-'}} | ${{curLv.wave_phase || '-'}}</b>`;
  }}
  ALL_TFS.forEach(tf => {{
    const row = document.createElement('div');
    const tObj = avail[tf];
    const tfTag = `<span class="tf-pill ${{pillCls(tf)}}">${{TF_SHORT[tf]}}</span> <span style="color:#64748b;font-size:10.5px;">(${{tf}})</span>`;
    if (!tObj) {{
      row.className = 'tf-row row-disabled';
      row.innerHTML = `${{tfTag}}<span class="tf-role">山寨短线</span><span>主流币未启用该周期（点击切换山寨币查看）</span>`;
      panel.appendChild(row);
      return;
    }}
    const trs = tObj.trades || [];
    const wins = trs.filter(x => x.pnl > 0).length;
    const wr = trs.length ? (wins / trs.length * 100).toFixed(1) : "0.0";
    const pend = tObj.pending || [];
    const liveHtml = pend.length
      ? pend.map(p => `<span class="tf-live">● ${{p.dir>0?'▲多':'▼空'}} ${{fmtPx(p.entry)}} (${{p.rr.toFixed(2)}}R · ${{p.src}})</span>`).join(' &nbsp; ')
      : '<span style="color:#64748b">当前无活跃挂单</span>';
    row.className = 'tf-row' + (curTF === tf ? ' row-active' : '');
    row.innerHTML = tfTag
      + `<span class="tf-role">${{tObj.desc || tf}}</span>`
      + `<span class="tf-htf">大级别: <b>${{tObj.levels.dow}} | ${{tObj.levels.wave_phase}}</b></span>`
      + `<span class="tf-stat">${{trs.length}}笔 · WR ${{wr}}%</span>`
      + `<span>${{liveHtml}}</span>`
      + (curTF === tf ? `<span style="margin-left:auto;color:#38bdf8;font-weight:700">◀ 当前主图</span>` : `<span style="margin-left:auto;color:#64748b">点击切换</span>`);
    row.onclick = () => selectTF(tf);
    panel.appendChild(row);
  }});
}}

function initControls() {{
  const sb = document.getElementById('sym-btns');
  syms.forEach((s, i) => {{
    const b = document.createElement('button');
    b.className = 'btn' + (i === 0 ? ' active' : '');
    b.textContent = s.replace('USDT','');
    b.title = s + (DATA.symbols[s].is_major ? ' (主流)' : ' (山寨)');
    b.onclick = async () => {{
      document.querySelectorAll('#sym-btns .btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      curSym = s;
      try {{
        await ensureSymbolLoaded(s);
      }} catch (_e) {{
        return;
      }}
      selectTF(curTF);
    }};
    sb.appendChild(b);
  }});
  document.querySelectorAll('#rng-btns .btn').forEach(b => {{
    b.onclick = () => {{
      document.querySelectorAll('#rng-btns .btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      selectedBars = parseInt(b.dataset.bars);
      setRange(selectedBars);
      draw();
    }};
  }});
  document.getElementById('toggle-boxes').onclick = (e) => {{ showBoxes = !showBoxes; e.target.classList.toggle('active', showBoxes); draw(); }};
  document.getElementById('toggle-lvls').onclick = (e) => {{ showLvls = !showLvls; e.target.classList.toggle('active', showLvls); draw(); }};
  document.getElementById('toggle-htf').onclick = (e) => {{ showHTF = !showHTF; e.target.classList.toggle('htf-on', showHTF); draw(); }};
  document.getElementById('bd-filter-all').onclick = () => {{
    bdScope = 'all';
    document.getElementById('bd-filter-all').classList.add('active');
    document.getElementById('bd-filter-cur').classList.remove('active');
    renderBottomDock();
  }};
  document.getElementById('bd-filter-cur').onclick = () => {{
    bdScope = 'cur';
    document.getElementById('bd-filter-cur').classList.add('active');
    document.getElementById('bd-filter-all').classList.remove('active');
    renderBottomDock();
  }};
  document.getElementById('bd-toggle').onclick = () => {{
    const dock = document.getElementById('bottom-dock');
    const isCollapsed = dock.classList.toggle('collapsed');
    document.getElementById('bd-toggle').textContent = isCollapsed ? '展开 ▴' : '收起 ▾';
    resize();
  }};
  const tfMobSum = document.getElementById('tf-mob-summary');
  if (tfMobSum) {{
    tfMobSum.onclick = () => {{
      const panel = document.getElementById('tf-panel');
      const isOpen = panel.classList.toggle('mob-open');
      const chev = document.getElementById('tf-mob-chev');
      if (chev) chev.textContent = isOpen ? '收起周期 ▴' : '展开周期 ▾';
      resize();
    }};
  }}
  const mobLive = document.getElementById('mob-live-bar');
  if (mobLive) mobLive.onclick = () => setMobileTab('positions');
  document.querySelectorAll('#mob-nav .mob-tab').forEach(b => {{
    b.onclick = () => setMobileTab(b.dataset.tab);
  }});
  renderTfButtons();
  renderTfPanel();
  renderBottomDock();
}}

function setRange(bars) {{
  const d = curData();
  if (!d || !d.candles) return;
  const n = d.candles.length;
  viewCount = Math.min(bars, n);
  viewStart = Math.max(0, n - viewCount);
}}

function buildSidebar() {{
  const d = curData();
  if (!d) return;
  const list = document.getElementById('sb-list');
  list.innerHTML = '';
  const trs = d.trades.slice().reverse();
  const wins = trs.filter(t => t.pnl > 0).length;
  document.getElementById('sb-title').innerHTML = `<span class="tf-pill ${{pillCls(curTF)}}">${{TF_SHORT[curTF]}} (${{curTF}})</span> ${{curSym.replace('USDT','')}}`;
  document.getElementById('sb-stat').textContent = `${{trs.length}}笔 · WR ${{trs.length ? (wins/trs.length*100).toFixed(0) : 0}}%`;
  const sigBadge = document.getElementById('mob-sig-badge');
  if (sigBadge) sigBadge.textContent = String(trs.length);

  const allLive = [];
  (d.htf_pending || []).forEach(p => allLive.push({{...p, isHTF: true}}));
  (d.pending || []).forEach(p => allLive.push({{...p, tf: curTF, isHTF: false}}));
  allLive.forEach(p => {{
    const div = document.createElement('div');
    div.className = 't-item';
    div.style.background = p.isHTF ? '#172536' : '#2a2414';
    const dc = p.dir > 0 ? 'g' : 'r';
    const slPct = (p.sl_pct != null) ? p.sl_pct : dirPct(p.sl, p.entry, p.dir);
    const tpPct = (p.tp_pct != null) ? p.tp_pct : dirPct(p.tp2, p.entry, p.dir);
    div.innerHTML = `<div><span class="tf-pill ${{pillCls(p.tf)}}">${{p.tf}}</span> <span class="${{dc}}">${{p.dir > 0 ? '▲ LONG' : '▼ SHORT'}}</span> <span style="color:#fde047">[LIVE]</span><div class="t-sub">Limit ${{fmtPx(p.entry)}} · ${{p.src}}</div></div><div style="text-align:right;color:#fde047"><b>${{p.rr.toFixed(2)}}R</b><div class="t-sub">SL (${{fmtPct(slPct, 2)}}) / TP (${{fmtPct(tpPct, 2)}})</div></div>`;
    div.onclick = () => {{
      if (p.tf && p.tf !== curTF) {{
        selectTF(p.tf);
      }}
      setRange(168);
      if (isMobile()) setMobileTab('chart');
      draw();
    }};
    list.appendChild(div);
  }});

  trs.slice(0, 500).forEach(t => {{
    const div = document.createElement('div');
    div.className = 't-item';
    const win = t.pnl > 0;
    const dc = t.dir > 0 ? 'g' : 'r';
    const rc = win ? 'g' : 'r';
    const movePct = (t.pct != null) ? t.pct : dirPct(t.exit, t.entry, t.dir);
    div.innerHTML = `<div><span class="${{dc}}">${{t.dir > 0 ? '▲' : '▼'}}</span> <span class="tf-pill ${{pillCls(curTF)}}">${{TF_SHORT[curTF]}}</span> ${{t.et.slice(5,16)}}<div class="t-sub">${{t.src}} · 计划${{t.rr.toFixed(2)}}R</div></div><div style="text-align:right"><span class="${{rc}}">${{win ? '+' : '−'}} ${{t.r >= 0 ? '+' : ''}}${{t.r.toFixed(2)}}R · ${{fmtPct(movePct, 2)}}</span><div class="t-sub">${{t.pnl >= 0 ? '+' : ''}}$${{t.pnl.toFixed(0)}}</div></div>`;
    div.onclick = () => {{
      const n = d.candles.length;
      viewCount = Math.min(200, n);
      viewStart = Math.max(0, Math.min(n - viewCount, t.ei - Math.floor(viewCount * 0.45)));
      if (isMobile()) setMobileTab('chart');
      draw();
    }};
    list.appendChild(div);
  }});
}}

function resize() {{
  const rect = cv.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = rect.width * dpr;
  cv.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function draw() {{
  const W = cv.parentElement.clientWidth, H = cv.parentElement.clientHeight;
  if (W < 50 || H < 50) return;
  const d = curData();
  if (!d || !d.candles || !d.candles.length) {{
    ctx.fillStyle = '#131722';
    ctx.fillRect(0, 0, W, H);
    return;
  }}
  const candles = d.candles;
  const n = candles.length;
  const i0 = Math.max(0, Math.min(n - 10, viewStart));
  const cnt = Math.max(15, Math.min(viewCount, n - i0));
  const i1 = i0 + cnt;

  const compact = W < 560;
  const padR = compact ? 58 : 78, padB = 24, padT = 16, padL = 4;
  const chartW = W - padL - padR;
  const volH = Math.floor((H - padT - padB) * 0.14);
  const priceH = H - padT - padB - volH - 6;

  ctx.fillStyle = '#0e131d';
  ctx.fillRect(0, 0, W, H);

  let pMin = Infinity, pMax = -Infinity, vMax = 0;
  for (let i = i0; i < i1; i++) {{
    const c = candles[i];
    if (c[3] < pMin) pMin = c[3];
    if (c[2] > pMax) pMax = c[2];
    if (c[5] > vMax) vMax = c[5];
  }}
  const span = Math.max(pMax - pMin, 1e-9);
  pMin -= span * 0.13;
  pMax += span * 0.15;

  const xOf = i => padL + ((i - i0 + 0.5) / cnt) * chartW;
  const yOf = p => padT + (1 - (p - pMin) / (pMax - pMin)) * priceH;
  const bw = Math.max(1, (chartW / cnt) * 0.68);
  const curShort = TF_SHORT[curTF] || curTF;

  ctx.strokeStyle = '#19202f'; ctx.lineWidth = 1;
  const yTicks = compact ? 5 : 6;
  for (let k = 0; k <= yTicks; k++) {{
    const y = padT + (k / yTicks) * priceH;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const pv = pMax - (k / yTicks) * (pMax - pMin);
    ctx.fillStyle = '#7e899e'; ctx.font = compact ? '10px sans-serif' : '11px sans-serif';
    ctx.fillText(fmtPx(pv), W - padR + 5, y + 3.5);
  }}
  const tStep = Math.max(1, Math.floor(cnt / (compact ? 4 : 8)));
  for (let i = i0; i < i1; i += tStep) {{
    const x = xOf(i);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.fillStyle = '#7e899e'; ctx.font = compact ? '9.5px sans-serif' : '11px sans-serif';
    ctx.fillText(candles[i][0].slice(5, (curTF === "4H+1D" || compact) ? 10 : 16), x - (compact ? 18 : 28), H - 7);
  }}

  if (showLvls && d.levels) {{
    [['pdh','PDH','#f59e0b'],['pdl','PDL','#f59e0b'],['asia_hi','AsiaH','#38bdf8'],['asia_lo','AsiaL','#38bdf8']].forEach(([k, lbl, col]) => {{
      const v = d.levels[k];
      if (v != null && v >= pMin && v <= pMax) {{
        const y = yOf(v);
        ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = col; ctx.globalAlpha = 0.65;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.restore();
        ctx.fillStyle = col; ctx.font = 'bold 10px sans-serif';
        ctx.fillText(lbl, W - padR + 6, y - 3);
      }}
    }});
  }}

  hitTrades = [];
  if (showBoxes) {{
    d.trades.forEach(t => {{
      if (t.xi < i0 - 2 || t.ei > i1 + 2) return;
      const x1 = xOf(Math.max(i0, t.ei)), x2 = Math.max(x1 + 4, xOf(Math.min(i1 - 1, t.xi)));
      const yE = yOf(t.entry), ySL = yOf(t.sl), yTP = yOf(t.tp2);
      ctx.fillStyle = 'rgba(239,83,80,0.14)'; ctx.fillRect(x1, Math.min(yE, ySL), x2 - x1, Math.abs(ySL - yE));
      ctx.fillStyle = 'rgba(38,166,154,0.14)'; ctx.fillRect(x1, Math.min(yE, yTP), x2 - x1, Math.abs(yTP - yE));
    }});
  }}

  for (let i = i0; i < i1; i++) {{
    const [dt, o, h, l, c, v] = candles[i];
    const up = c >= o;
    const col = up ? '#26a69a' : '#ef5350';
    const x = xOf(i);
    ctx.strokeStyle = col; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, yOf(h)); ctx.lineTo(x, yOf(l)); ctx.stroke();
    ctx.fillStyle = col;
    const yo = yOf(o), yc = yOf(c);
    ctx.fillRect(x - bw/2, Math.min(yo, yc), bw, Math.max(1.2, Math.abs(yc - yo)));
    const vh = vMax > 0 ? (v / vMax) * volH : 0;
    ctx.globalAlpha = 0.42;
    ctx.fillRect(x - bw/2, H - padB - vh, bw, vh);
    ctx.globalAlpha = 1;
  }}

  // Current TF markers (with compact TF label)
  d.trades.forEach(t => {{
    if (t.xi < i0 - 1 || t.ei > i1 + 1) return;
    const win = t.pnl > 0;
    const xe = xOf(t.ei), xx = xOf(t.xi);
    const ye = t.dir > 0 ? yOf(candles[t.ei][3]) + 13 : yOf(candles[t.ei][2]) - 13;
    const yx = win ? yOf(candles[t.xi][2]) - 14 : yOf(candles[t.xi][3]) + 15;
    ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle = win ? 'rgba(0,230,118,0.65)' : 'rgba(255,82,82,0.65)';
    ctx.beginPath(); ctx.moveTo(xe, yOf(t.entry)); ctx.lineTo(xx, yOf(t.exit)); ctx.stroke();
    ctx.restore();
    const sz = Math.max(5.5, Math.min(9, bw * 0.9 + 3));
    ctx.fillStyle = t.dir > 0 ? '#00e676' : '#ff5252';
    ctx.beginPath();
    if (t.dir > 0) {{
      ctx.moveTo(xe, ye - sz); ctx.lineTo(xe - sz*0.85, ye + sz*0.7); ctx.lineTo(xe + sz*0.85, ye + sz*0.7);
    }} else {{
      ctx.moveTo(xe, ye + sz); ctx.lineTo(xe - sz*0.85, ye - sz*0.7); ctx.lineTo(xe + sz*0.85, ye - sz*0.7);
    }}
    ctx.closePath(); ctx.fill();
    if (cnt <= 600) {{
      ctx.font = 'bold 8.5px sans-serif'; ctx.textAlign = 'center';
      ctx.fillStyle = t.dir > 0 ? '#69f0ae' : '#ff8a80';
      ctx.fillText(curShort, xe, ye + (t.dir > 0 ? sz + 9 : -sz - 3));
    }}
    ctx.font = 'bold 16px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = win ? '#00e676' : '#ff5252';
    ctx.fillText(win ? '+' : '−', xx, yx);
    if (cnt <= 520) {{
      const movePct = (t.pct != null) ? t.pct : dirPct(t.exit, t.entry, t.dir);
      ctx.font = 'bold 9px sans-serif';
      ctx.fillStyle = win ? '#69f0ae' : '#ff8a80';
      ctx.fillText(`${{t.r >= 0 ? '+' : ''}}${{t.r.toFixed(1)}}R (${{fmtPct(movePct, 1)}})`, xx, yx + (win ? -11 : 12));
    }}
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    hitTrades.push({{t: {{...t, tf: curTF, role: d.desc}}, xe, ye, xx, yx}});
  }});

  // Higher-Timeframe Overlays ([1H] amber, [4H] cyan)
  if (showHTF && d.htf_overlays) {{
    d.htf_overlays.forEach(ov => {{
      if (ov.xi < i0 - 1 || ov.ei > i1 + 1) return;
      const win = ov.pnl > 0;
      const hCol = TF_COLOR[ov.tf] || '#22d3ee';
      const xe = xOf(ov.ei), xx = xOf(ov.xi);
      const off = ov.tf === "4H+1D" ? 36 : 27;
      const ye = ov.dir > 0 ? yOf(candles[ov.ei][3]) + off : yOf(candles[ov.ei][2]) - off;
      const yx = win ? yOf(candles[ov.xi][2]) - off : yOf(candles[ov.xi][3]) + off;

      if (ov.tf === "4H+1D") {{
        ctx.save(); ctx.setLineDash([2,4]); ctx.strokeStyle = hCol; ctx.globalAlpha = 0.35;
        ctx.beginPath(); ctx.moveTo(xe, padT); ctx.lineTo(xe, H - padB); ctx.stroke();
        ctx.restore();
      }}
      ctx.save(); ctx.setLineDash([6,3]); ctx.strokeStyle = hCol; ctx.lineWidth = 1.3; ctx.globalAlpha = 0.8;
      ctx.beginPath(); ctx.moveTo(xe, yOf(ov.entry)); ctx.lineTo(xx, yOf(ov.exit)); ctx.stroke();
      ctx.restore();

      // Outlined larger triangle
      const sz = ov.tf === "4H+1D" ? 10.5 : 8.5;
      ctx.fillStyle = ov.dir > 0 ? '#00e676' : '#ff5252';
      ctx.strokeStyle = hCol; ctx.lineWidth = 2.0;
      ctx.beginPath();
      if (ov.dir > 0) {{
        ctx.moveTo(xe, ye - sz); ctx.lineTo(xe - sz*0.9, ye + sz*0.75); ctx.lineTo(xe + sz*0.9, ye + sz*0.75);
      }} else {{
        ctx.moveTo(xe, ye + sz); ctx.lineTo(xe - sz*0.9, ye - sz*0.75); ctx.lineTo(xe + sz*0.9, ye - sz*0.75);
      }}
      ctx.closePath(); ctx.fill(); ctx.stroke();

      // Pill badge [4H] / [1H]
      const bTxt = `[${{ov.tf_short}}]`;
      ctx.font = 'bold 9.5px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const by = ye + (ov.dir > 0 ? sz + 10 : -sz - 10);
      ctx.fillStyle = hCol;
      ctx.fillRect(xe - 14, by - 7, 28, 14);
      ctx.fillStyle = '#0f172a';
      ctx.fillText(bTxt, xe, by + 0.5);

      // Exit badge +4H +1.2% / −1H -0.9%
      const ovPct = (ov.pct != null) ? ov.pct : dirPct(ov.exit, ov.entry, ov.dir);
      const eTxt = `${{win ? '+' : '−'}}${{ov.tf_short}} ${{fmtPct(ovPct, 1)}}`;
      const bwBadge = Math.max(48, Math.ceil(ctx.measureText(eTxt).width) + 10);
      ctx.fillStyle = '#131722';
      ctx.fillRect(xx - bwBadge / 2, yx - 8, bwBadge, 16);
      ctx.strokeStyle = hCol; ctx.lineWidth = 1.1;
      ctx.strokeRect(xx - bwBadge / 2, yx - 8, bwBadge, 16);
      ctx.fillStyle = hCol;
      ctx.fillText(eTxt, xx, yx + 0.5);

      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
      hitTrades.push({{t: ov, xe, ye, xx, yx}});
    }});
  }}

  // Pending live signal boxes (current TF + HTF overlays)
  const pAll = (d.pending || []).map(p => ({{...p, pLbl: curShort, pCol: '#fde047'}}));
  if (showHTF && d.htf_pending) {{
    d.htf_pending.forEach(p => pAll.push({{...p, pLbl: p.tf_short, pCol: TF_COLOR[p.tf] || '#22d3ee'}}));
  }}
  pAll.forEach(p => {{
    const x1 = xOf(Math.max(i0, n - 5)), x2 = W - padR - 4;
    const yE = yOf(p.entry), yS = yOf(p.sl), yT = yOf(p.tp2);
    ctx.fillStyle = 'rgba(239,83,80,0.14)'; ctx.fillRect(x1, Math.min(yE, yS), x2 - x1, Math.abs(yS - yE));
    ctx.fillStyle = 'rgba(38,166,154,0.14)'; ctx.fillRect(x1, Math.min(yE, yT), x2 - x1, Math.abs(yT - yE));
    ctx.strokeStyle = p.pCol; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x1, yE); ctx.lineTo(x2, yE); ctx.stroke();
    ctx.fillStyle = p.pCol; ctx.font = 'bold 10px sans-serif';
    ctx.fillText(`LIVE [${{p.pLbl}}] ${{p.dir>0?'LONG':'SHORT'}} ${{fmtPx(p.entry)}} (${{p.rr.toFixed(2)}}R)`, x1 + 4, yE - 5);
  }});

  const roleBadge = `<span class="tf-pill ${{pillCls(curTF)}}">${{TF_SHORT[curTF]}} (${{curTF}}) · ${{d.desc}}</span>`;
  if (mouseX >= padL && mouseX <= W - padR && mouseY >= padT && mouseY <= H - padB) {{
    ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = 'rgba(148,163,184,0.45)';
    ctx.beginPath(); ctx.moveTo(mouseX, padT); ctx.lineTo(mouseX, H - padB); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, mouseY); ctx.lineTo(W - padR, mouseY); ctx.stroke();
    ctx.restore();
    const bi = Math.max(i0, Math.min(i1 - 1, i0 + Math.floor(((mouseX - padL) / chartW) * cnt)));
    const cb = candles[bi];
    hud.innerHTML = `${{roleBadge}} <b>${{curSym}}</b> &nbsp; ${{cb[0]}} &nbsp; O:<b>${{fmtPx(cb[1])}}</b> H:<b>${{fmtPx(cb[2])}}</b> L:<b>${{fmtPx(cb[3])}}</b> C:<b class="${{cb[4]>=cb[1]?'g':'r'}}">${{fmtPx(cb[4])}}</b> &nbsp; HTF: <b>${{d.levels.dow}} | ${{d.levels.wave_phase}}</b>`;
    let best = null, bd = 24;
    hitTrades.forEach(h => {{
      const md = Math.min(Math.hypot(mouseX - h.xe, mouseY - h.ye), Math.hypot(mouseX - h.xx, mouseY - h.yx));
      if (md < bd) {{ bd = md; best = h.t; }}
    }});
    if (best) {{
      if (!pinnedTip) showTradeTooltip(best, mouseX, mouseY, false);
    }} else if (!pinnedTip) {{
      tip.style.display = 'none';
    }}
  }} else {{
    const cb = candles[candles.length - 1];
    hud.innerHTML = `${{roleBadge}} <b>${{curSym}}</b> &nbsp; 最新: ${{cb[0]}} &nbsp; 收盘:<b class="${{cb[4]>=cb[1]?'g':'r'}}">${{fmtPx(cb[4])}}</b> &nbsp; HTF: <b>${{d.levels.dow}} | ${{d.levels.wave_phase}}</b>`;
    if (!pinnedTip) tip.style.display = 'none';
  }}
}}

cv.addEventListener('wheel', e => {{
  e.preventDefault();
  const d = curData();
  if (!d) return;
  const n = d.candles.length;
  const f = e.deltaY > 0 ? 1.25 : 0.80;
  const right = viewStart + viewCount;
  viewCount = Math.max(30, Math.min(n, Math.round(viewCount * f)));
  viewStart = Math.max(0, Math.min(n - viewCount, right - viewCount));
  draw();
}}, {{passive: false}});
cv.addEventListener('mousedown', e => {{ isDrag = true; dragX = e.clientX; downX = e.clientX; downY = e.clientY; dragStart = viewStart; }});
window.addEventListener('mouseup', e => {{
  const wasClick = isDrag && Math.hypot(e.clientX - downX, e.clientY - downY) < 5;
  isDrag = false;
  if (wasClick) {{
    const rect = cv.getBoundingClientRect();
    const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
    if (cx >= 0 && cx <= rect.width && cy >= 0 && cy <= rect.height) {{
      let best = null, bd = 24;
      hitTrades.forEach(h => {{
        const md = Math.min(Math.hypot(cx - h.xe, cy - h.ye), Math.hypot(cx - h.xx, cy - h.yx));
        if (md < bd) {{ bd = md; best = h.t; }}
      }});
      if (best && best.tf && best.tf !== curTF) {{
        hidePinnedTip();
        selectTF(best.tf, best.et);
      }}
    }}
  }}
}});
window.addEventListener('mousemove', e => {{
  const rect = cv.getBoundingClientRect();
  mouseX = e.clientX - rect.left; mouseY = e.clientY - rect.top;
  if (isDrag) {{
    const d = curData();
    if (!d) return;
    const n = d.candles.length;
    const dx = e.clientX - dragX;
    const dBars = Math.round((dx / Math.max(rect.width - 78, 1)) * viewCount);
    viewStart = Math.max(0, Math.min(n - viewCount, dragStart - dBars));
  }}
  draw();
}});

// Native Mobile Touch Gestures: 1-finger pan, 2-finger pinch zoom, tap to inspect trade
cv.addEventListener('touchstart', e => {{
  const d = curData();
  if (!d) return;
  if (e.touches.length === 1) {{
    const t = e.touches[0];
    touchPan = true;
    pinchActive = false;
    touchStartX = t.clientX;
    touchDownX = t.clientX;
    touchDownY = t.clientY;
    touchStartBar = viewStart;
  }} else if (e.touches.length === 2) {{
    e.preventDefault();
    touchPan = false;
    pinchActive = true;
    const t0 = e.touches[0], t1 = e.touches[1];
    pinchDist = Math.max(10, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
    pinchViewCount = viewCount;
    const rect = cv.getBoundingClientRect();
    const midX = (t0.clientX + t1.clientX) * 0.5 - rect.left;
    pinchCenterRatio = Math.max(0, Math.min(1, midX / Math.max(rect.width - 58, 1)));
    pinchAnchorBar = viewStart + pinchCenterRatio * viewCount;
  }}
}}, {{passive: false}});

cv.addEventListener('touchmove', e => {{
  const d = curData();
  if (!d) return;
  const n = d.candles.length;
  const rect = cv.getBoundingClientRect();
  if (pinchActive && e.touches.length === 2) {{
    e.preventDefault();
    const t0 = e.touches[0], t1 = e.touches[1];
    const dist = Math.max(10, Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY));
    const scale = pinchDist / dist;
    viewCount = Math.max(24, Math.min(n, Math.round(pinchViewCount * scale)));
    viewStart = Math.max(0, Math.min(n - viewCount, Math.round(pinchAnchorBar - pinchCenterRatio * viewCount)));
    hidePinnedTip();
    draw();
  }} else if (touchPan && e.touches.length === 1) {{
    e.preventDefault();
    const t = e.touches[0];
    const dx = t.clientX - touchStartX;
    const dBars = Math.round((dx / Math.max(rect.width - 58, 1)) * viewCount);
    viewStart = Math.max(0, Math.min(n - viewCount, touchStartBar - dBars));
    if (Math.hypot(t.clientX - touchDownX, t.clientY - touchDownY) > 10) hidePinnedTip();
    draw();
  }}
}}, {{passive: false}});

cv.addEventListener('touchend', e => {{
  if (e.touches.length === 0) {{
    const wasTap = touchPan && e.changedTouches.length === 1
      && Math.hypot(e.changedTouches[0].clientX - touchDownX, e.changedTouches[0].clientY - touchDownY) < 10;
    if (wasTap) {{
      const rect = cv.getBoundingClientRect();
      const cx = e.changedTouches[0].clientX - rect.left;
      const cy = e.changedTouches[0].clientY - rect.top;
      let best = null, bd = 34;
      hitTrades.forEach(h => {{
        const md = Math.min(Math.hypot(cx - h.xe, cy - h.ye), Math.hypot(cx - h.xx, cy - h.yx));
        if (md < bd) {{ bd = md; best = h.t; }}
      }});
      if (best) {{
        showTradeTooltip(best, cx, cy, true);
      }} else {{
        hidePinnedTip();
        mouseX = cx; mouseY = cy;
        draw();
      }}
    }}
    touchPan = false;
    pinchActive = false;
  }}
}}, {{passive: true}});
window.addEventListener('resize', resize);
(async () => {{
  initControls();
  try {{
    await ensureSymbolLoaded(curSym);
    selectTF(curTF);
  }} catch (_e) {{
    // error already shown in HUD
  }}
  resize();
}})();
</script>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
