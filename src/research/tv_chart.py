"""TradingView-style Multi-Timeframe Interactive HTML & High-Res Static PNG Signal Chart Generator.

Visual convention (TradingView Dark Theme #131722):
  - Long Entry   : Bright green upward triangle (▲)
  - Short Entry  : Bright red downward triangle (▼)
  - Winning Exit : Bright green '+' marker (+X.XXR)
  - Losing Exit  : Bright red '−' marker (-X.XXR)
  - Dynamic SL/TP: Translucent red SL zone & green TP zone (with optional dashed TP1)
  - Timeframes   : 15M+1H (山寨短线, altcoins only) | 1H+4H (主力日内) | 4H+1D (A++狙击)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_static_tv_png(
    symbol: str,
    df_bars: pd.DataFrame,
    trades: List[Dict[str, Any]],
    pending_signals: List[Dict[str, Any]],
    levels: Dict[str, Any],
    out_path: Path,
    lookback_bars: int = 360,
    tf_label: str = "1H+4H",
    tf_desc: str = "主力日内",
) -> None:
    sub = df_bars.iloc[-lookback_bars:].reset_index(drop=True)
    if sub.empty:
        return

    n = len(sub)
    t_min = sub["datetime"].iloc[0]
    t_max = sub["datetime"].iloc[-1]
    dt_to_idx = {ts: i for i, ts in enumerate(sub["datetime"])}

    def _find_idx(ts_val: pd.Timestamp) -> int:
        if ts_val in dt_to_idx:
            return dt_to_idx[ts_val]
        pos = int(sub["datetime"].searchsorted(ts_val, side="left"))
        return min(max(pos, 0), n - 1)

    fig = plt.figure(figsize=(16, 8.8), facecolor="#131722")
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.0], hspace=0.05)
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
    body_h = np.maximum(np.abs(cl - op), (hi.max() - lo.min()) * 0.0008)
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

    p_fmt = ",.4f" if cl[-1] < 10 else ",.2f"
    for lvl_key, lbl, col in [
        ("pdh", "PDH", "#f59e0b"),
        ("pdl", "PDL", "#f59e0b"),
        ("asia_hi", "Asia H", "#38bdf8"),
        ("asia_lo", "Asia L", "#38bdf8"),
    ]:
        val = levels.get(lvl_key)
        if val is not None and not np.isnan(val):
            ax.axhline(val, color=col, ls=":", lw=1.0, alpha=0.65, zorder=1)
            ax.text(n + 1.0, val, f"{lbl} {val:{p_fmt}}", color=col, fontsize=7.5, va="center", fontweight="bold")

    y_span = max(hi.max() - lo.min(), 1e-9)
    pad_px = y_span * 0.025

    win_cnt = 0
    loss_cnt = 0
    sum_r = 0.0
    for tr in trades:
        ent_dt = pd.Timestamp(tr["entry_time"])
        ex_dt = pd.Timestamp(tr["exit_time"])
        if ex_dt < t_min or ent_dt > t_max:
            continue
        i_ent = _find_idx(ent_dt)
        i_ex = max(i_ent, _find_idx(ex_dt))
        d = int(tr["direction"])
        e_px = float(tr["entry_price"])
        sl_px = float(tr["stop_price"])
        tp2_px = float(tr.get("tp2_price", float("nan")))
        if np.isnan(tp2_px):
            tp2_px = e_px + d * 2.0 * abs(e_px - sl_px)
        tp1_px = float(tr.get("tp1_price", float("nan")))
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
        if not np.isnan(tp1_px):
            ax.plot([i_ent, i_ent + w], [tp1_px, tp1_px], color="#26a69a", ls="--", lw=0.7, alpha=0.6)

        line_col = "#00e676" if is_win else "#ff5252"
        ax.plot([i_ent, i_ex], [e_px, ex_px], color=line_col, ls="--", lw=0.9, alpha=0.75, zorder=4)

        if d > 0:
            ax.scatter([i_ent], [lo[i_ent] - pad_px], marker="^", s=110, color="#00e676", edgecolor="#0f172a", linewidth=0.7, zorder=6)
        else:
            ax.scatter([i_ent], [hi[i_ent] + pad_px], marker="v", s=110, color="#ff5252", edgecolor="#0f172a", linewidth=0.7, zorder=6)

        ex_y = hi[i_ex] + pad_px if is_win else lo[i_ex] - pad_px
        if is_win:
            ax.text(i_ex, ex_y, "+", color="#00e676", fontsize=17, fontweight="bold", ha="center", va="center", zorder=7)
            ax.text(i_ex, ex_y + pad_px * 0.9, f"{net_r:+.1f}R", color="#69f0ae", fontsize=7.0, fontweight="bold", ha="center", va="bottom", zorder=7)
        else:
            ax.text(i_ex, ex_y, "−", color="#ff5252", fontsize=19, fontweight="bold", ha="center", va="center", zorder=7)
            ax.text(i_ex, ex_y - pad_px * 0.9, f"{net_r:+.1f}R", color="#ff8a80", fontsize=7.0, fontweight="bold", ha="center", va="top", zorder=7)

    for ps in pending_signals:
        d = int(ps["dir"])
        ep = float(ps["entry_price"])
        sp = float(ps["stop_price"])
        tp = float(ps["tp2_price"])
        i_s = max(n - 6, 0)
        ax.add_patch(mpatches.Rectangle((i_s, min(ep, sp)), 10, abs(ep - sp), facecolor="#ef5350", alpha=0.22, edgecolor="#ff5252", ls="--", lw=0.9, zorder=5))
        ax.add_patch(mpatches.Rectangle((i_s, min(ep, tp)), 10, abs(tp - ep), facecolor="#26a69a", alpha=0.22, edgecolor="#00e676", ls="--", lw=0.9, zorder=5))
        ax.plot([i_s, i_s + 10], [ep, ep], color="#eab308", lw=1.3, ls="-", zorder=6)
        ax.text(i_s + 10.5, ep, f"PENDING {'LONG' if d > 0 else 'SHORT'} {ep:{p_fmt}} ({ps['planned_rr']:.1f}R)", color="#fde047", fontsize=7.5, fontweight="bold", va="center")

    step = max(n // 10, 1)
    ticks = list(range(0, n, step))
    date_fmt = "%m-%d" if tf_label.startswith("4H") else "%m-%d %H:%M"
    ax_v.set_xticks(ticks)
    ax_v.set_xticklabels([sub["datetime"].iloc[i].strftime(date_fmt) for i in ticks], color="#94a3b8", fontsize=8.5)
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

    ax.set_xlim(-2, n + 20)
    ax.set_ylim(lo.min() - y_span * 0.10, hi.max() + y_span * 0.12)
    ax_v.set_ylabel("Vol", color="#787b86", fontsize=8.5)

    htf_tag = tf_label.split("+")[-1] if "+" in tf_label else "4H"
    phase_str = f"{htf_tag} {levels.get('dow', 'RNG')} | {levels.get('wave_phase', 'NONE')}"
    tot = win_cnt + loss_cnt
    wr = (win_cnt / tot * 100.0) if tot else 0.0
    role_tag = f" ({tf_desc})" if tf_desc else ""
    ax.set_title(
        f"{symbol} · {tf_label}{role_tag}   |   Trades: {tot} ({win_cnt}W/{loss_cnt}L, WR {wr:.1f}%, {sum_r:+.1f}R)   |   {phase_str}",
        color="#e2e8f0",
        fontsize=12.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="^", color="w", label="Long Entry (▲)", markerfacecolor="#00e676", markeredgecolor="#0f172a", markersize=10, linestyle="None"),
        plt.Line2D([0], [0], marker="v", color="w", label="Short Entry (▼)", markerfacecolor="#ff5252", markeredgecolor="#0f172a", markersize=10, linestyle="None"),
        plt.Line2D([0], [0], marker="+", color="#00e676", label="Win Exit (+)", markersize=12, markeredgewidth=2.5, linestyle="None"),
        plt.Line2D([0], [0], marker="_", color="#ff5252", label="Loss Exit (-)", markersize=12, markeredgewidth=2.5, linestyle="None"),
        mpatches.Patch(facecolor="#26a69a", alpha=0.35, edgecolor="#26a69a", label="Dynamic TP Zone"),
        mpatches.Patch(facecolor="#ef5350", alpha=0.35, edgecolor="#ef5350", label="Dynamic SL Zone"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", facecolor="#1e222d", edgecolor="#363a45", labelcolor="#d1d4dc", fontsize=8.5, ncol=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#131722")
    plt.close(fig)


def build_interactive_tv_html(payload: Dict[str, Any], out_path: Path) -> None:
    """Write a completely self-contained multi-timeframe TradingView-dark interactive HTML chart."""
    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TradingView MTF Signal Chart — 13 Coins · 15M/1H/4H Dynamic SL/TP</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #131722; color: #d1d4dc; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
  .topbar {{ display: flex; align-items: center; gap: 6px; padding: 7px 12px; background: #1e222d; border-bottom: 1px solid #2a2e39; flex-wrap: wrap; }}
  .brand {{ font-weight: 700; color: #38bdf8; font-size: 13px; margin-right: 4px; }}
  .btn {{ background: #2a2e39; color: #d1d4dc; border: 1px solid #363a45; border-radius: 4px; padding: 3px 8px; font-size: 11.5px; cursor: pointer; }}
  .btn:hover:not(:disabled) {{ background: #363a45; }}
  .btn.active {{ background: #2962ff; border-color: #2962ff; color: #fff; font-weight: 600; }}
  .btn.tf-active {{ background: #16a34a; border-color: #16a34a; color: #fff; font-weight: 700; }}
  .btn.tf-15m.tf-active {{ background: #9333ea; border-color: #9333ea; }}
  .btn.tf-1h.tf-active {{ background: #ca8a04; border-color: #ca8a04; }}
  .btn:disabled {{ opacity: 0.35; cursor: not-allowed; }}
  .sep {{ width: 1px; height: 18px; background: #363a45; margin: 0 3px; }}
  .tf-note {{ width: 100%; background: #181c27; border-bottom: 1px solid #2a2e39; padding: 4px 12px; font-size: 11.5px; color: #94a3b8; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-weight: 700; font-size: 10.5px; margin-right: 4px; }}
  .b-4h {{ background: #14532d; color: #4ade80; }}
  .b-1h {{ background: #422006; color: #facc15; }}
  .b-15m {{ background: #3b0764; color: #d8b4fe; }}
  .legend {{ margin-left: auto; font-size: 11.5px; display: flex; gap: 10px; align-items: center; color: #94a3b8; }}
  .g {{ color: #00e676; font-weight: 700; }}
  .r {{ color: #ff5252; font-weight: 700; }}
  .main {{ flex: 1; display: flex; min-height: 0; }}
  .chart-wrap {{ flex: 1; position: relative; min-width: 0; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: crosshair; }}
  .hud {{ position: absolute; top: 8px; left: 10px; pointer-events: none; font-size: 11.5px; line-height: 1.5; background: rgba(19,23,34,0.86); padding: 5px 9px; border-radius: 4px; border: 1px solid #2a2e39; }}
  .tooltip {{ position: absolute; display: none; pointer-events: none; background: rgba(30,34,45,0.97); border: 1px solid #434651; border-radius: 6px; padding: 9px 11px; font-size: 12px; line-height: 1.45; z-index: 20; min-width: 235px; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }}
  .sidebar {{ width: 295px; background: #1e222d; border-left: 1px solid #2a2e39; display: flex; flex-direction: column; }}
  .sb-head {{ padding: 8px 10px; font-size: 12px; font-weight: 700; border-bottom: 1px solid #2a2e39; color: #e2e8f0; display: flex; justify-content: space-between; }}
  .sb-list {{ flex: 1; overflow-y: auto; }}
  .t-item {{ padding: 7px 10px; border-bottom: 1px solid #262b36; font-size: 11.5px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; }}
  .t-item:hover {{ background: #262b36; }}
  .t-sub {{ color: #848e9c; font-size: 10.5px; margin-top: 2px; }}
</style>
</head>
<body>
<div class="topbar">
  <span class="brand">TV MTF Signals · 50x</span>
  <div id="sym-btns" style="display:flex;gap:4px;flex-wrap:wrap;"></div>
  <div class="sep"></div>
  <div id="tf-btns" style="display:flex;gap:4px;"></div>
  <div class="sep"></div>
  <div id="rng-btns" style="display:flex;gap:4px;">
    <button class="btn" data-bars="168">Short</button>
    <button class="btn active" data-bars="360">Mid</button>
    <button class="btn" data-bars="720">Long</button>
    <button class="btn" data-bars="99999">ALL</button>
  </div>
  <div class="sep"></div>
  <button class="btn active" id="toggle-boxes">SL/TP</button>
  <button class="btn active" id="toggle-lvls">PDH/Asia</button>
</div>
<div class="tf-note">
  <span><span class="badge b-4h">4H+1D</span>A++狙击 (PF 2.03 / 低回撤)</span>
  <span><span class="badge b-1h">1H+4H</span>主力日内 (13币全胜 / 抗1.5x成本)</span>
  <span><span class="badge b-15m">15M+1H</span>山寨短线 (仅山寨启用，建议轻仓Maker挂单)</span>
  <div class="legend">
    <span><span class="g">▲</span>做多</span>
    <span><span class="r">▼</span>做空</span>
    <span><span class="g">+</span>盈利</span>
    <span><span class="r">−</span>亏损</span>
  </div>
</div>
<div class="main">
  <div class="chart-wrap">
    <canvas id="cv"></canvas>
    <div class="hud" id="hud"></div>
    <div class="tooltip" id="tip"></div>
  </div>
  <div class="sidebar">
    <div class="sb-head"><span id="sb-title">信号列表</span><span id="sb-stat"></span></div>
    <div class="sb-list" id="sb-list"></div>
  </div>
</div>

<script>
const DATA = {data_json};
const ALL_TFS = ["15M+1H", "1H+4H", "4H+1D"];
const syms = Object.keys(DATA.symbols);
let curSym = syms[0];
let curTF = "1H+4H";
let viewStart = 0, viewCount = 360;
let showBoxes = true, showLvls = true;
let isDrag = false, dragX = 0, dragStart = 0;
let mouseX = -1, mouseY = -1;
let hitTrades = [];

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const hud = document.getElementById('hud');
const tip = document.getElementById('tip');

function curData() {{
  const sObj = DATA.symbols[curSym];
  if (!sObj.timeframes[curTF]) {{
    curTF = sObj.timeframes["1H+4H"] ? "1H+4H" : Object.keys(sObj.timeframes)[0];
  }}
  return sObj.timeframes[curTF];
}}

function tfBadgeClass(tf) {{
  if (tf === "4H+1D") return "b-4h";
  if (tf === "15M+1H") return "b-15m";
  return "b-1h";
}}

function renderTfButtons() {{
  const box = document.getElementById('tf-btns');
  box.innerHTML = '';
  const avail = DATA.symbols[curSym].timeframes;
  ALL_TFS.forEach(tf => {{
    const b = document.createElement('button');
    const extra = tf === "15M+1H" ? " tf-15m" : (tf === "1H+4H" ? " tf-1h" : "");
    const enabled = !!avail[tf];
    b.className = 'btn' + extra + (enabled && curTF === tf ? ' tf-active' : '');
    b.textContent = tf;
    b.disabled = !enabled;
    b.title = enabled ? (avail[tf].desc || tf) : "仅山寨币启用 15M+1H 短线监控";
    b.onclick = () => {{
      if (!enabled) return;
      curTF = tf;
      renderTfButtons();
      setRange(viewCount);
      buildSidebar();
      draw();
    }};
    box.appendChild(b);
  }});
}}

function initControls() {{
  const sb = document.getElementById('sym-btns');
  syms.forEach((s, i) => {{
    const b = document.createElement('button');
    b.className = 'btn' + (i === 0 ? ' active' : '');
    b.textContent = s.replace('USDT','');
    b.title = s + (DATA.symbols[s].is_major ? ' (主流: 1H+4H / 4H+1D)' : ' (山寨: 15M+1H / 1H+4H / 4H+1D)');
    b.onclick = () => {{
      document.querySelectorAll('#sym-btns .btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      curSym = s;
      if (!DATA.symbols[curSym].timeframes[curTF]) curTF = "1H+4H";
      renderTfButtons();
      setRange(viewCount);
      buildSidebar();
      draw();
    }};
    sb.appendChild(b);
  }});
  document.querySelectorAll('#rng-btns .btn').forEach(b => {{
    b.onclick = () => {{
      document.querySelectorAll('#rng-btns .btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      setRange(parseInt(b.dataset.bars));
      draw();
    }};
  }});
  document.getElementById('toggle-boxes').onclick = (e) => {{
    showBoxes = !showBoxes; e.target.classList.toggle('active', showBoxes); draw();
  }};
  document.getElementById('toggle-lvls').onclick = (e) => {{
    showLvls = !showLvls; e.target.classList.toggle('active', showLvls); draw();
  }};
  renderTfButtons();
}}

function setRange(bars) {{
  const n = curData().candles.length;
  viewCount = Math.min(bars, n);
  viewStart = Math.max(0, n - viewCount);
}}

function buildSidebar() {{
  const d = curData();
  const list = document.getElementById('sb-list');
  list.innerHTML = '';
  const trs = d.trades.slice().reverse();
  const wins = trs.filter(t => t.pnl > 0).length;
  document.getElementById('sb-title').innerHTML = `<span class="badge ${{tfBadgeClass(curTF)}}">${{curTF}}</span>${{curSym.replace('USDT','')}}`;
  document.getElementById('sb-stat').textContent = `${{trs.length}}笔 · WR ${{trs.length ? (wins/trs.length*100).toFixed(0) : 0}}%`;

  (d.pending || []).forEach(p => {{
    const div = document.createElement('div');
    div.className = 't-item';
    div.style.background = '#2a2414';
    const dc = p.dir > 0 ? 'g' : 'r';
    div.innerHTML = `<div><span class="${{dc}}">${{p.dir > 0 ? '▲ LONG' : '▼ SHORT'}}</span> <span style="color:#fde047">[LIVE ${{curTF}}]</span><div class="t-sub">Limit ${{p.entry}} · ${{p.src}}</div></div><div style="text-align:right;color:#fde047"><b>${{p.rr.toFixed(2)}}R</b><div class="t-sub">SL ${{p.sl}}</div></div>`;
    div.onclick = () => {{ setRange(168); draw(); }};
    list.appendChild(div);
  }});
  trs.slice(0, 200).forEach(t => {{
    const div = document.createElement('div');
    div.className = 't-item';
    const win = t.pnl > 0;
    const dc = t.dir > 0 ? 'g' : 'r';
    const rc = win ? 'g' : 'r';
    div.innerHTML = `<div><span class="${{dc}}">${{t.dir > 0 ? '▲' : '▼'}}</span> ${{t.et.slice(5,16)}}<div class="t-sub">[${{curTF}}] ${{t.src}} · 计划${{t.rr.toFixed(2)}}R</div></div><div style="text-align:right"><span class="${{rc}}">${{win ? '+' : '−'}} ${{t.r >= 0 ? '+' : ''}}${{t.r.toFixed(2)}}R</span><div class="t-sub">${{t.pnl >= 0 ? '+' : ''}}$${{t.pnl.toFixed(0)}}</div></div>`;
    div.onclick = () => {{
      const n = d.candles.length;
      viewCount = Math.min(200, n);
      viewStart = Math.max(0, Math.min(n - viewCount, t.ei - Math.floor(viewCount * 0.45)));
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

function fmtPx(p) {{
  return p < 1 ? p.toFixed(4) : (p < 100 ? p.toFixed(3) : p.toFixed(1));
}}

function draw() {{
  const W = cv.parentElement.clientWidth, H = cv.parentElement.clientHeight;
  if (W < 50 || H < 50) return;
  const d = curData();
  const candles = d.candles;
  const n = candles.length;
  const i0 = Math.max(0, Math.min(n - 10, viewStart));
  const cnt = Math.max(15, Math.min(viewCount, n - i0));
  const i1 = i0 + cnt;

  const padR = 76, padB = 26, padT = 14, padL = 6;
  const chartW = W - padL - padR;
  const volH = Math.floor((H - padT - padB) * 0.16);
  const priceH = H - padT - padB - volH - 6;

  ctx.fillStyle = '#131722';
  ctx.fillRect(0, 0, W, H);

  let pMin = Infinity, pMax = -Infinity, vMax = 0;
  for (let i = i0; i < i1; i++) {{
    const c = candles[i];
    if (c[3] < pMin) pMin = c[3];
    if (c[2] > pMax) pMax = c[2];
    if (c[5] > vMax) vMax = c[5];
  }}
  const span = Math.max(pMax - pMin, 1e-9);
  pMin -= span * 0.08;
  pMax += span * 0.10;

  const xOf = i => padL + ((i - i0 + 0.5) / cnt) * chartW;
  const yOf = p => padT + (1 - (p - pMin) / (pMax - pMin)) * priceH;
  const bw = Math.max(1, (chartW / cnt) * 0.68);

  ctx.strokeStyle = '#1e222d'; ctx.lineWidth = 1;
  for (let k = 0; k <= 6; k++) {{
    const y = padT + (k / 6) * priceH;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const pv = pMax - (k / 6) * (pMax - pMin);
    ctx.fillStyle = '#787b86'; ctx.font = '11px sans-serif';
    ctx.fillText(fmtPx(pv), W - padR + 6, y + 4);
  }}
  const tStep = Math.max(1, Math.floor(cnt / 8));
  for (let i = i0; i < i1; i += tStep) {{
    const x = xOf(i);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.fillStyle = '#787b86'; ctx.font = '11px sans-serif';
    ctx.fillText(candles[i][0].slice(5, curTF === "4H+1D" ? 10 : 16), x - 28, H - 8);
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
      ctx.fillStyle = 'rgba(239,83,80,0.14)';
      ctx.fillRect(x1, Math.min(yE, ySL), x2 - x1, Math.abs(ySL - yE));
      ctx.fillStyle = 'rgba(38,166,154,0.14)';
      ctx.fillRect(x1, Math.min(yE, yTP), x2 - x1, Math.abs(yTP - yE));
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
    ctx.font = 'bold 16px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = win ? '#00e676' : '#ff5252';
    ctx.fillText(win ? '+' : '−', xx, yx);
    if (cnt <= 520) {{
      ctx.font = 'bold 9.5px sans-serif';
      ctx.fillStyle = win ? '#69f0ae' : '#ff8a80';
      ctx.fillText((t.r >= 0 ? '+' : '') + t.r.toFixed(1) + 'R', xx, yx + (win ? -11 : 12));
    }}
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    hitTrades.push({{t, xe, ye, xx, yx}});
  }});

  (d.pending || []).forEach(p => {{
    const x1 = xOf(Math.max(i0, n - 5)), x2 = W - padR - 4;
    const yE = yOf(p.entry), yS = yOf(p.sl), yT = yOf(p.tp2);
    ctx.fillStyle = 'rgba(239,83,80,0.18)'; ctx.fillRect(x1, Math.min(yE, yS), x2 - x1, Math.abs(yS - yE));
    ctx.fillStyle = 'rgba(38,166,154,0.18)'; ctx.fillRect(x1, Math.min(yE, yT), x2 - x1, Math.abs(yT - yE));
    ctx.strokeStyle = '#fde047'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x1, yE); ctx.lineTo(x2, yE); ctx.stroke();
    ctx.fillStyle = '#fde047'; ctx.font = 'bold 10.5px sans-serif';
    ctx.fillText(`LIVE [${{curTF}}] ${{p.dir>0?'LONG':'SHORT'}} ${{fmtPx(p.entry)}} (${{p.rr.toFixed(2)}}R)`, x1 + 4, yE - 5);
  }});

  const roleBadge = `<span class="badge ${{tfBadgeClass(curTF)}}">${{curTF}} · ${{d.desc}}</span>`;
  if (mouseX >= padL && mouseX <= W - padR && mouseY >= padT && mouseY <= H - padB) {{
    ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = 'rgba(148,163,184,0.45)';
    ctx.beginPath(); ctx.moveTo(mouseX, padT); ctx.lineTo(mouseX, H - padB); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, mouseY); ctx.lineTo(W - padR, mouseY); ctx.stroke();
    ctx.restore();
    const bi = Math.max(i0, Math.min(i1 - 1, i0 + Math.floor(((mouseX - padL) / chartW) * cnt)));
    const cb = candles[bi];
    hud.innerHTML = `${{roleBadge}} <b>${{curSym}}</b> &nbsp; ${{cb[0]}} &nbsp; O:<b>${{fmtPx(cb[1])}}</b> H:<b>${{fmtPx(cb[2])}}</b> L:<b>${{fmtPx(cb[3])}}</b> C:<b class="${{cb[4]>=cb[1]?'g':'r'}}">${{fmtPx(cb[4])}}</b> &nbsp; HTF: <b>${{d.levels.dow}} | ${{d.levels.wave_phase}}</b>`;
    let best = null, bd = 22;
    hitTrades.forEach(h => {{
      const md = Math.min(Math.hypot(mouseX - h.xe, mouseY - h.ye), Math.hypot(mouseX - h.xx, mouseY - h.yx));
      if (md < bd) {{ bd = md; best = h.t; }}
    }});
    if (best) {{
      const wc = best.pnl > 0 ? 'g' : 'r';
      tip.style.display = 'block';
      tip.style.left = Math.min(W - 255, mouseX + 14) + 'px';
      tip.style.top = Math.max(12, mouseY - 120) + 'px';
      tip.innerHTML = `${{roleBadge}}<br><b class="${{best.dir>0?'g':'r'}}">${{best.dir>0?'▲ LONG':'▼ SHORT'}}</b> · ${{best.trig}} (${{best.phase}})<br>目标形态: <b>${{best.src}}</b> · 动态R:R: <b>${{best.rr.toFixed(2)}}R</b><br>入场: <b>${{fmtPx(best.entry)}}</b> (${{best.et.slice(0,16)}})<br>止损: <b>${{fmtPx(best.sl)}}</b> &nbsp; 止盈: <b>${{fmtPx(best.tp2)}}</b><br>出场: <b>${{fmtPx(best.exit)}}</b> (${{best.reason}})<br>结果: <b class="${{wc}}">${{best.pnl>0?'+':'−'}} ${{best.r>=0?'+':''}}${{best.r.toFixed(2)}}R (${{best.pnl>=0?'+':''}}$${{best.pnl.toFixed(1)}})</b>`;
    }} else {{
      tip.style.display = 'none';
    }}
  }} else {{
    const cb = candles[candles.length - 1];
    hud.innerHTML = `${{roleBadge}} <b>${{curSym}}</b> &nbsp; 最新: ${{cb[0]}} &nbsp; 收盘:<b class="${{cb[4]>=cb[1]?'g':'r'}}">${{fmtPx(cb[4])}}</b> &nbsp; HTF: <b>${{d.levels.dow}} | ${{d.levels.wave_phase}}</b>`;
    tip.style.display = 'none';
  }}
}}

cv.addEventListener('wheel', e => {{
  e.preventDefault();
  const n = curData().candles.length;
  const f = e.deltaY > 0 ? 1.25 : 0.80;
  const right = viewStart + viewCount;
  viewCount = Math.max(30, Math.min(n, Math.round(viewCount * f)));
  viewStart = Math.max(0, Math.min(n - viewCount, right - viewCount));
  draw();
}}, {{passive: false}});
cv.addEventListener('mousedown', e => {{ isDrag = true; dragX = e.clientX; dragStart = viewStart; }});
window.addEventListener('mouseup', () => isDrag = false);
window.addEventListener('mousemove', e => {{
  const rect = cv.getBoundingClientRect();
  mouseX = e.clientX - rect.left; mouseY = e.clientY - rect.top;
  if (isDrag) {{
    const n = curData().candles.length;
    const dx = e.clientX - dragX;
    const dBars = Math.round((dx / Math.max(rect.width - 80, 1)) * viewCount);
    viewStart = Math.max(0, Math.min(n - viewCount, dragStart - dBars));
  }}
  draw();
}});
window.addEventListener('resize', resize);
initControls();
setRange(360);
buildSidebar();
resize();
</script>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
