"""Multi-timeframe real-time signal scanner:
- Majors (BTC/ETH/SOL/BNB): 1H+4H (主力日内) + 4H+1D (A++狙击)
- Altcoins (ZEC/HYPE/ADA/NEAR/INJ/SUI/WLD/KAITO/DOGE): 15M+1H (山寨短线) + 1H+4H (主力日内) + 4H+1D (A++狙击)
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.data.live_feed import fetch_premium_index, fetch_recent_funding, fetch_recent_klines
from src.data.proxy import get_requests_proxies
from src.strategy.intraday_engine import build_intraday_features, generate_intraday_signals
from src.strategy.risk_manager import size_position

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

console = Console()

DEFAULT_MAJOR_PROFILES = [
    {"label": "1H+4H", "ltf": "1h", "htf": "4h", "role": "主力日内", "recent_bars": 6, "unit": "h", "unit_mult": 1},
    {"label": "4H+1D", "ltf": "4h", "htf": "1d", "role": "A++狙击", "recent_bars": 3, "unit": "h", "unit_mult": 4},
]
DEFAULT_ALT_PROFILES = [
    {"label": "15M+1H", "ltf": "15m", "htf": "1h", "role": "山寨短线", "recent_bars": 6, "unit": "m", "unit_mult": 15},
    {"label": "1H+4H", "ltf": "1h", "htf": "4h", "role": "主力日内", "recent_bars": 6, "unit": "h", "unit_mult": 1},
    {"label": "4H+1D", "ltf": "4h", "htf": "1d", "role": "A++狙击", "recent_bars": 3, "unit": "h", "unit_mult": 4},
]


def _send_webhook(msg: str) -> bool:
    url = os.environ.get("SIGNAL_WEBHOOK_URL", "").strip()
    if not url:
        return False
    try:
        proxies = get_requests_proxies()
        payload = {"content": msg} if "discord" in url else {"msgtype": "text", "text": {"content": msg}}
        resp = requests.post(url, json=payload, proxies=proxies, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as exc:
        console.print(f"[yellow]Webhook send failed: {exc}[/yellow]")
        return False


def send_discord_embeds(embeds: List[Dict[str, Any]], fallback_text: str = "") -> int:
    """Send rich Discord embeds in batches respecting Discord limits (<=10 embeds, <=5500 chars)."""
    url = os.environ.get("SIGNAL_WEBHOOK_URL", "").strip()
    if not url or not embeds:
        return 0
    if "discord" not in url:
        return 1 if (fallback_text and _send_webhook(fallback_text)) else 0

    proxies = get_requests_proxies()
    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_len = 0

    for em in embeds:
        em_len = len(json.dumps(em, ensure_ascii=False))
        if cur and (len(cur) >= 10 or cur_len + em_len > 5500):
            batches.append(cur)
            cur = []
            cur_len = 0
        cur.append(em)
        cur_len += em_len
    if cur:
        batches.append(cur)

    sent = 0
    for idx, batch in enumerate(batches):
        try:
            payload = {"username": "TradeModel 50x Quant", "embeds": batch}
            resp = requests.post(url, json=payload, proxies=proxies, timeout=15)
            resp.raise_for_status()
            sent += 1
            if idx + 1 < len(batches):
                time.sleep(0.6)
        except Exception as exc:
            console.print(f"[yellow]Discord embed batch {idx+1} failed: {exc}[/yellow]")
    return sent


def _log_signal(log_dir: Path, payload: Dict[str, Any]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "signals.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    csv_path = log_dir / "signals.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(payload.keys()))
        if write_header:
            w.writeheader()
        w.writerow(payload)


def get_symbol_profiles(cfg: Dict[str, Any], sym: str, tf_filter: Optional[List[str]] = None) -> Tuple[bool, List[Dict[str, Any]]]:
    primaries = set(cfg.get("symbols", {}).get("primary", []))
    is_major = sym in primaries
    mon = cfg.get("monitoring", {})
    profiles = mon.get("major_profiles", DEFAULT_MAJOR_PROFILES) if is_major else mon.get("altcoin_profiles", DEFAULT_ALT_PROFILES)
    if tf_filter:
        allow = {t.lower() for t in tf_filter}
        profiles = [p for p in profiles if p["ltf"].lower() in allow or p["label"].lower() in allow]
    return is_major, list(profiles)


def _fetch_symbol_bundle(sym: str, need_15m: bool) -> Dict[str, Any]:
    bundle: Dict[str, Any] = {"symbol": sym, "error": None}
    try:
        if need_15m:
            bundle["15m"] = fetch_recent_klines(sym, interval="15m", limit=1000)
        bundle["1h"] = fetch_recent_klines(sym, interval="1h", limit=1000)
        bundle["4h"] = fetch_recent_klines(sym, interval="4h", limit=500)
        bundle["1d"] = fetch_recent_klines(sym, interval="1d", limit=260)
        bundle["funding"] = fetch_recent_funding(sym, limit=120)
        bundle["premium"] = fetch_premium_index(sym)
    except Exception as exc:
        bundle["error"] = str(exc)
    return bundle


def _fmt_tf_badge(sig_dir: int, recent_hit: bool = False) -> str:
    if sig_dir > 0:
        return "[bold green]▲ LONG[/bold green]"
    if sig_dir < 0:
        return "[bold red]▼ SHORT[/bold red]"
    if recent_hit:
        return "[yellow]RECENT[/yellow]"
    return "[dim]WAIT[/dim]"


def _wave_tag(row: pd.Series) -> str:
    dow_s = "BULL" if row["htf_dow_trend"] > 0 else ("BEAR" if row["htf_dow_trend"] < 0 else "RNG")
    wb = int(row["htf_wave_bias"])
    wp = str(row["htf_wave_phase"])
    sign = "+" if wb > 0 else ("-" if wb < 0 else "")
    return f"{dow_s}|{sign}{wp}"


def scan_once(
    cfg: Dict[str, Any],
    symbols: List[str],
    equity: float,
    risk_pct: float,
    leverage: int,
    log_dir: Path,
    seen_keys: Optional[set] = None,
    tf_filter: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    ex = cfg["exchange"]
    rk = dict(cfg["risk"])
    rk["leverage"] = leverage
    rk["risk_per_trade_pct"] = risk_pct
    tp2_rr = float(cfg["strategy"]["exit"]["tp2_rr"])

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    console.print(
        Panel(
            "[bold cyan]多周期监控说明[/bold cyan]\n"
            "• [bold green]4H+1D（A++狙击）[/bold green]：13币全胜、2年均值 PF 2.03、回撤 5.5%，信号最稀缺但单笔质量最高。\n"
            "• [bold yellow]1H+4H（主力日内）[/bold yellow]：13币全胜、1.5x成本全胜、收益与频率最佳平衡点（多币合计约 4+ 笔/天）。\n"
            "• [bold magenta]15M+1H（山寨短线）[/bold magenta]：仅针对 9 个山寨币启用；高波动期抓快单，滑点敏感，[bold red]建议轻仓（0.5%风险）并严格挂 Maker 限价单[/bold red]。",
            title=f"Binance Perpetual MTF Scanner | {now_str} | {len(symbols)} Coins | {leverage}x Isolated | Risk {risk_pct*100:.2f}%",
            border_style="cyan",
        )
    )

    sym_meta: Dict[str, Tuple[bool, List[Dict[str, Any]]]] = {
        sym: get_symbol_profiles(cfg, sym, tf_filter=tf_filter) for sym in symbols
    }

    bundles: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_fetch_symbol_bundle, sym, any(p["ltf"] == "15m" for p in sym_meta[sym][1])): sym
            for sym in symbols
        }
        for fut in as_completed(futs):
            b = fut.result()
            bundles[b["symbol"]] = b

    macro_table = Table(
        title=f"13币多周期总览 (主流: 1H+4H / 4H+1D | 山寨: +15M+1H)",
        show_header=True,
        header_style="bold cyan",
    )
    for col, just in [
        ("Symbol", "left"),
        ("分类", "center"),
        ("Mark Price", "right"),
        ("Fund 8h", "right"),
        ("15M+1H", "center"),
        ("1H+4H", "center"),
        ("4H+1D", "center"),
        ("4H Dow/Wave", "center"),
        ("1D Dow/Wave", "center"),
        ("PDL / PDH", "center"),
    ]:
        macro_table.add_column(col, justify=just)

    new_signals: List[Dict[str, Any]] = []

    for sym in symbols:
        is_major, profiles = sym_meta[sym]
        cat_str = "[cyan]主流[/cyan]" if is_major else "[magenta]山寨[/magenta]"
        b = bundles.get(sym, {})
        if b.get("error"):
            macro_table.add_row(sym, cat_str, "ERR", "-", "-", "-", "-", b["error"][:20], "-", "-")
            continue

        prem = b["premium"]
        df_fund = b["funding"]
        tf_badges = {"15M+1H": "[dim]—(主流关)[/dim]" if is_major else "[dim]—[/dim]", "1H+4H": "[dim]—[/dim]", "4H+1D": "[dim]—[/dim]"}
        h4_wave_str = "-"
        d1_wave_str = "-"
        pd_str = "-"

        for prof in profiles:
            label = prof["label"]
            ltf = prof["ltf"]
            htf = prof["htf"]
            role = prof["role"]
            recent_n = int(prof.get("recent_bars", 6))
            unit = prof.get("unit", "h")
            unit_mult = int(prof.get("unit_mult", 1))

            st_cfg = copy.deepcopy(cfg["strategy"])
            st_cfg["ltf"] = ltf
            st_cfg["htf"] = htf

            feat = build_intraday_features(b[ltf], b[htf], st_cfg, df_funding=df_fund)
            sigs = generate_intraday_signals(feat, st_cfg, rk)

            last_f = feat.iloc[-1]
            last_s = sigs.iloc[-1]
            sig_dir = int(last_s["signal_dir"])

            recent_slice = sigs.iloc[-recent_n:]
            recent_hits = recent_slice.index[recent_slice["signal_dir"] != 0]
            tf_badges[label] = _fmt_tf_badge(sig_dir, recent_hit=(len(recent_hits) > 0))

            if ltf == "1h":
                h4_wave_str = _wave_tag(last_f)
                pdl, pdh = last_f["pdl"], last_f["pdh"]
                if pd.notna(pdl) and pd.notna(pdh):
                    pd_str = f"{pdl:,.2f}/{pdh:,.2f}" if pdh < 1000 else f"{pdl:,.0f}/{pdh:,.0f}"
            elif ltf == "4h":
                d1_wave_str = _wave_tag(last_f)

            for r_idx in recent_hits:
                sr = sigs.loc[r_idx]
                fr = feat.loc[r_idx]
                d = int(sr["signal_dir"])
                entry_p = float(sr["entry_price"])
                sl_p = float(sr["stop_price"])
                slip = float(ex["slippage_map"].get(sym, 0.0003))
                mmr = float(ex["mmr_map"].get(sym, 0.005))
                plan = size_position(
                    equity=equity,
                    direction=d,
                    entry_price=entry_p,
                    stop_price=sl_p,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    max_account_leverage=float(rk["max_account_leverage"]),
                    min_sl_pct=float(rk["min_sl_pct"]),
                    max_sl_pct=float(rk["max_sl_pct"]),
                    entry_fee_rate=float(ex["maker_fee"]),
                    exit_sl_fee_rate=float(ex["taker_fee"]),
                    sl_slippage=slip,
                    mmr=mmr,
                )
                if plan is None:
                    continue

                r_dist = abs(entry_p - sl_p)
                dyn_tp2 = sr["tp2_price"]
                dyn_rr = sr["planned_rr"]
                t_src = str(sr["target_source"])
                if pd.notna(dyn_tp2):
                    tp_p = float(dyn_tp2)
                    rr_val = float(dyn_rr) if pd.notna(dyn_rr) else abs(tp_p - entry_p) / max(r_dist, 1e-12)
                else:
                    tp_p = entry_p + d * tp2_rr * r_dist
                    rr_val = tp2_rr

                bars_ago = int(sigs.index[-1] - r_idx)
                is_active = bars_ago == 0
                status_str = "LIVE_NEW" if is_active else f"RECENT({bars_ago * unit_mult}{unit}前)"
                if ltf == "4h":
                    tier = "A++"
                elif ltf == "15m":
                    tier = "B-15M"
                else:
                    is_aplus = (str(sr["wave_phase"]) == "W3_IMPULSE") or bool(fr["bull_session_sweep"] if d > 0 else fr["bear_session_sweep"])
                    tier = "A+" if is_aplus else "A"

                bar_dt = str(fr["datetime"])
                key = f"{sym}:{label}:{bar_dt}:{d}"
                payload = {
                    "timeframe": label,
                    "tf_desc": role,
                    "status": status_str,
                    "tier": tier,
                    "symbol": sym,
                    "direction": "LONG" if d > 0 else "SHORT",
                    "bar_time_utc": bar_dt,
                    "wave_phase": str(sr["wave_phase"]),
                    "trigger": str(sr["trigger_type"]),
                    "target_source": t_src,
                    "vol_z": round(float(fr["vol_z"]), 2),
                    "limit_entry": round(entry_p, 6 if entry_p < 1 else 4),
                    "stop_loss": round(sl_p, 6 if entry_p < 1 else 4),
                    "sl_pct": round(((sl_p - entry_p) * d / max(abs(entry_p), 1e-12)) * 100.0, 2),
                    "tp_target": round(tp_p, 6 if entry_p < 1 else 4),
                    "tp_pct": round(((tp_p - entry_p) * d / max(abs(entry_p), 1e-12)) * 100.0, 2),
                    "rr": round(rr_val, 2),
                    "est_liq": round(plan.approx_liq_price, 6 if entry_p < 1 else 4),
                    "leverage": leverage,
                    "notional_usd": round(plan.notional, 2),
                    "isolated_margin_usd": round(plan.isolated_margin, 2),
                    "risk_usd": round(plan.risk_usd, 2),
                }
                new_signals.append(payload)

                if is_active and (seen_keys is None or key not in seen_keys):
                    if seen_keys is not None:
                        seen_keys.add(key)
                    _log_signal(log_dir, payload)
                    _send_webhook(
                        f"[{label} {role} | {tier}] {sym} {payload['direction']} Limit @ {payload['limit_entry']} "
                        f"| SL {payload['stop_loss']} ({payload['sl_pct']:+.2f}%) | TP {payload['tp_target']} ({payload['tp_pct']:+.2f}% · {payload['rr']}R · {t_src}) "
                        f"| {leverage}x Margin ${payload['isolated_margin_usd']} | Risk ${payload['risk_usd']}"
                    )
                    print("\a", end="", flush=True)

        mp = prem["mark_price"]
        mp_fmt = f"{mp:,.4f}" if mp < 1 else f"{mp:,.2f}"
        macro_table.add_row(
            sym,
            cat_str,
            mp_fmt,
            f"{prem['funding_rate']*100:+.4f}%",
            tf_badges["15M+1H"],
            tf_badges["1H+4H"],
            tf_badges["4H+1D"],
            h4_wave_str,
            d1_wave_str,
            pd_str,
        )

    console.print(macro_table)

    if new_signals:
        stbl = Table(
            title="可执行 / 近期动态 SL/TP 信号明细 (Maker 限价回踩挂单 · 50x 逐仓)",
            show_header=True,
            header_style="bold yellow",
        )
        for col in ("周期(TF)", "周期定位", "Tier", "Symbol", "Dir", "Status", "Target", "R:R", "Limit Entry", "SL (%)", "Dynamic TP", "Est Liq", "Margin $", "Risk $"):
            stbl.add_column(col, justify="right" if col in ("R:R", "Limit Entry", "SL (%)", "Dynamic TP", "Est Liq", "Margin $", "Risk $") else "center")

        # Sort live signals first, then highest tier
        tier_rank = {"A++": 0, "A+": 1, "A": 2, "B-15M": 3}
        new_signals.sort(key=lambda x: (0 if x["status"] == "LIVE_NEW" else 1, tier_rank.get(x["tier"], 9), x["symbol"]))

        for p in new_signals:
            d_col = "green" if p["direction"] == "LONG" else "red"
            tf_col = "bold green" if p["timeframe"] == "4H+1D" else ("bold yellow" if p["timeframe"] == "1H+4H" else "magenta")
            px_fmt = ",.4f" if p["limit_entry"] < 10 else ",.2f"
            stbl.add_row(
                f"[{tf_col}]{p['timeframe']}[/{tf_col}]",
                p["tf_desc"],
                p["tier"],
                p["symbol"],
                f"[{d_col}]{p['direction']}[/{d_col}]",
                p["status"],
                p["target_source"],
                f"{p['rr']:.2f}R",
                f"{p['limit_entry']:{px_fmt}}",
                f"{p['stop_loss']:{px_fmt}} ({p['sl_pct']:+.2f}%)",
                f"{p['tp_target']:{px_fmt}} ({p['tp_pct']:+.2f}%)",
                f"{p['est_liq']:{px_fmt}}",
                f"${p['isolated_margin_usd']:,.1f}",
                f"${p['risk_usd']:,.1f}",
            )
        console.print(stbl)
    else:
        console.print("[dim]当前监控窗口内暂无新的 Sweep+Absorption 信号（主流 1H+4H/4H+1D，山寨含 15M+1H）。[/dim]")

    if len(symbols) >= 6 and risk_pct > 0.006:
        console.print("[dim]风控提示：当前同时监控 13 个币种，若遇到 BTC 剧烈波动可能多币同向触发，实盘建议将 --risk 设为 0.005（0.5%）或限制总同时持仓风险 ≤ 3%。[/dim]")

    return new_signals


def watch_loop(
    cfg: Dict[str, Any],
    symbols: List[str],
    equity: float,
    risk_pct: float,
    leverage: int,
    log_dir: Path,
    poll_seconds: int = 120,
    tf_filter: Optional[List[str]] = None,
) -> None:
    seen: set = set()
    console.print(
        f"[bold green]Starting MTF live signal watcher[/bold green] | symbols={len(symbols)} coins | "
        f"equity=${equity:,.0f} | risk={risk_pct*100:.2f}% | {leverage}x isolated | poll={poll_seconds}s"
    )
    console.print("[dim]Press Ctrl+C to stop. New live signals are logged to logs/signals.jsonl and logs/signals.csv.[/dim]")
    while True:
        try:
            scan_once(cfg, symbols, equity, risk_pct, leverage, log_dir, seen_keys=seen, tf_filter=tf_filter)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            console.print(f"[red]Scan error: {exc}[/red]")
        time.sleep(poll_seconds)
