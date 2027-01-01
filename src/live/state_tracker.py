"""Full-lifecycle stateful tracker for live signals (pending -> filled -> SL/TP updated -> closed).

Designed to run inside GitHub Actions (persisted via compact `state/live_state.json`)
or locally. Strictly causal and idempotent: re-running on the same closed bars emits
zero duplicate events.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.strategy.risk_manager import compute_liq_price, size_position

# Discord embed palette
COLOR_LONG = 0x00E676       # TradingView bright green
COLOR_SHORT = 0xFF5252      # TradingView bright red
COLOR_SL_TP = 0xFFB300      # Amber/gold highlight for SL/TP changes
COLOR_BOARD = 0x2962FF      # TradingView blue for full active overview board
COLOR_MUTED = 0x78909C      # Slate gray for cancel/expired


def _fmt_px(px: float) -> str:
    return f"{px:,.6f}" if abs(px) < 1 else (f"{px:,.4f}" if abs(px) < 10 else f"{px:,.2f}")


def _dir_pct(target_px: float, entry_px: float, direction: int) -> float:
    """Signed directional % distance from entry (+ favorable, - adverse)."""
    return ((target_px - entry_px) * direction / max(abs(entry_px), 1e-12)) * 100.0


def _chunk_lines_to_fields(title_prefix: str, lines: List[str], max_chars: int = 960) -> List[Dict[str, Any]]:
    """Split lines into Discord embed fields safely under the 1024-char limit."""
    if not lines:
        return []
    fields: List[Dict[str, Any]] = []
    buf = ""
    part = 1
    for ln in lines:
        cand = f"{buf}\n{ln}" if buf else ln
        if len(cand) > max_chars and buf:
            name = title_prefix if part == 1 else f"{title_prefix} ({part})"
            fields.append({"name": name, "value": buf, "inline": False})
            buf = ln[:max_chars]
            part += 1
        else:
            buf = cand
    if buf:
        name = title_prefix if part == 1 else f"{title_prefix} ({part})"
        fields.append({"name": name, "value": buf, "inline": False})
    return fields


def advance_symbol_tf_state(
    state_entry: Optional[Dict[str, Any]],
    feat_df: pd.DataFrame,
    sigs_df: pd.DataFrame,
    cfg: Dict[str, Any],
    symbol: str,
    tf_label: str,
    role: str,
    tier_fn: Callable[[pd.Series, pd.Series, int], str],
    equity: float,
    risk_pct: float,
    leverage: int,
    scan_new_signals: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Advance one `(symbol, tf_label)` state machine over any newly closed bars.

    Returns `(updated_state_entry, events_list)`.
    """
    if feat_df.empty or sigs_df.empty:
        return state_entry or {"last_processed_open_time": 0, "pending": None, "position": None}, []

    ex = cfg["exchange"]
    rk = cfg["risk"]
    st = cfg["strategy"]
    exit_cfg = st["exit"]
    entry_cfg = st["entry"]

    maker_fee = float(ex["maker_fee"])
    taker_fee = float(ex["taker_fee"])
    slippage = float(ex["slippage_map"].get(symbol, 0.0003))
    mmr = float(ex["mmr_map"].get(symbol, 0.005))
    min_sl_pct = float(rk["min_sl_pct"])
    max_sl_pct = float(rk["max_sl_pct"])
    max_acct_lev = float(rk["max_account_leverage"])

    limit_expiry = int(entry_cfg.get("limit_expiry_bars", 4))
    max_hold_bars = int(exit_cfg.get("max_hold_bars", 48))
    trail_mode = exit_cfg.get("trail_mode", "chandelier")
    trail_atr_mult = float(exit_cfg.get("trail_atr_mult", 2.0))
    trail_activate_r = float(exit_cfg.get("trail_activate_r", 0.0))
    exit_mode = exit_cfg.get("mode", "dynamic_partial_trail")
    tp2_rr_fallback = float(exit_cfg.get("tp2_rr", 2.0))

    entry = dict(state_entry) if state_entry else {}
    last_ts = int(entry.get("last_processed_open_time", 0))
    pending: Optional[Dict[str, Any]] = dict(entry["pending"]) if entry.get("pending") else None
    pos: Optional[Dict[str, Any]] = dict(entry["position"]) if entry.get("position") else None
    events: List[Dict[str, Any]] = []

    open_times = feat_df["open_time"].to_numpy(dtype=np.int64)
    latest_open_time = int(open_times[-1])
    latest_close = float(feat_df["close"].iloc[-1])

    # On first boot (no prior state), start from the latest closed bar to avoid flooding old alerts
    if last_ts <= 0:
        bar_indices = [len(feat_df) - 1]
    else:
        bar_indices = [int(i) for i in np.where(open_times > last_ts)[0]]

    # Clear transient per-run flags before processing new bars
    if pos is not None:
        pos["sl_changed_this_bar"] = False
        pos["tp_changed_this_bar"] = False

    if not bar_indices:
        # Still refresh live price metrics for the full overview board
        if pos is not None:
            d = int(pos["dir"])
            r_dist = max(float(pos["risk_dist"]), 1e-12)
            pos["last_price"] = latest_close
            pos["unrealized_r"] = round(((latest_close - float(pos["entry_price"])) * d) / r_dist, 2)
        if pending is not None:
            pending["last_price"] = latest_close
            pending["distance_to_fill_pct"] = round(((latest_close - float(pending["entry_price"])) / max(float(pending["entry_price"]), 1e-12)) * 100.0, 2)
            pending["expiry_remaining"] = max(0, limit_expiry - int(pending.get("age_bars", 0)))
        return {
            "last_processed_open_time": last_ts,
            "pending": pending,
            "position": pos,
        }, []

    for i in bar_indices:
        fr = feat_df.iloc[i]
        sr = sigs_df.iloc[i]
        b_open_t = int(fr["open_time"])
        b_dt = str(fr["datetime"])[:16]
        b_op = float(fr["open"])
        b_h = float(fr["high"])
        b_l = float(fr["low"])
        b_c = float(fr["close"])
        b_atr = float(fr["atr"]) if "atr" in fr.index and pd.notna(fr["atr"]) else 0.0
        sw_sh = float(fr["ltf_last_sh"]) if "ltf_last_sh" in fr.index and pd.notna(fr["ltf_last_sh"]) else float("nan")
        sw_sl = float(fr["ltf_last_sl"]) if "ltf_last_sl" in fr.index and pd.notna(fr["ltf_last_sl"]) else float("nan")
        is_latest_bar = i == len(feat_df) - 1

        # 1. Pending limit order lifecycle
        if pending is not None and pos is None:
            pending["age_bars"] = int(pending.get("age_bars", 0)) + 1
            d = int(pending["dir"])
            ent_px = float(pending["entry_price"])
            sl_px = float(pending["stop_price"])

            if pending["age_bars"] > limit_expiry:
                events.append({
                    "event": "ORDER_EXPIRED",
                    "symbol": symbol,
                    "tf": tf_label,
                    "role": role,
                    "tier": pending["tier"],
                    "direction": "LONG" if d > 0 else "SHORT",
                    "bar_time": b_dt,
                    "entry_price": ent_px,
                    "stop_price": sl_px,
                    "tp_price": float(pending["tp2_price"]),
                })
                pending = None
            elif (d > 0 and b_l <= sl_px) or (d < 0 and b_h >= sl_px):
                events.append({
                    "event": "ORDER_CANCELLED",
                    "symbol": symbol,
                    "tf": tf_label,
                    "role": role,
                    "tier": pending["tier"],
                    "direction": "LONG" if d > 0 else "SHORT",
                    "bar_time": b_dt,
                    "entry_price": ent_px,
                    "stop_price": sl_px,
                    "tp_price": float(pending["tp2_price"]),
                    "reason": "PRE_FILL_SL_INVALIDATED",
                })
                pending = None
            elif (d > 0 and b_l < ent_px) or (d < 0 and b_h > ent_px):
                plan = size_position(
                    equity=equity,
                    direction=d,
                    entry_price=ent_px,
                    stop_price=sl_px,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    max_account_leverage=max_acct_lev,
                    min_sl_pct=min_sl_pct,
                    max_sl_pct=max_sl_pct,
                    entry_fee_rate=maker_fee,
                    exit_sl_fee_rate=taker_fee,
                    sl_slippage=slippage,
                    mmr=mmr,
                )
                r_dist = abs(ent_px - sl_px)
                risk_usd = plan.risk_usd if plan else equity * risk_pct
                margin_usd = plan.isolated_margin if plan else (risk_usd / max(r_dist / max(ent_px, 1e-12), 1e-6)) / leverage
                notional = plan.notional if plan else margin_usd * leverage
                qty = notional / max(ent_px, 1e-12)
                tp2_val = float(pending["tp2_price"])
                pos = {
                    "dir": d,
                    "tier": pending["tier"],
                    "target_source": pending["target_source"],
                    "wave_phase": pending["wave_phase"],
                    "planned_rr": float(pending["planned_rr"]),
                    "entry_price": ent_px,
                    "init_sl": sl_px,
                    "cur_sl": sl_px,
                    "last_old_sl": sl_px,
                    "sl_move_count": 0,
                    "sl_changed_this_bar": False,
                    "init_tp": tp2_val,
                    "cur_tp": tp2_val,
                    "tp2_price": tp2_val,
                    "tp_changed_this_bar": False,
                    "risk_dist": r_dist,
                    "qty": qty,
                    "notional": notional,
                    "isolated_margin": margin_usd,
                    "risk_usd": risk_usd,
                    "entry_time": b_dt,
                    "entry_open_time": b_open_t,
                    "bars_held": 0,
                    "mfe_r": 0.0,
                    "best_px": ent_px,
                    "last_price": b_c,
                    "unrealized_r": round(((b_c - ent_px) * d) / max(r_dist, 1e-12), 2),
                    "trail_active": False,
                    "filled_this_bar": True,
                }
                events.append({
                    "event": "ORDER_FILLED",
                    "symbol": symbol,
                    "tf": tf_label,
                    "role": role,
                    "tier": pos["tier"],
                    "direction": "LONG" if d > 0 else "SHORT",
                    "bar_time": b_dt,
                    "entry_price": ent_px,
                    "stop_price": sl_px,
                    "tp_price": tp2_val,
                    "rr": float(pos["planned_rr"]),
                    "target_source": pos["target_source"],
                    "est_liq": round(compute_liq_price(ent_px, d, leverage, mmr), 6),
                    "isolated_margin": round(margin_usd, 2),
                })
                pending = None

                # Conservative fill-bar SL check
                if (d > 0 and b_l <= pos["cur_sl"]) or (d < 0 and b_h >= pos["cur_sl"]):
                    fill_sl = pos["cur_sl"] * (1.0 - slippage) if d > 0 else pos["cur_sl"] * (1.0 + slippage)
                    gross = d * pos["qty"] * (fill_sl - pos["entry_price"])
                    fees = pos["notional"] * maker_fee + pos["qty"] * fill_sl * taker_fee
                    net = gross - fees
                    events.append({
                        "event": "POSITION_CLOSED",
                        "symbol": symbol,
                        "tf": tf_label,
                        "role": role,
                        "tier": pos["tier"],
                        "direction": "LONG" if d > 0 else "SHORT",
                        "bar_time": b_dt,
                        "entry_price": pos["entry_price"],
                        "exit_price": fill_sl,
                        "reason": "SL_FILL_BAR",
                        "r_multiple": round(net / max(pos["risk_usd"], 1e-9), 2),
                        "margin_roi_pct": round(net / max(pos["isolated_margin"], 1e-9) * 100.0, 1),
                        "bars_held": 0,
                    })
                    pos = None

        # 2. Active position lifecycle
        if pos is not None and not pos.pop("filled_this_bar", False):
            d = int(pos["dir"])
            r_dist = max(float(pos["risk_dist"]), 1e-12)
            pos["bars_held"] = int(pos.get("bars_held", 0)) + 1

            if d > 0:
                pos["mfe_r"] = max(float(pos["mfe_r"]), (b_h - pos["entry_price"]) / r_dist)
            else:
                pos["mfe_r"] = max(float(pos["mfe_r"]), (pos["entry_price"] - b_l) / r_dist)

            liq_px = compute_liq_price(float(pos["entry_price"]), d, leverage, mmr)
            gap_liq = (d > 0 and b_op <= liq_px) or (d < 0 and b_op >= liq_px)
            liq_before_sl = (d > 0 and liq_px >= pos["cur_sl"]) or (d < 0 and liq_px <= pos["cur_sl"])
            wick_liq = (d > 0 and b_l <= liq_px) or (d < 0 and b_h >= liq_px)

            closed_reason: Optional[str] = None
            exit_px = b_c
            exit_is_maker = False

            if gap_liq or (wick_liq and liq_before_sl):
                closed_reason = "LIQUIDATION"
                exit_px = liq_px
            elif (d > 0 and b_l <= pos["cur_sl"]) or (d < 0 and b_h >= pos["cur_sl"]):
                closed_reason = "TRAIL_STOP" if pos.get("trail_active") else "SL"
                exit_px = pos["cur_sl"] * (1.0 - slippage) if d > 0 else pos["cur_sl"] * (1.0 + slippage)
            elif (d > 0 and b_h >= pos["tp2_price"]) or (d < 0 and b_l <= pos["tp2_price"]):
                closed_reason = "TP2"
                exit_px = float(pos["tp2_price"])
                exit_is_maker = True
            elif pos["bars_held"] >= max_hold_bars:
                closed_reason = "TIME_EXIT"
                exit_px = b_c * (1.0 - slippage) if d > 0 else b_c * (1.0 + slippage)

            if closed_reason is not None:
                if closed_reason == "LIQUIDATION":
                    net = -pos["isolated_margin"]
                else:
                    gross = d * pos["qty"] * (exit_px - pos["entry_price"])
                    exit_fee_rate = maker_fee if exit_is_maker else taker_fee
                    fees = pos["notional"] * maker_fee + pos["qty"] * exit_px * exit_fee_rate
                    net = gross - fees
                events.append({
                    "event": "POSITION_CLOSED",
                    "symbol": symbol,
                    "tf": tf_label,
                    "role": role,
                    "tier": pos["tier"],
                    "direction": "LONG" if d > 0 else "SHORT",
                    "bar_time": b_dt,
                    "entry_price": float(pos["entry_price"]),
                    "exit_price": float(exit_px),
                    "reason": closed_reason,
                    "r_multiple": round(net / max(pos["risk_usd"], 1e-9), 2),
                    "margin_roi_pct": round(net / max(pos["isolated_margin"], 1e-9) * 100.0, 1),
                    "bars_held": int(pos["bars_held"]),
                })
                pos = None
            elif exit_mode == "dynamic_partial_trail":
                pos["best_px"] = max(float(pos["best_px"]), b_h) if d > 0 else min(float(pos["best_px"]), b_l)
                was_active = bool(pos.get("trail_active", False))
                if not was_active and trail_activate_r > 0 and float(pos["mfe_r"]) >= trail_activate_r:
                    pos["trail_active"] = True

                if pos.get("trail_active"):
                    cand_sl = float("nan")
                    if trail_mode == "swing":
                        cand_sl = sw_sl if d > 0 else sw_sh
                    elif b_atr > 0:
                        cand_sl = float(pos["best_px"]) - d * trail_atr_mult * b_atr

                    old_sl = float(pos["cur_sl"])
                    improved = (
                        not np.isnan(cand_sl)
                        and (
                            (d > 0 and cand_sl > old_sl and cand_sl < b_c)
                            or (d < 0 and cand_sl < old_sl and cand_sl > b_c)
                        )
                    )
                    if improved:
                        move_pct = abs(cand_sl - old_sl) / max(float(pos["entry_price"]), 1e-12)
                        if (not was_active) or move_pct >= 0.0008:
                            pos["last_old_sl"] = old_sl
                            pos["cur_sl"] = float(cand_sl)
                            pos["sl_move_count"] = int(pos.get("sl_move_count", 0)) + 1
                            pos["sl_changed_this_bar"] = True
                            locked_r = ((cand_sl - float(pos["entry_price"])) * d) / r_dist
                            events.append({
                                "event": "SL_TP_UPDATED",
                                "symbol": symbol,
                                "tf": tf_label,
                                "role": role,
                                "tier": pos["tier"],
                                "direction": "LONG" if d > 0 else "SHORT",
                                "bar_time": b_dt,
                                "entry_price": float(pos["entry_price"]),
                                "current_price": b_c,
                                "old_sl": old_sl,
                                "new_sl": float(cand_sl),
                                "sl_change_pct": round(move_pct * 100.0, 2),
                                "sl_move_count": int(pos["sl_move_count"]),
                                "tp_price": float(pos["tp2_price"]),
                                "tp_changed": False,
                                "locked_r": round(locked_r, 2),
                                "mfe_r": round(float(pos["mfe_r"]), 2),
                                "activated": not was_active,
                            })

        # 3. Check for new signal ONLY on the latest closed bar when idle & allowed by cadence
        if is_latest_bar and scan_new_signals and pos is None and pending is None:
            sd = int(sr["signal_dir"])
            if sd != 0 and pd.notna(sr["entry_price"]) and pd.notna(sr["stop_price"]):
                ent_px = float(sr["entry_price"])
                sl_px = float(sr["stop_price"])
                plan = size_position(
                    equity=equity,
                    direction=sd,
                    entry_price=ent_px,
                    stop_price=sl_px,
                    risk_pct=risk_pct,
                    leverage=leverage,
                    max_account_leverage=max_acct_lev,
                    min_sl_pct=min_sl_pct,
                    max_sl_pct=max_sl_pct,
                    entry_fee_rate=maker_fee,
                    exit_sl_fee_rate=taker_fee,
                    sl_slippage=slippage,
                    mmr=mmr,
                )
                if plan is not None:
                    r_dist = abs(ent_px - sl_px)
                    tp2_px = float(sr["tp2_price"]) if pd.notna(sr["tp2_price"]) else (ent_px + sd * tp2_rr_fallback * r_dist)
                    rr_val = float(sr["planned_rr"]) if pd.notna(sr["planned_rr"]) else abs(tp2_px - ent_px) / max(r_dist, 1e-12)
                    t_src = str(sr["target_source"])
                    tier = tier_fn(sr, fr, sd)
                    pending = {
                        "dir": sd,
                        "tier": tier,
                        "entry_price": ent_px,
                        "stop_price": sl_px,
                        "tp2_price": tp2_px,
                        "planned_rr": round(rr_val, 2),
                        "target_source": t_src,
                        "wave_phase": str(sr["wave_phase"]),
                        "placed_open_time": b_open_t,
                        "placed_time": b_dt,
                        "age_bars": 0,
                        "last_price": b_c,
                        "distance_to_fill_pct": round(((b_c - ent_px) / max(ent_px, 1e-12)) * 100.0, 2),
                        "expiry_remaining": limit_expiry,
                    }
                    events.append({
                        "event": "NEW_SIGNAL",
                        "symbol": symbol,
                        "tf": tf_label,
                        "role": role,
                        "tier": tier,
                        "direction": "LONG" if sd > 0 else "SHORT",
                        "bar_time": b_dt,
                        "entry_price": ent_px,
                        "current_price": b_c,
                        "stop_price": sl_px,
                        "sl_pct": round(plan.sl_pct * 100.0, 2),
                        "tp_price": tp2_px,
                        "rr": round(rr_val, 2),
                        "target_source": t_src,
                        "est_liq": round(plan.approx_liq_price, 6),
                        "leverage": leverage,
                        "isolated_margin": round(plan.isolated_margin, 2),
                        "risk_usd": round(plan.risk_usd, 2),
                        "expiry_bars": limit_expiry,
                    })

    # Refresh live mark/close stats for the full active overview board
    if pos is not None:
        d = int(pos["dir"])
        r_dist = max(float(pos["risk_dist"]), 1e-12)
        pos["last_price"] = latest_close
        pos["unrealized_r"] = round(((latest_close - float(pos["entry_price"])) * d) / r_dist, 2)
    if pending is not None:
        pending["last_price"] = latest_close
        pending["distance_to_fill_pct"] = round(((latest_close - float(pending["entry_price"])) / max(float(pending["entry_price"]), 1e-12)) * 100.0, 2)
        pending["expiry_remaining"] = max(0, limit_expiry - int(pending.get("age_bars", 0)))

    return {
        "last_processed_open_time": latest_open_time,
        "pending": pending,
        "position": pos,
    }, events


def build_discord_embeds(
    events: List[Dict[str, Any]],
    entries: Dict[str, Any],
    now_utc_str: str,
    pages_url: str = "",
    send_test_msg: bool = False,
) -> List[Dict[str, Any]]:
    """Build polished TradingView-style Discord embeds for events + FULL active signal board."""
    embeds: List[Dict[str, Any]] = []

    # Collect ALL active OPEN positions and PENDING limit orders across all tracked pairs
    open_items: List[Tuple[str, str, Dict[str, Any]]] = []
    pending_items: List[Tuple[str, str, Dict[str, Any]]] = []
    for key, val in sorted(entries.items()):
        if ":" not in key:
            continue
        sym, tf = key.split(":", 1)
        if val.get("position"):
            open_items.append((sym, tf, val["position"]))
        elif val.get("pending"):
            pending_items.append((sym, tf, val["pending"]))

    # 1. Optional上线/测试心跳卡片
    if send_test_msg:
        desc = (
            f"• 数据源: `data-api.binance.vision`（全 13 币，无地区限制）\n"
            f"• 节奏: 山寨币 `15m` / 主流币 `1h`（每次展示**全部**活跃信号）\n"
            f"• 当前统计: 🔥 持仓中 `{len(open_items)}` | ⏳ 挂单中 `{len(pending_items)}` | 本轮事件 `{len(events)}`"
        )
        if pages_url:
            desc += f"\n• 📈 **[打开实时交互 TradingView 图表]({pages_url})**"
        embeds.append({
            "title": "✅ TradeModel 50x 量化监控运行正常",
            "description": desc,
            "color": COLOR_BOARD,
            "footer": {"text": f"{now_utc_str} · Discord Rich Embed 已升级"},
        })

    # 2. Highest priority: Dedicated Amber/Gold SL/TP change highlight cards!
    sltp_events = [e for e in events if e["event"] == "SL_TP_UPDATED"]
    other_events = [e for e in events if e["event"] != "SL_TP_UPDATED"]

    for ev in sltp_events:
        d = 1 if ev["direction"] == "LONG" else -1
        ep = float(ev["entry_price"])
        old_sl_pct = _dir_pct(float(ev["old_sl"]), ep, d)
        new_sl_pct = _dir_pct(float(ev["new_sl"]), ep, d)
        tp_pct = _dir_pct(float(ev["tp_price"]), ep, d)
        reason_tag = "激活吊灯追踪止损 (+1.2R 达标)" if ev.get("activated") else f"第 {ev.get('sl_move_count', 1)} 次单调收紧 SL"
        tp_txt = (
            f"维持原 TP `{_fmt_px(ev['tp_price'])}` (`{tp_pct:+.2f}%`)"
            if not ev.get("tp_changed")
            else f"TP 已更新 → `{_fmt_px(ev['tp_price'])}` (`{tp_pct:+.2f}%`)"
        )
        dir_icon = "▲ LONG" if ev["direction"] == "LONG" else "▼ SHORT"
        embeds.append({
            "title": f"🚨🔄 SL/TP 动态调整提醒 · {ev['symbol']} {dir_icon}",
            "description": f"**[{ev['tf']} {ev['role']} · {ev['tier']}]** · {reason_tag}",
            "color": COLOR_SL_TP,
            "fields": [
                {"name": "止损变更 (SL)", "value": f"`{_fmt_px(ev['old_sl'])}` (`{old_sl_pct:+.2f}%`) → **`{_fmt_px(ev['new_sl'])}`** (`{new_sl_pct:+.2f}%`)\n调整幅度: `{ev.get('sl_change_pct', 0):.2f}%`", "inline": True},
                {"name": "保护收益", "value": f"锁定 **`{ev['locked_r']:+.2f}R`**\n最高 MFE: `{ev['mfe_r']:.2f}R`", "inline": True},
                {"name": "止盈状态 (TP)", "value": tp_txt, "inline": True},
                {"name": "入场价 / 现价", "value": f"入场 `{_fmt_px(ev['entry_price'])}` · 现价 `{_fmt_px(ev.get('current_price', ev['entry_price']))}`", "inline": False},
            ],
            "footer": {"text": f"{ev['bar_time']} UTC · 请同步检查交易所止损单"},
        })

    # 3. Other lifecycle event cards (NEW_SIGNAL, ORDER_FILLED, POSITION_CLOSED, CANCELLED/EXPIRED)
    for ev in other_events:
        kind = ev["event"]
        is_long = ev["direction"] == "LONG"
        d = 1 if is_long else -1
        dir_icon = "▲ LONG" if is_long else "▼ SHORT"
        sub = f"**[{ev['tf']} {ev['role']} · {ev['tier']}]**"

        if kind == "NEW_SIGNAL":
            ep = float(ev["entry_price"])
            sl_pct = _dir_pct(float(ev["stop_price"]), ep, d)
            tp_pct = _dir_pct(float(ev["tp_price"]), ep, d)
            embeds.append({
                "title": f"🆕 新信号挂单 · {ev['symbol']} {dir_icon}",
                "description": f"{sub} · 目标形态: `{ev['target_source']}` · 预计 **`{ev['rr']:.2f}R`**",
                "color": COLOR_LONG if is_long else COLOR_SHORT,
                "fields": [
                    {"name": "Maker 限价入场", "value": f"**`{_fmt_px(ev['entry_price'])}`**\n现价 `{_fmt_px(ev.get('current_price', ev['entry_price']))}`", "inline": True},
                    {"name": "止损 (SL)", "value": f"`{_fmt_px(ev['stop_price'])}`\n(`{sl_pct:+.2f}%`)", "inline": True},
                    {"name": "动态止盈 (TP)", "value": f"`{_fmt_px(ev['tp_price'])}`\n(`{tp_pct:+.2f}%` · `{ev['rr']:.2f}R`)", "inline": True},
                    {"name": "50x 逐仓风控", "value": f"保证金 `${ev['isolated_margin']:,.1f}` · 风险 `${ev['risk_usd']:,.1f}` · 预估强平 `{_fmt_px(ev['est_liq'])}` · 有效 `{ev.get('expiry_bars', 4)}根`", "inline": False},
                ],
                "footer": {"text": f"{ev['bar_time']} UTC · 仅挂 Maker 限价单"},
            })
        elif kind == "ORDER_FILLED":
            ep = float(ev["entry_price"])
            sl_pct = _dir_pct(float(ev["stop_price"]), ep, d)
            tp_pct = _dir_pct(float(ev["tp_price"]), ep, d)
            embeds.append({
                "title": f"✅ 限价已成交进场 · {ev['symbol']} {dir_icon}",
                "description": f"{sub} · 目标: `{ev['target_source']}` (`{ev['rr']:.2f}R`)",
                "color": COLOR_LONG if is_long else COLOR_SHORT,
                "fields": [
                    {"name": "成交均价", "value": f"**`{_fmt_px(ev['entry_price'])}`**", "inline": True},
                    {"name": "初始 SL", "value": f"`{_fmt_px(ev['stop_price'])}`\n(`{sl_pct:+.2f}%`)", "inline": True},
                    {"name": "动态 TP", "value": f"`{_fmt_px(ev['tp_price'])}`\n(`{tp_pct:+.2f}%`)", "inline": True},
                ],
                "footer": {"text": f"{ev['bar_time']} UTC · 保证金 ${ev['isolated_margin']:,.1f} · 强平 {_fmt_px(ev['est_liq'])}"},
            })
        elif kind == "POSITION_CLOSED":
            win = ev["r_multiple"] >= 0
            icon = "🟢" if win else "🔴"
            move_pct = _dir_pct(float(ev["exit_price"]), float(ev["entry_price"]), d)
            embeds.append({
                "title": f"{icon} 仓位出场 ({ev['reason']}) · {ev['symbol']} {dir_icon}",
                "description": f"{sub} · 持仓 `{ev['bars_held']} 根K线`",
                "color": COLOR_LONG if win else COLOR_SHORT,
                "fields": [
                    {"name": "入场 → 出场", "value": f"`{_fmt_px(ev['entry_price'])}` → **`{_fmt_px(ev['exit_price'])}`**\n价差: **`{move_pct:+.2f}%`**", "inline": True},
                    {"name": "净盈亏 (R)", "value": f"**`{ev['r_multiple']:+.2f}R`**", "inline": True},
                    {"name": "50x 保证金 ROI", "value": f"**`{ev['margin_roi_pct']:+.1f}%`**", "inline": True},
                ],
                "footer": {"text": f"{ev['bar_time']} UTC · 已扣除双边手续费与滑点"},
            })
        elif kind in ("ORDER_CANCELLED", "ORDER_EXPIRED"):
            lbl = "挂单取消 (提前破SL)" if kind == "ORDER_CANCELLED" else "挂单超时过期"
            embeds.append({
                "title": f"{'⚪' if kind == 'ORDER_CANCELLED' else '⌛'} {lbl} · {ev['symbol']} {dir_icon}",
                "description": f"{sub} · 原挂单 `{_fmt_px(ev['entry_price'])}` | SL `{_fmt_px(ev['stop_price'])}` | TP `{_fmt_px(ev['tp_price'])}`",
                "color": COLOR_MUTED,
                "footer": {"text": f"{ev['bar_time']} UTC"},
            })

    # 4. FULL Active Signals Overview Board — grouped cleanly by dedicated TIMEFRAME ROW!
    if open_items or pending_items or send_test_msg:
        board_fields: List[Dict[str, Any]] = []
        tf_order = ("4H+1D", "1H+4H", "15M+1H")
        tf_icons = {"4H+1D": "🟦 4H+1D (A++狙击)", "1H+4H": "🟨 1H+4H (主力日内)", "15M+1H": "🟪 15M+1H (山寨短线)"}

        for tf_k in tf_order:
            tf_lines: List[str] = []
            for sym, tf, p in open_items:
                if tf != tf_k:
                    continue
                d = int(p["dir"])
                d_ico = "▲" if d > 0 else "▼"
                d_lbl = "LONG" if d > 0 else "SHORT"
                ep = float(p["entry_price"])
                cur_sl = float(p["cur_sl"])
                init_sl = float(p.get("init_sl", cur_sl))
                sl_pct = _dir_pct(cur_sl, ep, d)
                tp_pct = _dir_pct(float(p["tp2_price"]), ep, d)
                sl_tag = ""
                if p.get("sl_changed_this_bar"):
                    old_sl_v = float(p.get("last_old_sl", init_sl))
                    sl_tag = f" ⚡**本轮SL已改**(`{_fmt_px(old_sl_v)}`→`{_fmt_px(cur_sl)}`)"
                elif int(p.get("sl_move_count", 0)) > 0:
                    sl_tag = f" ⚡SL已移(`{_fmt_px(init_sl)}`→`{_fmt_px(cur_sl)}`)"
                tp_tag = " ⚡TP已改" if p.get("tp_changed_this_bar") else ""
                ur = float(p.get("unrealized_r", 0.0))
                lp = float(p.get("last_price", ep))
                float_pct = _dir_pct(lp, ep, d)
                tf_lines.append(
                    f"🔥 **{d_ico} {sym}** `{p.get('tier', '')}` {d_lbl} | 浮盈 **`{ur:+.2f}R` (`{float_pct:+.2f}%`)** (MFE `{float(p.get('mfe_r', 0)):.2f}R`)\n"
                    f"└ 入场 `{_fmt_px(ep)}` · 现 `{_fmt_px(lp)}` | SL `{_fmt_px(cur_sl)}` (`{sl_pct:+.2f}%`){sl_tag} | TP `{_fmt_px(p['tp2_price'])}` (`{tp_pct:+.2f}%`){tp_tag} | `{p.get('bars_held', 0)}根`"
                )
            for sym, tf, p in pending_items:
                if tf != tf_k:
                    continue
                d = int(p["dir"])
                d_ico = "▲" if d > 0 else "▼"
                d_lbl = "LONG" if d > 0 else "SHORT"
                ep = float(p["entry_price"])
                lp = float(p.get("last_price", ep))
                sl_pct = _dir_pct(float(p["stop_price"]), ep, d)
                tp_pct = _dir_pct(float(p["tp2_price"]), ep, d)
                dist = float(p.get("distance_to_fill_pct", 0.0))
                rem = int(p.get("expiry_remaining", 0))
                tf_lines.append(
                    f"⏳ **{d_ico} {sym}** `{p.get('tier', '')}` {d_lbl} | **`{float(p.get('planned_rr', 2.0)):.2f}R`** `{p.get('target_source', '')}`\n"
                    f"└ 限价 `{_fmt_px(ep)}` (距现 `{dist:+.2f}%`) | SL `{_fmt_px(p['stop_price'])}` (`{sl_pct:+.2f}%`) | TP `{_fmt_px(p['tp2_price'])}` (`{tp_pct:+.2f}%`) | 余 `{rem}根`"
                )
            if tf_lines:
                board_fields.extend(_chunk_lines_to_fields(f"{tf_icons.get(tf_k, tf_k)} · {len(tf_lines)}单", tf_lines))

        if not board_fields:
            board_fields.append({"name": "当前状态", "value": "暂无活跃持仓或挂单，继续监控 13 个币种流动性池。", "inline": False})

        desc = f"共 **`{len(open_items)}`** 个持仓 · **`{len(pending_items)}`** 个挂单 · 本轮变动 **`{len(events)}`** 项"
        if pages_url:
            desc += f"\n📈 **[点击打开实时交互 TradingView 图表]({pages_url})**"

        embeds.append({
            "title": "📊 当前全部活跃信号总览（按周期分行）",
            "description": desc,
            "color": COLOR_SL_TP if sltp_events else COLOR_BOARD,
            "fields": board_fields[:25],
            "footer": {"text": f"{now_utc_str} · 50x 逐仓 · ⚡ 标记代表 SL/TP 已动态调整"},
        })

    return embeds


def format_discord_event(ev: Dict[str, Any], pages_url: str = "") -> str:
    """Plain-text fallback formatter for non-Discord webhooks (WeCom/DingTalk)."""
    kind = ev["event"]
    d = 1 if ev.get("direction") == "LONG" else -1
    head = f"[{ev['tf']} {ev['role']} | {ev['tier']}] {ev['symbol']} {ev['direction']}"
    ep = float(ev.get("entry_price", 0.0))
    if kind == "SL_TP_UPDATED":
        old_p = _dir_pct(float(ev["old_sl"]), ep, d)
        new_p = _dir_pct(float(ev["new_sl"]), ep, d)
        tp_p = _dir_pct(float(ev["tp_price"]), ep, d)
        return f"🔄 SL/TP调整 {head} | SL {_fmt_px(ev['old_sl'])}({old_p:+.2f}%) -> {_fmt_px(ev['new_sl'])}({new_p:+.2f}%) (锁 {ev['locked_r']:+.2f}R) | TP {_fmt_px(ev['tp_price'])}({tp_p:+.2f}%)"
    if kind == "NEW_SIGNAL":
        sl_p = _dir_pct(float(ev["stop_price"]), ep, d)
        tp_p = _dir_pct(float(ev["tp_price"]), ep, d)
        return f"🆕 新挂单 {head} | 入场 {_fmt_px(ep)} | SL {_fmt_px(ev['stop_price'])}({sl_p:+.2f}%) | TP {_fmt_px(ev['tp_price'])}({tp_p:+.2f}% · {ev['rr']:.2f}R)"
    if kind == "ORDER_FILLED":
        sl_p = _dir_pct(float(ev["stop_price"]), ep, d)
        tp_p = _dir_pct(float(ev["tp_price"]), ep, d)
        return f"✅ 已成交 {head} | 成交 {_fmt_px(ep)} | SL {_fmt_px(ev['stop_price'])}({sl_p:+.2f}%) | TP {_fmt_px(ev['tp_price'])}({tp_p:+.2f}%)"
    if kind == "POSITION_CLOSED":
        mv_p = _dir_pct(float(ev["exit_price"]), ep, d)
        return f"🏁 出场({ev['reason']}) {head} | {ev['r_multiple']:+.2f}R ({mv_p:+.2f}%)"
    return f"{kind} {head}"
