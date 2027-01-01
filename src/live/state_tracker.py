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


def _fmt_px(px: float) -> str:
    return f"{px:,.6f}" if abs(px) < 1 else (f"{px:,.4f}" if abs(px) < 10 else f"{px:,.2f}")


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

    # On first boot (no prior state), start from the latest closed bar to avoid flooding old alerts
    if last_ts <= 0:
        bar_indices = [len(feat_df) - 1]
    else:
        bar_indices = [int(i) for i in np.where(open_times > last_ts)[0]]

    if not bar_indices:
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
                # Limit order filled (Maker)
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
                pos = {
                    "dir": d,
                    "tier": pending["tier"],
                    "target_source": pending["target_source"],
                    "wave_phase": pending["wave_phase"],
                    "planned_rr": float(pending["planned_rr"]),
                    "entry_price": ent_px,
                    "init_sl": sl_px,
                    "cur_sl": sl_px,
                    "tp2_price": float(pending["tp2_price"]),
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
                    "tp_price": float(pos["tp2_price"]),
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

            # Update MFE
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
                # Monotonic Chandelier / Swing trailing stop update -> emit SL_TP_UPDATED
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
                        # Emit alert on activation OR when SL tightens by >= 0.08% to avoid spam
                        if (not was_active) or move_pct >= 0.0008:
                            pos["cur_sl"] = float(cand_sl)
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
                                "old_sl": old_sl,
                                "new_sl": float(cand_sl),
                                "tp_price": float(pos["tp2_price"]),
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
                        "stop_price": sl_px,
                        "sl_pct": round(plan.sl_pct * 100.0, 2),
                        "tp_price": tp2_px,
                        "rr": round(rr_val, 2),
                        "target_source": t_src,
                        "est_liq": round(plan.approx_liq_price, 6),
                        "leverage": leverage,
                        "isolated_margin": round(plan.isolated_margin, 2),
                        "risk_usd": round(plan.risk_usd, 2),
                    })

    return {
        "last_processed_open_time": latest_open_time,
        "pending": pending,
        "position": pos,
    }, events


def format_discord_event(ev: Dict[str, Any], pages_url: str = "") -> str:
    """Format a single lifecycle event as a concise, high-clarity Discord message."""
    kind = ev["event"]
    head = f"**[{ev['tf']} {ev['role']} | {ev['tier']}] {ev['symbol']} {ev['direction']}**"
    if kind == "NEW_SIGNAL":
        msg = (
            f"🆕 **新信号挂单** {head}\n"
            f"• Maker限价入场: `{_fmt_px(ev['entry_price'])}` | SL: `{_fmt_px(ev['stop_price'])}` (`{ev['sl_pct']:.2f}%`)\n"
            f"• 动态TP: `{_fmt_px(ev['tp_price'])}` (`{ev['rr']:.2f}R` · `{ev['target_source']}`)\n"
            f"• {ev['leverage']}x 预估强平: `{_fmt_px(ev['est_liq'])}` | 保证金: `${ev['isolated_margin']:,.1f}` | 风险: `${ev['risk_usd']:,.1f}`"
        )
    elif kind == "ORDER_FILLED":
        msg = (
            f"✅ **已触发进场** {head}\n"
            f"• 成交价: `{_fmt_px(ev['entry_price'])}` | 初始SL: `{_fmt_px(ev['stop_price'])}` | TP: `{_fmt_px(ev['tp_price'])}` (`{ev['rr']:.2f}R`)"
        )
    elif kind == "SL_TP_UPDATED":
        tag = "启动追踪止损" if ev.get("activated") else "动态收紧SL"
        msg = (
            f"🔄 **{tag}** {head}\n"
            f"• SL 调整: `{_fmt_px(ev['old_sl'])}` → **`{_fmt_px(ev['new_sl'])}`** (锁定 `{ev['locked_r']:+.2f}R` | MFE `{ev['mfe_r']:.2f}R`)\n"
            f"• 保持TP: `{_fmt_px(ev['tp_price'])}`"
        )
    elif kind == "POSITION_CLOSED":
        icon = "🟢" if ev["r_multiple"] >= 0 else "🔴"
        msg = (
            f"{icon} **仓位出场 ({ev['reason']})** {head}\n"
            f"• 入场: `{_fmt_px(ev['entry_price'])}` → 出场: `{_fmt_px(ev['exit_price'])}` | 持仓: `{ev['bars_held']}根`\n"
            f"• 净结果: **`{ev['r_multiple']:+.2f}R`** (50x保证金ROI `{ev['margin_roi_pct']:+.1f}%`)"
        )
    elif kind == "ORDER_CANCELLED":
        msg = f"⚪ **挂单取消 (提前破SL)** {head} | 原挂单 `{_fmt_px(ev['entry_price'])}`"
    elif kind == "ORDER_EXPIRED":
        msg = f"⌛ **挂单超时过期** {head} | 原挂单 `{_fmt_px(ev['entry_price'])}`"
    else:
        msg = f"ℹ️ {kind} {head}"

    if pages_url and kind in ("NEW_SIGNAL", "ORDER_FILLED", "SL_TP_UPDATED", "POSITION_CLOSED"):
        msg += f"\n• 实时图表: {pages_url}"
    return msg
