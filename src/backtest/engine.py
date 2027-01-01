"""Bar-driven Binance USDT-M 50x Isolated-Margin Perpetual Futures Simulator.

Models:
  - Maker (0.02%) and Taker (0.05%) fees on every entry, partial exit, SL, TP, and liquidation
  - Adverse slippage on market & stop orders (zero positive slippage on limit orders)
  - Real historical 8-hour funding rate cash flows charged/credited against open positions
  - Isolated-margin liquidation check on every bar's wick (low for Long, high for Short)
  - Conservative intrabar ordering: SL is ALWAYS evaluated before TP when both touch inside a bar
  - Pending limit order strict penetration fill, expiry, and pre-fill invalidation cancellation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.strategy.risk_manager import compute_liq_price, size_position


@dataclass
class TradeRecord:
    symbol: str
    direction: int
    trigger_type: str
    wave_phase: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_price: float
    sl_pct: float
    qty: float
    notional: float
    isolated_margin: float
    leverage: int
    gross_pnl: float
    fees_paid: float
    funding_pnl: float          # positive = received, negative = paid
    net_pnl: float
    r_multiple: float
    margin_roi_pct: float
    exit_reason: str
    bars_held: int
    mfe_r: float
    mae_r: float
    tp1_hit: bool
    hour_utc: int
    risk_usd: float
    tp1_price: float = float("nan")
    tp2_price: float = float("nan")
    planned_rr: float = 0.0
    target_source: str = ""


@dataclass
class BacktestResult:
    symbol: str
    trades: List[TradeRecord]
    equity_curve: pd.DataFrame  # columns: datetime, equity
    pending_placed: int
    pending_filled: int
    pending_cancelled: int
    pending_expired: int
    liquidation_count: int
    initial_equity: float
    final_equity: float


def _build_funding_arrays(df_funding: Optional[pd.DataFrame]) -> Tuple[np.ndarray, np.ndarray]:
    if df_funding is None or df_funding.empty:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    f = df_funding.sort_values("funding_time")
    return f["funding_time"].to_numpy(dtype=np.int64), f["funding_rate"].to_numpy(dtype=np.float64)


def run_backtest(
    symbol: str,
    features: pd.DataFrame,
    signals: pd.DataFrame,
    df_funding: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    initial_equity: float = 10_000.0,
    cost_multiplier: float = 1.0,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> BacktestResult:
    """Execute a strictly causal perpetual futures backtest."""
    ex = cfg["exchange"]
    rk = cfg["risk"]
    st = cfg["strategy"]
    entry_cfg = st["entry"]
    exit_cfg = st["exit"]

    maker_fee = float(ex["maker_fee"]) * cost_multiplier
    taker_fee = float(ex["taker_fee"]) * cost_multiplier
    clearance_fee = float(ex.get("clearance_fee", taker_fee)) * cost_multiplier
    slippage = float(ex["slippage_map"].get(symbol, 0.0002)) * cost_multiplier
    mmr = float(ex["mmr_map"].get(symbol, 0.004))

    leverage = int(rk["leverage"])
    risk_pct = float(rk["risk_per_trade_pct"])
    max_acct_lev = float(rk["max_account_leverage"])
    min_sl_pct = float(rk["min_sl_pct"])
    max_sl_pct = float(rk["max_sl_pct"])

    order_type = entry_cfg.get("order_type", "limit")
    limit_expiry = int(entry_cfg.get("limit_expiry_bars", 8))

    exit_mode = exit_cfg.get("mode", "partial_be")
    tp1_rr = float(exit_cfg.get("tp1_rr", 1.8))
    tp1_pct = float(exit_cfg.get("tp1_close_pct", 0.5))
    tp2_rr = float(exit_cfg.get("tp2_rr", 3.5))
    be_trigger_rr = float(exit_cfg.get("be_trigger_rr", 1.5))
    be_offset_pct = float(exit_cfg.get("be_offset_pct", 0.0008))
    cooldown_bars = int(exit_cfg.get("cooldown_bars", 4))
    max_hold_bars = int(exit_cfg.get("max_hold_bars", 192))
    trail_mode = exit_cfg.get("trail_mode", "chandelier")  # "chandelier" or "swing"
    trail_atr_mult = float(exit_cfg.get("trail_atr_mult", 2.0))
    trail_activate_r = float(exit_cfg.get("trail_activate_r", 0.0))

    # Optional slice to date window (after causal feature/signal computation!)
    mask = np.ones(len(features), dtype=bool)
    if start_time is not None:
        s_dt = pd.Timestamp(start_time, tz="UTC")
        mask &= (features["datetime"] >= s_dt).to_numpy()
    if end_time is not None:
        e_dt = pd.Timestamp(end_time, tz="UTC")
        mask &= (features["datetime"] < e_dt).to_numpy()

    idx = np.where(mask)[0]
    if len(idx) == 0:
        return BacktestResult(
            symbol=symbol,
            trades=[],
            equity_curve=pd.DataFrame({"datetime": [], "equity": []}),
            pending_placed=0,
            pending_filled=0,
            pending_cancelled=0,
            pending_expired=0,
            liquidation_count=0,
            initial_equity=initial_equity,
            final_equity=initial_equity,
        )

    open_t = features["open_time"].to_numpy(dtype=np.int64)[idx]
    close_t = features["close_time"].to_numpy(dtype=np.int64)[idx]
    dts = features["datetime"].iloc[idx].reset_index(drop=True)
    op = features["open"].to_numpy(dtype=np.float64)[idx]
    hi = features["high"].to_numpy(dtype=np.float64)[idx]
    lo = features["low"].to_numpy(dtype=np.float64)[idx]
    cl = features["close"].to_numpy(dtype=np.float64)[idx]

    sig_dir = signals["signal_dir"].to_numpy(dtype=np.int8)[idx]
    sig_ent = signals["entry_price"].to_numpy(dtype=np.float64)[idx]
    sig_sl = signals["stop_price"].to_numpy(dtype=np.float64)[idx]
    sig_tp_fib = signals["tp_fib_price"].to_numpy(dtype=np.float64)[idx]
    sig_tp1 = signals["tp1_price"].to_numpy(dtype=np.float64)[idx] if "tp1_price" in signals.columns else np.full(len(idx), np.nan)
    sig_tp2 = signals["tp2_price"].to_numpy(dtype=np.float64)[idx] if "tp2_price" in signals.columns else np.full(len(idx), np.nan)
    sig_rr = signals["planned_rr"].to_numpy(dtype=np.float64)[idx] if "planned_rr" in signals.columns else np.full(len(idx), np.nan)
    sig_tsrc = signals["target_source"].to_numpy()[idx] if "target_source" in signals.columns else np.full(len(idx), "", dtype=object)
    sig_trig = signals["trigger_type"].to_numpy()[idx]
    sig_phase = signals["wave_phase"].to_numpy()[idx]
    atr_arr = features["atr"].to_numpy(dtype=np.float64)[idx] if "atr" in features.columns else np.zeros(len(idx), dtype=np.float64)
    sw_sh_arr = features["ltf_last_sh"].to_numpy(dtype=np.float64)[idx] if "ltf_last_sh" in features.columns else np.full(len(idx), np.nan)
    sw_sl_arr = features["ltf_last_sl"].to_numpy(dtype=np.float64)[idx] if "ltf_last_sl" in features.columns else np.full(len(idx), np.nan)

    fund_ts, fund_rates = _build_funding_arrays(df_funding)
    f_ptr = int(np.searchsorted(fund_ts, open_t[0], side="right")) if len(fund_ts) > 0 else 0

    equity = float(initial_equity)
    n = len(idx)
    eq_hist = np.empty(n, dtype=np.float64)

    pending: Optional[Dict[str, Any]] = None
    pos: Optional[Dict[str, Any]] = None
    trades: List[TradeRecord] = []

    p_placed = 0
    p_filled = 0
    p_cancelled = 0
    p_expired = 0
    liq_count = 0
    last_exit_bar = -cooldown_bars - 1

    def _finalize_trade(p_obj: Dict[str, Any], t_idx: int, reason: str, exit_px: float) -> None:
        nonlocal equity, last_exit_bar
        gross = p_obj["realized_gross"]
        fees = p_obj["fees_paid"]
        f_pnl = p_obj["funding_pnl"]
        net = gross - fees + f_pnl
        equity += net
        r_mult = net / max(p_obj["risk_usd"], 1e-9)
        m_roi = (net / max(p_obj["isolated_margin"], 1e-9)) * 100.0
        trades.append(
            TradeRecord(
                symbol=symbol,
                direction=p_obj["dir"],
                trigger_type=p_obj["trig"],
                wave_phase=p_obj["phase"],
                signal_time=p_obj["sig_dt"],
                entry_time=p_obj["entry_dt"],
                exit_time=dts.iloc[t_idx],
                entry_price=p_obj["entry_px"],
                exit_price=exit_px,
                stop_price=p_obj["init_sl"],
                sl_pct=p_obj["sl_pct"],
                qty=p_obj["init_qty"],
                notional=p_obj["init_notional"],
                isolated_margin=p_obj["isolated_margin"],
                leverage=leverage,
                gross_pnl=gross,
                fees_paid=fees,
                funding_pnl=f_pnl,
                net_pnl=net,
                r_multiple=r_mult,
                margin_roi_pct=m_roi,
                exit_reason=reason,
                bars_held=t_idx - p_obj["entry_bar"],
                mfe_r=p_obj["mfe_r"],
                mae_r=p_obj["mae_r"],
                tp1_hit=p_obj["tp1_hit"],
                hour_utc=int(p_obj["entry_dt"].hour),
                risk_usd=p_obj["risk_usd"],
                tp1_price=p_obj["tp1_px"],
                tp2_price=p_obj["tp2_px"],
                planned_rr=p_obj["planned_rr"],
                target_source=p_obj["target_source"],
            )
        )
        last_exit_bar = t_idx

    def _open_position(
        t_idx: int,
        d: int,
        e_px: float,
        sl_px: float,
        tp_fib: float,
        trig: str,
        phase: str,
        sig_dt: pd.Timestamp,
        is_maker: bool,
        dyn_tp1: float = np.nan,
        dyn_tp2: float = np.nan,
        dyn_rr: float = np.nan,
        target_src: str = "",
    ) -> Optional[Dict[str, Any]]:
        e_fee_rate = maker_fee if is_maker else taker_fee
        fill_px = e_px if is_maker else (e_px * (1.0 + slippage) if d > 0 else e_px * (1.0 - slippage))
        plan = size_position(
            equity=equity,
            direction=d,
            entry_price=fill_px,
            stop_price=sl_px,
            risk_pct=risk_pct,
            leverage=leverage,
            max_account_leverage=max_acct_lev,
            min_sl_pct=min_sl_pct,
            max_sl_pct=max_sl_pct,
            entry_fee_rate=e_fee_rate,
            exit_sl_fee_rate=taker_fee,
            sl_slippage=slippage,
            mmr=mmr,
        )
        if plan is None:
            return None
        risk_dist = abs(fill_px - sl_px)
        if exit_mode == "dynamic_single" and not np.isnan(dyn_tp2):
            tp1_px = np.nan
            tp2_px = dyn_tp2
            t_src = target_src or "DYNAMIC"
        elif exit_mode in ("dynamic_partial_be", "dynamic_partial_trail") and not np.isnan(dyn_tp2):
            tp1_px = dyn_tp1 if not np.isnan(dyn_tp1) else (fill_px + d * tp1_rr * risk_dist)
            tp2_px = dyn_tp2
            t_src = target_src or "DYNAMIC_PARTIAL"
        elif exit_mode == "single_rr":
            tp1_px = np.nan
            tp2_px = fill_px + d * tp2_rr * risk_dist
            t_src = target_src or "FIXED_RR"
        elif exit_mode == "fib_target" and not np.isnan(tp_fib):
            fib_dist = abs(tp_fib - fill_px)
            fib_rr = fib_dist / max(risk_dist, 1e-12)
            tp1_px = fill_px + d * tp1_rr * risk_dist
            tp2_px = tp_fib if (1.8 <= fib_rr <= 8.0) else (fill_px + d * tp2_rr * risk_dist)
            t_src = target_src or "FIB_1.618"
        else:
            tp1_px = fill_px + d * tp1_rr * risk_dist
            tp2_px = fill_px + d * tp2_rr * risk_dist
            t_src = target_src or "PARTIAL_BE"

        eff_rr = abs(tp2_px - fill_px) / max(risk_dist, 1e-12)
        be_trigger_px = fill_px + d * be_trigger_rr * risk_dist
        be_sl_px = fill_px * (1.0 + d * be_offset_pct)
        entry_fee_usd = plan.notional * e_fee_rate

        return {
            "dir": d,
            "entry_px": fill_px,
            "init_sl": sl_px,
            "cur_sl": sl_px,
            "tp1_px": tp1_px,
            "tp2_px": tp2_px,
            "planned_rr": float(eff_rr if np.isnan(dyn_rr) else dyn_rr),
            "target_source": t_src,
            "be_trigger_px": be_trigger_px,
            "be_sl_px": be_sl_px,
            "risk_dist": risk_dist,
            "sl_pct": plan.sl_pct,
            "init_qty": plan.qty,
            "rem_qty": plan.qty,
            "init_notional": plan.notional,
            "isolated_margin": plan.isolated_margin,
            "risk_usd": plan.risk_usd,
            "realized_gross": 0.0,
            "fees_paid": entry_fee_usd,
            "funding_pnl": 0.0,
            "tp1_hit": False,
            "be_active": False,
            "trail_active": False,
            "best_px": fill_px,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "entry_bar": t_idx,
            "entry_dt": dts.iloc[t_idx],
            "sig_dt": sig_dt,
            "trig": trig,
            "phase": phase,
        }

    for t in range(n):
        b_open_t = open_t[t]
        b_close_t = close_t[t]
        b_h = hi[t]
        b_l = lo[t]
        b_c = cl[t]

        # Advance funding pointer & apply any funding event falling in (open_t, close_t]
        while f_ptr < len(fund_ts) and fund_ts[f_ptr] <= b_close_t:
            if pos is not None and fund_ts[f_ptr] > b_open_t:
                rate = fund_rates[f_ptr]
                # Long pays positive funding (-), Short receives positive funding (+)
                cf = -pos["dir"] * pos["rem_qty"] * b_c * rate
                pos["funding_pnl"] += cf
            f_ptr += 1

        # 1. Manage existing pending limit order
        if pending is not None and pos is None:
            age = t - pending["placed_bar"]
            d = pending["dir"]
            ent = pending["entry_px"]
            slp = pending["sl_px"]
            # Check expiry
            if age > limit_expiry:
                p_expired += 1
                pending = None
            # Check pre-fill invalidation (price swept past SL before limit filled)
            elif (d > 0 and b_l <= slp) or (d < 0 and b_h >= slp):
                p_cancelled += 1
                pending = None
            # Strict penetration fill check
            elif (d > 0 and b_l < ent) or (d < 0 and b_h > ent):
                pos = _open_position(
                    t_idx=t,
                    d=d,
                    e_px=ent,
                    sl_px=slp,
                    tp_fib=pending["tp_fib"],
                    trig=pending["trig"],
                    phase=pending["phase"],
                    sig_dt=pending["sig_dt"],
                    is_maker=True,
                    dyn_tp1=pending["dyn_tp1"],
                    dyn_tp2=pending["dyn_tp2"],
                    dyn_rr=pending["dyn_rr"],
                    target_src=pending["target_src"],
                )
                pending = None
                if pos is not None:
                    p_filled += 1
                    # Conservative check: did SL hit on the exact fill bar?
                    if (pos["dir"] > 0 and b_l <= pos["cur_sl"]) or (pos["dir"] < 0 and b_h >= pos["cur_sl"]):
                        fill_sl = pos["cur_sl"] * (1.0 - slippage) if pos["dir"] > 0 else pos["cur_sl"] * (1.0 + slippage)
                        pos["realized_gross"] += pos["dir"] * pos["rem_qty"] * (fill_sl - pos["entry_px"])
                        pos["fees_paid"] += pos["rem_qty"] * fill_sl * taker_fee
                        pos["mae_r"] = min(pos["mae_r"], -1.0)
                        _finalize_trade(pos, t, "SL_FILL_BAR", fill_sl)
                        pos = None

        # 2. Manage open position (conservative SL / Liq checked BEFORE TP)
        if pos is not None and pos["entry_bar"] <= t:
            d = pos["dir"]
            r_dist = max(pos["risk_dist"], 1e-12)
            # Update MFE / MAE
            if d > 0:
                pos["mfe_r"] = max(pos["mfe_r"], (b_h - pos["entry_px"]) / r_dist)
                pos["mae_r"] = min(pos["mae_r"], (b_l - pos["entry_px"]) / r_dist)
            else:
                pos["mfe_r"] = max(pos["mfe_r"], (pos["entry_px"] - b_l) / r_dist)
                pos["mae_r"] = min(pos["mae_r"], (pos["entry_px"] - b_h) / r_dist)

            # Check liquidation price vs stop-loss realistically:
            # If the bar opens past liq_px, OR liq_px is strictly closer to entry than cur_sl,
            # liquidation triggers first. Otherwise a resting stop-loss triggers before a wick
            # can reach the deeper liquidation price.
            acc_fund_pu = -pos["funding_pnl"] / max(pos["rem_qty"], 1e-12)
            fee_pu = pos["fees_paid"] / max(pos["rem_qty"], 1e-12)
            liq_px = compute_liq_price(pos["entry_px"], d, leverage, mmr, acc_fund_pu, fee_pu)
            gap_liq = (d > 0 and op[t] <= liq_px) or (d < 0 and op[t] >= liq_px)
            liq_before_sl = (d > 0 and liq_px >= pos["cur_sl"]) or (d < 0 and liq_px <= pos["cur_sl"])
            wick_liq = (d > 0 and b_l <= liq_px) or (d < 0 and b_h >= liq_px)
            is_liq = gap_liq or (wick_liq and liq_before_sl)
            if is_liq:
                liq_count += 1
                # Lose entire isolated margin + clearance fee
                pos["realized_gross"] = -pos["isolated_margin"]
                pos["fees_paid"] = pos["rem_qty"] * liq_px * clearance_fee
                pos["funding_pnl"] = 0.0
                _finalize_trade(pos, t, "LIQUIDATION", liq_px)
                pos = None
            else:
                # Check SL
                sl_hit = (d > 0 and b_l <= pos["cur_sl"]) or (d < 0 and b_h >= pos["cur_sl"])
                if sl_hit:
                    fill_sl = pos["cur_sl"] * (1.0 - slippage) if d > 0 else pos["cur_sl"] * (1.0 + slippage)
                    pos["realized_gross"] += d * pos["rem_qty"] * (fill_sl - pos["entry_px"])
                    pos["fees_paid"] += pos["rem_qty"] * fill_sl * taker_fee
                    reason = "TRAIL_STOP" if pos["trail_active"] else ("BE_STOP" if pos["be_active"] else "SL")
                    _finalize_trade(pos, t, reason, fill_sl)
                    pos = None
                else:
                    # Only check TPs / BE / Trailing if not same bar as fill (conservative)
                    if t > pos["entry_bar"]:
                        # Partial TP1
                        if (
                            not pos["tp1_hit"]
                            and not np.isnan(pos["tp1_px"])
                            and ((d > 0 and b_h >= pos["tp1_px"]) or (d < 0 and b_l <= pos["tp1_px"]))
                        ):
                            close_qty = pos["init_qty"] * tp1_pct
                            pos["realized_gross"] += d * close_qty * (pos["tp1_px"] - pos["entry_px"])
                            pos["fees_paid"] += close_qty * pos["tp1_px"] * maker_fee
                            pos["rem_qty"] -= close_qty
                            pos["tp1_hit"] = True
                            if exit_mode in ("partial_be", "fib_target", "dynamic_partial_be", "dynamic_partial_trail"):
                                if (d > 0 and pos["be_sl_px"] > pos["cur_sl"]) or (d < 0 and pos["be_sl_px"] < pos["cur_sl"]):
                                    pos["cur_sl"] = pos["be_sl_px"]
                                pos["be_active"] = True
                                if exit_mode == "dynamic_partial_trail":
                                    pos["trail_active"] = True

                        # Full TP2
                        if pos["rem_qty"] > 1e-12 and (
                            (d > 0 and b_h >= pos["tp2_px"]) or (d < 0 and b_l <= pos["tp2_px"])
                        ):
                            pos["realized_gross"] += d * pos["rem_qty"] * (pos["tp2_px"] - pos["entry_px"])
                            pos["fees_paid"] += pos["rem_qty"] * pos["tp2_px"] * maker_fee
                            pos["rem_qty"] = 0.0
                            _finalize_trade(pos, t, "TP2" if pos["tp1_hit"] else "TP", pos["tp2_px"])
                            pos = None
                        # Move to breakeven on single_rr mode once trigger reached
                        elif (
                            pos is not None
                            and not pos["be_active"]
                            and be_trigger_rr > 0
                            and ((d > 0 and b_h >= pos["be_trigger_px"]) or (d < 0 and b_l <= pos["be_trigger_px"]))
                        ):
                            pos["cur_sl"] = pos["be_sl_px"]
                            pos["be_active"] = True

                        # Causal monotonic trailing stop update (applies starting NEXT bar!)
                        if pos is not None and exit_mode == "dynamic_partial_trail":
                            pos["best_px"] = max(pos["best_px"], b_h) if d > 0 else min(pos["best_px"], b_l)
                            if not pos["trail_active"] and trail_activate_r > 0 and pos["mfe_r"] >= trail_activate_r:
                                pos["trail_active"] = True
                            if pos["trail_active"]:
                                cand_sl = np.nan
                                if trail_mode == "swing":
                                    cand_sl = sw_sl_arr[t] if d > 0 else sw_sh_arr[t]
                                else:
                                    a_cur = atr_arr[t]
                                    if a_cur > 0:
                                        cand_sl = pos["best_px"] - d * trail_atr_mult * a_cur
                                if not np.isnan(cand_sl):
                                    if d > 0 and cand_sl > pos["cur_sl"] and cand_sl < b_c:
                                        pos["cur_sl"] = cand_sl
                                    elif d < 0 and cand_sl < pos["cur_sl"] and cand_sl > b_c:
                                        pos["cur_sl"] = cand_sl

                    # Time-based max hold exit
                    if pos is not None and (t - pos["entry_bar"]) >= max_hold_bars:
                        fill_px = b_c * (1.0 - slippage) if d > 0 else b_c * (1.0 + slippage)
                        pos["realized_gross"] += d * pos["rem_qty"] * (fill_px - pos["entry_px"])
                        pos["fees_paid"] += pos["rem_qty"] * fill_px * taker_fee
                        _finalize_trade(pos, t, "TIME_EXIT", fill_px)
                        pos = None

        # 3. Check for new signal at close of bar t (available for entry starting bar t+1)
        if pos is None and pending is None and (t - last_exit_bar) >= cooldown_bars and equity > 100.0:
            sd = int(sig_dir[t])
            if sd != 0 and not np.isnan(sig_ent[t]) and not np.isnan(sig_sl[t]):
                if order_type == "market" and t + 1 < n:
                    # Enter at next bar's open (no lookahead!)
                    pos = _open_position(
                        t_idx=t + 1,
                        d=sd,
                        e_px=op[t + 1],
                        sl_px=float(sig_sl[t]),
                        tp_fib=float(sig_tp_fib[t]),
                        trig=str(sig_trig[t]),
                        phase=str(sig_phase[t]),
                        sig_dt=dts.iloc[t],
                        is_maker=False,
                        dyn_tp1=float(sig_tp1[t]),
                        dyn_tp2=float(sig_tp2[t]),
                        dyn_rr=float(sig_rr[t]),
                        target_src=str(sig_tsrc[t]),
                    )
                else:
                    pending = {
                        "dir": sd,
                        "entry_px": float(sig_ent[t]),
                        "sl_px": float(sig_sl[t]),
                        "tp_fib": float(sig_tp_fib[t]),
                        "dyn_tp1": float(sig_tp1[t]),
                        "dyn_tp2": float(sig_tp2[t]),
                        "dyn_rr": float(sig_rr[t]),
                        "target_src": str(sig_tsrc[t]),
                        "placed_bar": t,
                        "sig_dt": dts.iloc[t],
                        "trig": str(sig_trig[t]),
                        "phase": str(sig_phase[t]),
                    }
                    p_placed += 1

        # Mark-to-market equity
        if pos is not None:
            unreal = pos["dir"] * pos["rem_qty"] * (b_c - pos["entry_px"])
            eq_hist[t] = max(0.0, equity + pos["realized_gross"] - pos["fees_paid"] + pos["funding_pnl"] + unreal)
        else:
            eq_hist[t] = max(0.0, equity)

    # Force-close open position at end of sample (mark-to-market)
    if pos is not None:
        fill_px = cl[-1]
        pos["realized_gross"] += pos["dir"] * pos["rem_qty"] * (fill_px - pos["entry_px"])
        pos["fees_paid"] += pos["rem_qty"] * fill_px * taker_fee
        _finalize_trade(pos, n - 1, "EOD", fill_px)
        eq_hist[-1] = max(0.0, equity)

    return BacktestResult(
        symbol=symbol,
        trades=trades,
        equity_curve=pd.DataFrame({"datetime": dts, "equity": eq_hist}),
        pending_placed=p_placed,
        pending_filled=p_filled,
        pending_cancelled=p_cancelled,
        pending_expired=p_expired,
        liquidation_count=liq_count,
        initial_equity=initial_equity,
        final_equity=equity,
    )
