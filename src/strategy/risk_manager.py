"""50x+ Isolated Margin position sizing and liquidation safety guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PositionPlan:
    direction: int             # +1 long, -1 short
    entry_price: float
    stop_price: float
    sl_pct: float
    qty: float
    notional: float
    isolated_margin: float
    leverage: int
    approx_liq_price: float
    risk_usd: float


def compute_liq_price(
    entry_price: float,
    direction: int,
    leverage: int,
    mmr: float,
    accumulated_funding_per_unit: float = 0.0,
    fee_per_unit: float = 0.0,
) -> float:
    """Approximate isolated-margin liquidation price for Binance USDT-M perpetuals."""
    if direction > 0:
        return entry_price * (1.0 - (1.0 / leverage) + mmr) + accumulated_funding_per_unit + fee_per_unit
    return entry_price * (1.0 + (1.0 / leverage) - mmr) - accumulated_funding_per_unit - fee_per_unit


def size_position(
    equity: float,
    direction: int,
    entry_price: float,
    stop_price: float,
    risk_pct: float,
    leverage: int,
    max_account_leverage: float,
    min_sl_pct: float,
    max_sl_pct: float,
    entry_fee_rate: float,
    exit_sl_fee_rate: float,
    sl_slippage: float,
    mmr: float,
) -> Optional[PositionPlan]:
    """Compute safe isolated-margin position size enforcing strict 50x SL bounds."""
    if equity <= 0 or entry_price <= 0:
        return None
    if direction > 0 and stop_price >= entry_price:
        return None
    if direction < 0 and stop_price <= entry_price:
        return None

    sl_pct = abs(entry_price - stop_price) / entry_price
    if sl_pct < min_sl_pct or sl_pct > max_sl_pct:
        return None

    # Enforce strict liquidation safety margin (at least 0.25% buffer away from liq)
    liq_dist = (1.0 / leverage) - mmr
    if sl_pct >= liq_dist - 0.0020:
        return None

    effective_stop_pct = sl_pct + entry_fee_rate + exit_sl_fee_rate + sl_slippage
    risk_usd = equity * risk_pct
    raw_notional = risk_usd / effective_stop_pct
    max_notional = equity * max_account_leverage
    notional = min(raw_notional, max_notional)
    if notional <= 0:
        return None

    qty = notional / entry_price
    isolated_margin = notional / leverage
    liq_price = compute_liq_price(entry_price, direction, leverage, mmr)
    return PositionPlan(
        direction=direction,
        entry_price=entry_price,
        stop_price=stop_price,
        sl_pct=sl_pct,
        qty=qty,
        notional=notional,
        isolated_margin=isolated_margin,
        leverage=leverage,
        approx_liq_price=liq_price,
        risk_usd=notional * effective_stop_pct,
    )
