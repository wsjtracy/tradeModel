"""Dynamic Fibonacci retracement and extension calculators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


RETRACE_RATIOS = (0.236, 0.382, 0.500, 0.618, 0.705, 0.786, 0.886)
EXT_RATIOS = (1.000, 1.272, 1.618, 2.000, 2.618)


@dataclass(frozen=True)
class FibLevels:
    direction: int  # +1 bullish impulse, -1 bearish impulse
    origin: float
    extreme: float
    retracements: Dict[float, float]


def compute_retracements(origin: float, extreme: float, direction: int) -> Dict[float, float]:
    """Compute retracement price levels measured back from `extreme` toward `origin`."""
    span = abs(extreme - origin)
    if direction > 0:
        return {r: extreme - r * span for r in RETRACE_RATIOS}
    return {r: extreme + r * span for r in RETRACE_RATIOS}


def compute_extensions(origin: float, extreme: float, retrace_end: float, direction: int) -> Dict[float, float]:
    """Compute trend-based Fibonacci extensions projected from `retrace_end`."""
    span = abs(extreme - origin)
    if direction > 0:
        return {r: retrace_end + r * span for r in EXT_RATIOS}
    return {r: retrace_end - r * span for r in EXT_RATIOS}


def retracement_ratio(price: float, origin: float, extreme: float, direction: int) -> float:
    """Return how deep `price` has retraced the impulse (origin -> extreme)."""
    span = abs(extreme - origin)
    if span <= 1e-12:
        return 0.0
    if direction > 0:
        return (extreme - price) / span
    return (price - extreme) / span


def in_ote_zone(
    price: float,
    origin: float,
    extreme: float,
    direction: int,
    low_fib: float = 0.50,
    high_fib: float = 0.786,
) -> bool:
    """Return True if `price` sits inside the Fibonacci OTE retracement band."""
    r = retracement_ratio(price, origin, extreme, direction)
    return low_fib <= r <= high_fib
