"""Minimal standalone helpers extracted from Autonomous Trading System (ATS)."""
from __future__ import annotations

from datetime import datetime
import math


def stationary_indices(rng, size: int, block: float):
    """Politis-Romano stationary bootstrap index generator."""
    import numpy as np

    positions = np.arange(size)
    restart = rng.random(size) < 1 / block
    restart[0] = True
    begins = np.maximum.accumulate(np.where(restart, positions, 0))
    starts = rng.integers(0, size, size=size)
    return (starts[begins] + positions - begins) % size


def summary(path: list[float]) -> dict[str, float | None]:
    """Compute compounded return, peak-to-trough drawdown, annualized vol, and zero-rate Sharpe."""
    nav, peak, drawdown = 1.0, 1.0, 0.0
    for value in path:
        nav *= 1 + value
        peak = max(peak, nav)
        drawdown = max(drawdown, 1 - nav / peak)
    mean = sum(path) / len(path)
    deviation = math.sqrt(sum((value - mean) ** 2 for value in path) / max(1, len(path) - 1))
    return {
        "return": nav - 1,
        "drawdown": drawdown,
        "annual_vol": deviation * math.sqrt(252),
        "sharpe_zero_cash_rate": mean / deviation * math.sqrt(252) if deviation else None,
    }


def instant(value: str) -> datetime:
    """Parse an ISO-8601 timestamp requiring an explicit timezone."""
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Paper evidence needs a timezone")
    return result
