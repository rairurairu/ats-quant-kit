"""Deterministic pre-trade checks for the offline long-only paper engine."""
from __future__ import annotations

from decimal import Decimal


def check_order(side: str, quantity: int, cash: Decimal, shares: int, mark: Decimal, fill: Decimal,
                fee: Decimal, lot_size: int, max_allocation: Decimal) -> None:
    if side not in {"BUY", "SELL"} or quantity <= 0 or quantity % lot_size:
        raise ValueError("order side or quantity violates lot rules")
    if any(not n.is_finite() for n in (cash, mark, fill, fee, max_allocation)) or mark <= 0 or fill <= 0 or fee < 0:
        raise ValueError("invalid financial values in risk check")
    if cash < 0 or shares < 0:
        raise ValueError("negative cash or position is not supported")
    if side == "SELL":
        if quantity > shares:
            raise ValueError("order would create a short position")
        return
    expense = fill * quantity + fee
    if expense > cash:
        raise ValueError("order exceeds available cash")
    equity_before = cash + shares * mark
    if (shares + quantity) * mark > equity_before * max_allocation:
        raise ValueError("order exceeds entry allocation")
