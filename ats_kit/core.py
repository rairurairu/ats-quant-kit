"""Deterministic single-asset daily-bar simulation.

Signals use prior closes; fills use the next bar's close. Values use Decimal.
This is an explicit close-fill model, not a claim of executable market prices.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from .risk import check_order

D = Decimal

# Fixed at module import so a running worker does not claim to use a later
# on-disk patch before it has restarted and loaded it.
ENGINE_CODE_HASH = hashlib.sha256(
    (Path(__file__).read_bytes() + Path(__file__).with_name("risk.py").read_bytes())
).hexdigest()


@dataclass(frozen=True)
class Bar:
    date: str
    symbol: str
    close: Decimal
    currency: str


@dataclass(frozen=True)
class Config:
    initial_cash: Decimal = D("10000")
    currency: str = "HKD"
    fee_bps: Decimal = D("10")
    slippage_bps: Decimal = D("5")
    max_allocation: Decimal = D("0.95")
    lot_size: int = 1
    lookback: int = 3
    strategy: str = "momentum"

    def validate(self) -> None:
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError("currency must be a nonempty string")
        for name in ("lot_size", "lookback"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("initial_cash", "fee_bps", "slippage_bps", "max_allocation"):
            if not isinstance(getattr(self, name), Decimal):
                raise ValueError(f"{name} must be a Decimal")
        if not self.initial_cash.is_finite() or self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive and finite")
        for name in ("fee_bps", "slippage_bps", "max_allocation"):
            value = getattr(self, name)
            if not value.is_finite():
                raise ValueError(f"{name} must be finite")
        if not (D(0) <= self.fee_bps < D(10000) and D(0) <= self.slippage_bps < D(10000)):
            raise ValueError("fee_bps and slippage_bps must be between 0 and 10000")
        if not D(0) < self.max_allocation <= D(1):
            raise ValueError("max_allocation must be in (0, 1]")
        if self.strategy not in {"momentum", "mean_reversion", "moving_average", "buy_hold"}:
            raise ValueError("unsupported strategy")


def load_bars(path: str | Path) -> list[Bar]:
    bars: list[Bar] = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"date", "symbol", "close", "currency"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires date,symbol,close,currency columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV column names must be unique")
        for row in reader:
            try:
                if None in row:
                    raise ValueError("row has more fields than the header")
                day = date.fromisoformat(row["date"]).isoformat()
                price = D(row["close"])
                symbol = row["symbol"].strip().upper()
                currency = row["currency"].strip().upper()
                if not symbol or not currency or not price.is_finite() or price <= 0:
                    raise ValueError("invalid symbol, currency, or close")
                bars.append(Bar(day, symbol, price, currency))
            except Exception as exc:
                raise ValueError(f"Invalid CSV row {reader.line_num}: {exc}") from exc
    if not bars:
        raise ValueError("CSV has no bars")
    if len({b.symbol for b in bars}) != 1 or len({b.currency for b in bars}) != 1:
        raise ValueError("one symbol and currency per input are currently supported")
    if any(a.date >= b.date for a, b in zip(bars, bars[1:])):
        raise ValueError("dates must be strictly increasing; duplicates are not allowed")
    return bars


def target_invested(history: list[Bar], config: Config) -> bool:
    return target_at(history, len(history), config)


def target_at(bars: list[Bar], index: int, config: Config) -> bool:
    if config.strategy == "buy_hold":
        return index > 0
    if config.strategy == "moving_average":
        if index < config.lookback:
            return False
        window = bars[index - config.lookback:index]
        return bars[index - 1].close > sum((bar.close for bar in window), D(0)) / D(config.lookback)
    if index < config.lookback + 1:
        return False
    recent, prior = bars[index - 1].close, bars[index - 1 - config.lookback].close
    return recent > prior if config.strategy == "momentum" else recent < prior


def advance(bars: list[Bar], index: int, cash: Decimal, shares: int, config: Config, enabled: bool = True, allow_entry: bool = True) -> tuple[dict, dict | None]:
    """Advance one bar using only earlier bars to generate its decision."""
    bar = bars[index]
    invested = enabled and target_at(bars, index, config)
    cash, shares, trade = _rebalance(bar, cash, shares, config, invested, allow_entry)
    return _snapshot(bar, cash, shares, cash + shares * bar.close), trade


def _rebalance(bar: Bar, cash: Decimal, shares: int, config: Config, invested: bool,
               allow_entry: bool) -> tuple[Decimal, int, dict | None]:
    fee_rate, slip = config.fee_bps / D(10000), config.slippage_bps / D(10000)
    trade = None
    if invested and shares == 0 and allow_entry:
        fill = bar.close * (1 + slip)
        budget = cash * config.max_allocation
        lots = (budget / (fill * (1 + fee_rate) * config.lot_size)).to_integral_value(rounding=ROUND_FLOOR)
        qty = int(lots) * config.lot_size
        if qty:
            fee = fill * qty * fee_rate
            check_order("BUY", qty, cash, shares, bar.close, fill, fee, config.lot_size, config.max_allocation)
            cash -= fill * qty + fee
            shares += qty
            trade = {"date": bar.date, "symbol": bar.symbol, "side": "BUY", "quantity": qty,
                     "fill_price": str(fill), "fee": str(fee)}
    elif not invested and shares:
        fill = bar.close * (1 - slip)
        qty = shares
        fee = fill * qty * fee_rate
        check_order("SELL", qty, cash, shares, bar.close, fill, fee, config.lot_size, config.max_allocation)
        cash += fill * qty - fee
        shares = 0
        trade = {"date": bar.date, "symbol": bar.symbol, "side": "SELL", "quantity": qty,
                 "fill_price": str(fill), "fee": str(fee)}
    return cash, shares, trade


def _snapshot(bar: Bar, cash: Decimal, shares: int, equity: Decimal) -> dict:
    return {"date": bar.date, "cash": str(cash), "shares": shares, "close": str(bar.close), "equity": str(equity)}


def simulate(bars: list[Bar], config: Config, trade_start: int = 0, entry_gate=None) -> dict:
    config.validate()
    if not bars or any(b.currency != config.currency for b in bars):
        raise ValueError("bar currency must match account currency; FX is not implemented")
    if not 0 <= trade_start < len(bars):
        raise ValueError("trade_start must be within the data")
    cash, shares, peak = config.initial_cash, 0, config.initial_cash
    max_drawdown = D(0)
    trades, curve, gate_decisions = [], [], []
    for i, bar in enumerate(bars):
        allow_entry = True
        if entry_gate is not None and i >= trade_start and shares == 0 and target_at(bars, i, config):
            gate = entry_gate(i)
            if not isinstance(gate, dict) or not isinstance(gate.get("allowed"), bool):
                raise ValueError("entry gate must return an allowed boolean")
            allow_entry = gate["allowed"]
            gate_decisions.append({"date": bar.date, **gate})
        invested = i >= trade_start and target_at(bars, i, config)
        cash, shares, trade = _rebalance(bar, cash, shares, config, invested, allow_entry)
        if trade:
            trades.append(trade)
        equity = cash + shares * bar.close
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, (peak - equity) / peak)
        curve.append(_snapshot(bar, cash, shares, equity))
    ending = cash + shares * bars[-1].close
    result = {"symbol": bars[0].symbol, "currency": config.currency, "strategy": config.strategy,
            "initial_cash": str(config.initial_cash), "ending_equity": str(ending),
            "total_return": str(ending / config.initial_cash - 1), "max_drawdown": str(max_drawdown),
            "cash": str(cash), "shares": shares, "trade_count": len(trades), "trades": trades, "equity_curve": curve}
    if entry_gate is not None:
        result["entry_gate_decisions"] = gate_decisions
    return result


def serialize_config(config: Config) -> dict:
    return {k: str(v) if isinstance(v, Decimal) else v for k, v in asdict(config).items()}


def config_from_dict(raw: dict) -> Config:
    if not isinstance(raw, dict):
        raise ValueError("config must be a JSON object")
    raw = dict(raw)
    allowed = set(Config.__dataclass_fields__)
    if set(raw) - allowed:
        raise ValueError(f"unknown config fields: {', '.join(sorted(set(raw) - allowed))}")
    for name in ("initial_cash", "fee_bps", "slippage_bps", "max_allocation"):
        if name in raw:
            raw[name] = D(str(raw[name]))
    for name in ("lot_size", "lookback"):
        if name in raw and (not isinstance(raw[name], int) or isinstance(raw[name], bool)):
            raise ValueError(f"{name} must be an integer")
    if "currency" in raw and (not isinstance(raw["currency"], str) or not raw["currency"].strip()):
        raise ValueError("currency must be a nonempty string")
    result = Config(**raw)
    result.validate()
    return result


def load_config(path: str | Path) -> Config:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
