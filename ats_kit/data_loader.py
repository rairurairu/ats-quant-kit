"""Validated market-panel loader (lawful CSV, yfinance download, or deterministic synthetic fixture)."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_CSV_COLUMNS = ("date", "symbol", "open", "high", "low", "close", "adjusted_close", "volume")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panel_csv(path: str | Path, *, benchmark: str | None = None) -> dict[str, Any]:
    """Load and validate a multi-asset daily OHLCV CSV into ATS's 8-column canonical panel dict."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Panel CSV not found: {csv_path}")
    rows_by_sym: dict[str, dict[str, list[float]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or ())
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")
        seen_keys: set[tuple[str, str]] = set()
        for line_no, row in enumerate(reader, start=2):
            date = (row.get("date") or "").strip()
            sym = (row.get("symbol") or "").strip().upper()
            if not date or not sym:
                raise ValueError(f"Blank date or symbol at line {line_no}")
            key = (sym, date)
            if key in seen_keys:
                raise ValueError(f"Duplicate (symbol, date)={key} at line {line_no}")
            seen_keys.add(key)
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            adj = float(row["adjusted_close"])
            vol = float(row["volume"])
            div = float(row.get("dividend") or 0.0)
            raw_spl = float(row.get("split") or 0.0)
            spl = 0.0 if raw_spl in (0.0, 1.0) else raw_spl
            vals = (o, h, l, c, adj, vol, div, spl)
            if not all(math.isfinite(v) for v in vals) or min(o, h, l, c, adj) <= 0 or vol < 0 or div < 0 or spl < 0:
                raise ValueError(f"Invalid numeric OHLCV row at line {line_no}: {vals}")
            if h < max(o, c, l) - 1e-9 or l > min(o, c, h) + 1e-9:
                raise ValueError(f"OHLC consistency violated at line {line_no} for {key}")
            # Canonical ATS 8-column order: [open, close, adjusted_close, distribution, split, high, low, volume]
            rows_by_sym.setdefault(sym, {})[date] = [o, c, adj, div, spl, h, l, vol]
    if len(rows_by_sym) < 2:
        raise ValueError("Panel requires at least 2 symbols (assets + benchmark)")
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in rows_by_sym.values())))
    if len(common_dates) < 30:
        raise ValueError(f"Panel requires at least 30 aligned common dates; found {len(common_dates)}")
    syms = sorted(rows_by_sym)
    bench = (benchmark or syms[0]).upper()
    if bench not in rows_by_sym:
        raise ValueError(f"Benchmark {bench} not in CSV symbols {syms}")
    series = {sym: [rows_by_sym[sym][d] for d in common_dates] for sym in syms}
    return {
        "source": f"csv:{csv_path.name}",
        "input_sha256": sha256_file(csv_path),
        "benchmark": bench,
        "symbols": syms,
        "dates": common_dates,
        "series": series,
        "daily_synthetic_hlv": False,
        "panel_columns": ["open", "close", "adjusted_close", "distribution", "split", "high", "low", "volume"],
    }


def download_yfinance_panel(
    symbols: list[str],
    *,
    benchmark: str,
    start: str,
    end: str,
    out_csv: str | Path,
) -> dict[str, Any]:
    """Download public daily OHLCV bars via yfinance, validate, save CSV, and return canonical panel."""
    import yfinance as yf

    all_syms = sorted({s.strip().upper() for s in [*symbols, benchmark] if s.strip()})
    if len(all_syms) < 2:
        raise ValueError("Need at least 2 unique tickers including benchmark")
    retrieved_at = datetime.now(timezone.utc).isoformat()
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for sym in all_syms:
        df = yf.Ticker(sym).history(start=start, end=end, interval="1d", auto_adjust=False, actions=True)
        if df is None or df.empty:
            raise ValueError(f"yfinance returned empty history for {sym} ({start}..{end})")
        # Compute simple split-unadjusted / adjusted series with explicit corporate actions
        for idx, rec in df.iterrows():
            date_str = idx.strftime("%Y-%m-%d")
            o, h, l, c = float(rec["Open"]), float(rec["High"]), float(rec["Low"]), float(rec["Close"])
            adj = float(rec.get("Adj Close", c))
            if not math.isfinite(adj) or adj <= 0:
                adj = c
            vol = float(rec.get("Volume", 0.0))
            div = float(rec.get("Dividends", 0.0))
            spl = float(rec.get("Stock Splits", 0.0))
            if not all(math.isfinite(v) for v in (o, h, l, c, adj, vol, div, spl)) or min(o, h, l, c, adj) <= 0:
                continue
            rows.append({
                "date": date_str,
                "symbol": sym,
                "open": f"{o:.6f}",
                "high": f"{max(h, o, c):.6f}",
                "low": f"{min(l, o, c):.6f}",
                "close": f"{c:.6f}",
                "adjusted_close": f"{adj:.6f}",
                "volume": f"{max(0.0, vol):.2f}",
                "dividend": f"{max(0.0, div):.6f}",
                "split": f"{spl if spl > 0 and spl != 1.0 else 0.0:.6f}",
            })
    fieldnames = ["date", "symbol", "open", "high", "low", "close", "adjusted_close", "volume", "dividend", "split"]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    panel = load_panel_csv(out_path, benchmark=benchmark)
    panel.update({
        "source": "yfinance",
        "price_basis": "auto_adjust=False (raw OHLC + explicit Adj Close, Dividends, Stock Splits)",
        "retrieved_at_utc": retrieved_at,
        "requested_window": {"start": start, "end": end},
        "csv_path": str(out_path),
    })
    return panel


def write_synthetic_panel_csv(
    out_csv: str | Path,
    *,
    symbols: list[str] | None = None,
    benchmark: str = "BMK",
    n_sessions: int = 240,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Generate a lawful, zero-network synthetic multi-asset daily OHLCV panel for instant testing."""
    rng = np.random.default_rng(seed)
    syms = symbols or ["ETF_A", "ETF_B", "ETF_C", "ETF_D", "ETF_E", "ETF_F"]
    all_syms = sorted(set([*syms, benchmark]))
    # Generate weekday dates starting 2025-01-02
    dates: list[str] = []
    cur = np.datetime64("2025-01-02")
    while len(dates) < n_sessions:
        wd = (cur.astype("datetime64[D]").astype(int) + 3) % 7
        if wd < 5:
            dates.append(str(cur))
        cur += np.timedelta64(1, "D")
    market_ret = rng.normal(0.0003, 0.009, size=n_sessions)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["date", "symbol", "open", "high", "low", "close", "adjusted_close", "volume", "dividend", "split"]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for sym in all_syms:
            beta = 1.0 if sym == benchmark else float(rng.uniform(0.7, 1.3))
            idio_vol = 0.001 if sym == benchmark else float(rng.uniform(0.007, 0.014))
            price = 100.0 if sym == benchmark else float(rng.uniform(40.0, 180.0))
            for i, d in enumerate(dates):
                ret = beta * market_ret[i] + float(rng.normal(0.0, idio_vol))
                o = price * (1.0 + float(rng.normal(0.0, 0.0015)))
                c = max(1.0, price * math.exp(ret))
                h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.004))))
                l = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.004))))
                vol = float(rng.integers(500_000, 4_000_000))
                w.writerow({
                    "date": d, "symbol": sym, "open": f"{o:.6f}", "high": f"{h:.6f}",
                    "low": f"{l:.6f}", "close": f"{c:.6f}", "adjusted_close": f"{c:.6f}",
                    "volume": f"{vol:.2f}", "dividend": "0.000000", "split": "0.000000",
                })
                price = c
    panel = load_panel_csv(out_path, benchmark=benchmark)
    panel.update({"source": "synthetic", "seed": seed, "csv_path": str(out_path)})
    return panel
