"""Deterministic Factor Factory: causal expression engine, transforms, and factor evaluation.

Provides professional, reusable quantitative factor infrastructure built cleanly on
ATS's scientific Python stack (NumPy, pandas, SciPy, statsmodels) under strict
point-in-time / causal semantics:

- Safe AST-based vectorized factor expression DSL (inspired by Qlib's expression
  engine without pyqlib's binary format or Cython/MLflow bloat).
- Cross-sectional normalization, OLS risk/sector neutralization, and symmetric
  (Lowdin) or Gram-Schmidt orthogonalization.
- Comprehensive multi-horizon factor evaluation (inspired by Alphalens Reloaded,
  adapted to ATS's exact causal open-to-open entry-lag clock and Newey-West HAC
  overlapping-horizon inference): Rank/Pearson IC, ICIR, quantile spreads and
  monotonicity, quantile membership & signal-weight turnover, transaction-cost
  sensitivity and breakeven bps, sub-period/regime stability, rolling IC decay
  monitoring, and pairwise redundancy/correlation auditing.
- Independent causal prefix-invariance verification (mutating future bars proves
  prefix factor values are bit-for-bit invariant).
"""
from __future__ import annotations

import ast
import copy
import math
from datetime import datetime
from typing import Any

import numpy as np

from .core import fingerprint


VERSION = 'factor-factory-v1'
MAX_EXPRESSION_LENGTH = 600
MAX_AST_NODES = 120
MAX_WINDOW = 504

RAW_FIELDS = frozenset((
    'open', 'close', 'tr_close', 'high', 'low', 'volume',
    'ret', 'return', 'mkt_ret', 'benchmark_return', 'rel_ret', 'relative_return',
    'distribution',
))
FORBIDDEN_LOOKAHEAD_FIELDS = frozenset(('adj_close', 'adjusted_close'))
CROSS_SECTIONALLY_CONSTANT_FIELDS = frozenset(('mkt_ret', 'benchmark_return'))
ASSET_VARYING_FIELDS = RAW_FIELDS - CROSS_SECTIONALLY_CONSTANT_FIELDS

TS_MIN_WINDOWS = {
    'delay': 0,
    'delta': 1, 'ts_mean': 1, 'ts_sum': 1, 'ts_min': 1, 'ts_max': 1,
    'ts_ema': 1, 'ts_decay_linear': 1, 'ts_return': 1, 'ts_drawdown': 1,
    'ts_std': 2, 'ts_rank': 2, 'ts_zscore': 2, 'ts_argmax': 2, 'ts_argmin': 2,
    'ts_skew': 3,
}
TS_FUNCS = frozenset(TS_MIN_WINDOWS)
TS_PAIR_FUNCS = frozenset(('ts_corr', 'ts_cov', 'ts_beta'))
CS_FUNCS = frozenset(('cs_rank', 'cs_zscore', 'cs_demean', 'cs_winsorize', 'cs_scale'))
ELEM_FUNCS = frozenset(('abs', 'log', 'log1p', 'sqrt', 'sign', 'clip', 'power', 'where', 'max', 'min'))
ALL_FUNCS = TS_FUNCS | TS_PAIR_FUNCS | CS_FUNCS | ELEM_FUNCS | {'factor'}


# ---------------------------------------------------------------------------
# Panel Extraction (self-contained, strictly causal, daily & intraday)
# ---------------------------------------------------------------------------

def extract_panel_fields(panel: dict, benchmark: str) -> dict[str, Any]:
    """Extract aligned (T, N) arrays for candidate assets plus benchmark fields."""
    if benchmark not in panel['series']:
        raise ValueError(f'Benchmark {benchmark!r} is not in the panel')
    names = sorted(set(panel['series']) - {benchmark})
    if len(names) < 2:
        raise ValueError('Panel requires at least 2 candidate assets plus benchmark')

    if 'dates' in panel and isinstance(panel['series'][benchmark], list):
        dates = list(panel['dates'])
        if dates != sorted(set(dates)):
            raise ValueError('Daily panel dates must be unique and chronological')
        raw = np.asarray([panel['series'][sym] for sym in [*names, benchmark]], dtype=float).transpose(1, 0, 2)
        if raw.ndim != 3 or raw.shape[2] not in (5, 8):
            raise ValueError('Daily panel rows must contain 5 (legacy) or 8 (OHLCV+actions) columns')
        opens, closes, adj_closes, distributions, splits = raw[:, :, :5].transpose(2, 0, 1)
        for t, i in zip(*np.nonzero(splits), strict=True):
            split = splits[t, i]
            if t == 0 or split <= 0 or split == 1:
                raise ValueError('Split basis is unverified')
            gap = math.log(closes[t, i] / closes[t - 1, i]) - math.log(adj_closes[t, i] / adj_closes[t - 1, i])
            if abs(gap) > 0.10 or min(abs(math.log(split) + x) for x in (0, gap, -gap)) < 0.14:
                raise ValueError('Split-normalized execution prices are unverified')
        if raw.shape[2] == 8:
            highs, lows, volumes = raw[:, :, 5], raw[:, :, 6], raw[:, :, 7]
            if (not all(np.isfinite(x).all() for x in (highs, lows, volumes))
                    or (lows <= 0).any() or (lows > np.minimum(opens, closes) + 1e-12).any()
                    or (highs < np.maximum(opens, closes) - 1e-12).any() or (volumes < 0).any()):
                raise ValueError('Daily panel OHLCV columns failed finite bounds validation')
            daily_synthetic_hlv = False
        else:
            highs = np.maximum(opens, closes)
            lows = np.minimum(opens, closes)
            volumes = np.full_like(closes, np.nan)
            daily_synthetic_hlv = True
        entry_lag = 1
        periods_per_year = 252.0
    elif isinstance(panel['series'][benchmark], dict):
        all_syms = [*names, benchmark]
        stamps = set(panel['series'][benchmark])
        if len(stamps) < 10 or any(panel['series'][s].keys() != stamps for s in names):
            raise ValueError('Intraday panel needs at least 10 bars on the same clock for every symbol')
        dates = sorted(stamps, key=datetime.fromisoformat)
        t_len, n_all = len(dates), len(all_syms)
        opens = np.empty((t_len, n_all), dtype=float)
        highs = np.empty((t_len, n_all), dtype=float)
        lows = np.empty((t_len, n_all), dtype=float)
        closes = np.empty((t_len, n_all), dtype=float)
        volumes = np.empty((t_len, n_all), dtype=float)
        for j, sym in enumerate(all_syms):
            smap = panel['series'][sym]
            for i, ts in enumerate(dates):
                o, h, low, c, v = smap[ts]
                opens[i, j] = float(o)
                highs[i, j] = float(h)
                lows[i, j] = float(low)
                closes[i, j] = float(c)
                volumes[i, j] = float(v)
        adj_closes = closes.copy()
        distributions = np.zeros_like(closes)
        splits = np.zeros_like(closes)
        daily_synthetic_hlv = False
        entry_lag = 2
        interval = float(panel.get('interval_minutes', 15))
        periods_per_year = 252.0 * math.ceil(390.0 / max(1.0, interval))
    else:
        raise ValueError('Unsupported panel format for Factor Factory')

    if (not all(np.isfinite(x).all() and (x > 0).all() for x in (opens, closes, adj_closes))
            or not np.isfinite(distributions).all() or (distributions < 0).any()):
        raise ValueError('Panel needs finite positive prices and finite nonnegative distributions')

    t_len = len(dates)
    n_assets = len(names)
    close_ret_all = np.full((t_len, n_assets + 1), np.nan, dtype=float)
    close_ret_all[1:] = (closes[1:] + distributions[1:]) / closes[:-1] - 1.0
    asset_ret = close_ret_all[:, :-1]
    mkt_ret = np.repeat(close_ret_all[:, -1:], n_assets, axis=1)
    rel_ret = asset_ret - mkt_ret
    # Forward-compounded causal total-return price series computed strictly from causal ret
    # (anchored at observed close[0] so prefix tr_close[:cut] is invariant to future corporate actions).
    tr_growth = np.ones((t_len, n_assets), dtype=float)
    if t_len > 1:
        tr_growth[1:] = 1.0 + asset_ret[1:]
    tr_close = closes[0:1, :-1] * np.cumprod(tr_growth, axis=0)

    return {
        'dates': dates,
        'assets': names,
        'benchmark': benchmark,
        'entry_lag': entry_lag,
        'periods_per_year': periods_per_year,
        'daily_synthetic_hlv': daily_synthetic_hlv,
        'opens_all': opens,
        'distributions_all': distributions,
        'mkt_close_ret': close_ret_all[1:, -1],
        'fields': {
            'open': opens[:, :-1],
            'close': closes[:, :-1],
            'tr_close': tr_close,
            'high': highs[:, :-1],
            'low': lows[:, :-1],
            'volume': volumes[:, :-1],
            'distribution': distributions[:, :-1],
            'ret': asset_ret,
            'return': asset_ret,
            'mkt_ret': mkt_ret,
            'benchmark_return': mkt_ret,
            'rel_ret': rel_ret,
            'relative_return': rel_ret,
        },
    }


def forward_open_returns(opens: np.ndarray, distributions: np.ndarray, horizon: int, entry_lag: int) -> np.ndarray:
    t_len = opens.shape[0]
    out_len = t_len - horizon - entry_lag
    if out_len <= 0:
        raise ValueError(f'Panel too short for horizon={horizon} and entry_lag={entry_lag}')
    cum_dist = np.cumsum(distributions, axis=0)
    entry = slice(entry_lag, entry_lag + out_len)
    exit_ = slice(entry_lag + horizon, None)
    return (opens[exit_] + cum_dist[exit_] - cum_dist[entry]) / opens[entry] - 1.0


_forward_open_returns = forward_open_returns


# ---------------------------------------------------------------------------
# Strictly Causal Time-Series & Cross-Sectional Primitives
# ---------------------------------------------------------------------------

def _as_2d(value: Any, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(value, (int, float, np.number)):
        return np.full(shape, float(value), dtype=float)
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape:
        raise ValueError(f'Shape mismatch in factor expression: expected {shape}, got {arr.shape}')
    return arr


def _check_window(w: Any, *, min_w: int = 1) -> int:
    if isinstance(w, bool) or not isinstance(w, (int, np.integer)):
        raise ValueError(f'Window/lag parameter must be an integer, got {w!r}')
    val = int(w)
    if not min_w <= val <= MAX_WINDOW:
        raise ValueError(f'Window/lag parameter must be between {min_w} and {MAX_WINDOW}, got {val}')
    return val


def _ts_delay(x: np.ndarray, d: int) -> np.ndarray:
    d = _check_window(d, min_w=0)
    if d == 0:
        return x.copy()
    out = np.full_like(x, np.nan)
    if d < x.shape[0]:
        out[d:] = x[:-d]
    return out


def _ts_delta(x: np.ndarray, d: int) -> np.ndarray:
    return x - _ts_delay(x, _check_window(d, min_w=1))


def _ts_rolling(x: np.ndarray, w: int, fn) -> np.ndarray:
    w = _check_window(w, min_w=1)
    t_len, n_assets = x.shape
    out = np.full((t_len, n_assets), np.nan, dtype=float)
    if w > t_len:
        return out
    for t in range(w - 1, t_len):
        win = x[t - w + 1:t + 1]
        out[t] = fn(win)
    return out


def _ts_mean(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.mean(win[:, valid], axis=0)
    return out


def _ts_std(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=2)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.std(win[:, valid], axis=0, ddof=1)
    return out


def _ts_sum(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.sum(win[:, valid], axis=0)
    return out


def _ts_min(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.min(win[:, valid], axis=0)
    return out


def _ts_max(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.max(win[:, valid], axis=0)
    return out


def _ts_rank(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=2)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            sub = win[:, valid]
            last = sub[-1]
            less = np.sum(sub < last, axis=0)
            eq = np.sum(sub == last, axis=0)
            out[t, valid] = (less + 0.5 * (eq - 1.0)) / (w - 1.0)
    return out


def _ts_zscore(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=2)
    mu = _ts_mean(x, w)
    sd = _ts_std(x, w)
    return np.where(np.isfinite(sd) & (sd > 1e-12), (x - mu) / sd, np.nan)


def _ts_ema(x: np.ndarray, span: int) -> np.ndarray:
    span = _check_window(span, min_w=1)
    alpha = 2.0 / (span + 1.0)
    t_len, n_assets = x.shape
    out = np.full((t_len, n_assets), np.nan, dtype=float)
    for j in range(n_assets):
        val = np.nan
        for t in range(t_len):
            cur = x[t, j]
            if not math.isfinite(cur):
                continue
            val = cur if not math.isfinite(val) else alpha * cur + (1.0 - alpha) * val
            out[t, j] = val
    return out


def _ts_skew(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=3)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            sub = win[:, valid]
            mu = np.mean(sub, axis=0)
            diff = sub - mu
            sd = np.std(sub, axis=0, ddof=0)
            m3 = np.mean(diff ** 3, axis=0)
            out[t, valid] = np.where(sd > 1e-12, m3 / (sd ** 3), np.nan)
    return out


def _ts_decay_linear(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    weights = np.arange(1, w + 1, dtype=float)
    weights /= weights.sum()
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = weights @ win[:, valid]
    return out


def _ts_return(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    prev = _ts_delay(x, w)
    return np.where(np.isfinite(x) & np.isfinite(prev) & (np.abs(prev) > 1e-12), x / prev - 1.0, np.nan)


def _ts_drawdown(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=1)
    peak = _ts_max(x, w)
    return np.where(np.isfinite(x) & np.isfinite(peak) & (peak > 1e-12), x / peak - 1.0, np.nan)


def _ts_argmax(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=2)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.argmax(win[:, valid], axis=0) / float(w - 1)
    return out


def _ts_argmin(x: np.ndarray, w: int) -> np.ndarray:
    w = _check_window(w, min_w=2)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        win = x[t - w + 1:t + 1]
        valid = np.all(np.isfinite(win), axis=0)
        if valid.any():
            out[t, valid] = np.argmin(win[:, valid], axis=0) / float(w - 1)
    return out


def _ts_pair(x: np.ndarray, y: np.ndarray, w: int, mode: str) -> np.ndarray:
    w = _check_window(w, min_w=3)
    out = np.full_like(x, np.nan)
    for t in range(w - 1, x.shape[0]):
        wx = x[t - w + 1:t + 1]
        wy = y[t - w + 1:t + 1]
        valid = np.all(np.isfinite(wx), axis=0) & np.all(np.isfinite(wy), axis=0)
        if not valid.any():
            continue
        sx, sy = wx[:, valid], wy[:, valid]
        dx = sx - np.mean(sx, axis=0)
        dy = sy - np.mean(sy, axis=0)
        cov = np.sum(dx * dy, axis=0) / (w - 1.0)
        if mode == 'cov':
            out[t, valid] = cov
        elif mode == 'beta':
            vy = np.sum(dy * dy, axis=0) / (w - 1.0)
            out[t, valid] = np.where(vy > 1e-20, cov / vy, np.nan)
        else:
            vx = np.sum(dx * dx, axis=0) / (w - 1.0)
            vy = np.sum(dy * dy, axis=0) / (w - 1.0)
            denom = np.sqrt(np.maximum(vx * vy, 0.0))
            out[t, valid] = np.where(denom > 1e-12, cov / denom, np.nan)
    return out


def cs_rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        k = int(valid.sum())
        if k >= 2:
            out[t, valid] = (rankdata(row[valid], method='average') - 1.0) / (k - 1.0)
    return out


def cs_demean(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            out[t, valid] = row[valid] - np.mean(row[valid])
    return out


def cs_zscore(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            sub = row[valid]
            sd = float(np.std(sub, ddof=1))
            if sd > 1e-12:
                out[t, valid] = (sub - np.mean(sub)) / sd
    return out


def cs_winsorize(x: np.ndarray, p: float = 0.05) -> np.ndarray:
    p = float(p)
    if not 0.0 <= p < 0.5:
        raise ValueError('cs_winsorize quantile p must be in [0, 0.5)')
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            sub = row[valid]
            lo, hi = np.quantile(sub, [p, 1.0 - p])
            out[t, valid] = np.clip(sub, lo, hi)
    return out


def cs_scale(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            sub = row[valid]
            denom = float(np.sum(np.abs(sub)))
            if denom > 1e-12:
                out[t, valid] = sub / denom
    return out


# ---------------------------------------------------------------------------
# Safe AST Factor Expression Compiler & Evaluator
# ---------------------------------------------------------------------------

def _subtree_has_asset_variation(node: ast.AST) -> bool:
    """Return True if an AST subtree references at least one asset-varying field or library factor()."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in ASSET_VARYING_FIELDS:
            return True
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'factor':
            return True
    return False


def _const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant) and not isinstance(node.operand.value, bool)
            and isinstance(node.operand.value, (int, float))):
        val = float(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def validate_expression(expression: str) -> ast.Expression:
    """Parse and statically audit a Factor Factory DSL expression (no eval/exec/look-ahead)."""
    if not isinstance(expression, str) or not 1 <= len(expression.strip()) <= MAX_EXPRESSION_LENGTH:
        raise ValueError(f'Factor expression must be 1..{MAX_EXPRESSION_LENGTH} characters')
    try:
        tree = ast.parse(expression.strip(), mode='eval')
    except SyntaxError as exc:
        raise ValueError(f'Invalid factor expression syntax: {exc.msg}') from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError(f'Factor expression exceeds maximum complexity ({MAX_AST_NODES} AST nodes)')

    allowed_nodes = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Constant, ast.Load,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
        ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
    )
    func_name_nodes = {id(n.func) for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    unary_arity = {'cs_rank', 'cs_zscore', 'cs_demean', 'cs_scale', 'abs', 'log', 'log1p', 'sqrt', 'sign'}
    binary_arity = {'power', 'max', 'min'}
    ternary_arity = {'clip', 'where'}

    for node in nodes:
        if not isinstance(node, allowed_nodes):
            raise ValueError(f'Unsupported syntax node {type(node).__name__} in factor expression')
        if isinstance(node, ast.Name):
            if id(node) in func_name_nodes:
                continue
            if node.id in FORBIDDEN_LOOKAHEAD_FIELDS:
                raise ValueError(
                    f'Field {node.id!r} is forbidden due to backward-adjustment lookahead; '
                    'use causal "tr_close" (forward-compounded total-return close) or "close"/"ret" instead'
                )
            if node.id not in RAW_FIELDS:
                raise ValueError(f'Unknown identifier {node.id!r}; use fields {sorted(RAW_FIELDS)} or factor("name")')
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
                raise ValueError('Only numeric or string constants are permitted in factor expressions')
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError('Constants must be finite')

    for node in nodes:
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError('Use single binary comparisons in factor expressions')
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALL_FUNCS:
                name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise ValueError(f'Unsupported function {name!r}; allowed: {sorted(ALL_FUNCS)}')
            if node.keywords:
                raise ValueError('Use positional arguments in factor expressions')
            fname = node.func.id
            argc = len(node.args)
            if fname == 'factor':
                if (argc != 1 or not isinstance(node.args[0], ast.Constant)
                        or not isinstance(node.args[0].value, str) or not node.args[0].value.strip()):
                    raise ValueError('factor() requires exactly 1 nonempty string factor name/ID literal')
            elif fname in TS_FUNCS:
                if argc != 2:
                    raise ValueError(f'{fname} requires exactly 2 arguments (series, window), got {argc}')
                w_node = node.args[1]
                if (not isinstance(w_node, ast.Constant) or isinstance(w_node.value, bool)
                        or not isinstance(w_node.value, int)):
                    raise ValueError(f'{fname} window must be a nonnegative integer literal')
                _check_window(w_node.value, min_w=TS_MIN_WINDOWS[fname])
            elif fname in TS_PAIR_FUNCS:
                if argc != 3:
                    raise ValueError(f'{fname} requires exactly 3 arguments (x, y, window), got {argc}')
                w_node = node.args[2]
                if (not isinstance(w_node, ast.Constant) or isinstance(w_node.value, bool)
                        or not isinstance(w_node.value, int)):
                    raise ValueError(f'{fname} window must be an integer literal >= 3')
                _check_window(w_node.value, min_w=3)
            elif fname == 'cs_winsorize':
                if not 1 <= argc <= 2:
                    raise ValueError(f'cs_winsorize requires 1 or 2 arguments (x[, p]), got {argc}')
                if argc == 2:
                    p_val = _const_number(node.args[1])
                    if p_val is None or not 0.0 <= p_val < 0.5:
                        raise ValueError('cs_winsorize quantile p must be a numeric literal in [0, 0.5)')
                if not _subtree_has_asset_variation(node.args[0]):
                    raise ValueError('cs_winsorize cannot operate on a cross-sectionally constant expression')
            elif fname in unary_arity:
                if argc != 1:
                    raise ValueError(f'{fname} requires exactly 1 argument, got {argc}')
                if fname in CS_FUNCS and not _subtree_has_asset_variation(node.args[0]):
                    raise ValueError(f'{fname} cannot operate on a cross-sectionally constant expression')
            elif fname in binary_arity:
                if argc != 2:
                    raise ValueError(f'{fname} requires exactly 2 arguments, got {argc}')
            elif fname in ternary_arity:
                if argc != 3:
                    raise ValueError(f'{fname} requires exactly 3 arguments, got {argc}')
                if fname == 'clip':
                    lo, hi = _const_number(node.args[1]), _const_number(node.args[2])
                    if lo is not None and hi is not None and lo > hi:
                        raise ValueError(f'clip lower bound ({lo}) cannot exceed upper bound ({hi})')

    if not _subtree_has_asset_variation(tree.body):
        raise ValueError(
            'Factor expression is cross-sectionally constant/degenerate: '
            f'reference at least one asset-varying field ({sorted(ASSET_VARYING_FIELDS)}) or factor("name")'
        )
    return tree


def expression_dependencies(expression: str) -> dict[str, list[str]]:
    """Extract referenced raw fields and library factor names from an expression."""
    tree = validate_expression(expression)
    fields: set[str] = set()
    factors: set[str] = set()
    max_lookback = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in RAW_FIELDS:
            fields.add(node.id)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname == 'factor' and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                factors.add(node.args[0].value)
            elif fname in TS_FUNCS and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, int):
                max_lookback = max(max_lookback, int(node.args[1].value))
            elif fname in TS_PAIR_FUNCS and len(node.args) >= 3 and isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, int):
                max_lookback = max(max_lookback, int(node.args[2].value))
    return {'fields': sorted(fields), 'factors': sorted(factors), 'min_lookback': max_lookback}


def evaluate_expression(
    expression: str,
    panel: dict,
    *,
    benchmark: str,
    factor_inputs: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate a validated Factor Factory expression into a strictly causal (T, N) float array."""
    tree = validate_expression(expression)
    extracted = extract_panel_fields(panel, benchmark)
    fields = extracted['fields']
    shape = fields['close'].shape
    ext = factor_inputs or {}

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in fields:
                raise ValueError(f'Unknown field {node.id!r}')
            return fields[node.id]
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise ValueError('Unsupported unary operator')
        if isinstance(node, ast.BinOp):
            lhs, rhs = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.Div):
                r_arr = _as_2d(rhs, shape) if isinstance(lhs, np.ndarray) or isinstance(rhs, np.ndarray) else float(rhs)
                if isinstance(r_arr, np.ndarray):
                    l_arr = _as_2d(lhs, shape)
                    return np.where(np.isfinite(r_arr) & (np.abs(r_arr) > 1e-12), l_arr / r_arr, np.nan)
                return np.nan if abs(r_arr) <= 1e-12 else lhs / r_arr
            if isinstance(node.op, ast.Pow):
                return np.power(lhs, rhs)
            raise ValueError('Unsupported binary operator')
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError('Use single binary comparisons in factor expressions')
            lhs, rhs = _eval(node.left), _eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Lt):
                return lhs < rhs
            if isinstance(op, ast.LtE):
                return lhs <= rhs
            if isinstance(op, ast.Gt):
                return lhs > rhs
            if isinstance(op, ast.GtE):
                return lhs >= rhs
            if isinstance(op, ast.Eq):
                return lhs == rhs
            if isinstance(op, ast.NotEq):
                return lhs != rhs
            raise ValueError('Unsupported comparison operator')
        if isinstance(node, ast.Call):
            fname = node.func.id
            args = [_eval(a) for a in node.args]
            if fname == 'factor':
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError('factor() takes a single string factor name/ID')
                if args[0] not in ext:
                    raise ValueError(f'Referenced library factor {args[0]!r} is not supplied')
                return _as_2d(ext[args[0]], shape)
            if fname in TS_FUNCS:
                if len(args) != 2:
                    raise ValueError(f'{fname} requires 2 arguments (series, window)')
                x = _as_2d(args[0], shape)
                w = args[1]
                dispatch = {
                    'delay': _ts_delay, 'delta': _ts_delta, 'ts_mean': _ts_mean,
                    'ts_std': _ts_std, 'ts_sum': _ts_sum, 'ts_min': _ts_min,
                    'ts_max': _ts_max, 'ts_rank': _ts_rank, 'ts_zscore': _ts_zscore,
                    'ts_ema': _ts_ema, 'ts_skew': _ts_skew, 'ts_decay_linear': _ts_decay_linear,
                    'ts_return': _ts_return, 'ts_drawdown': _ts_drawdown,
                    'ts_argmax': _ts_argmax, 'ts_argmin': _ts_argmin,
                }
                return dispatch[fname](x, w)
            if fname in TS_PAIR_FUNCS:
                if len(args) != 3:
                    raise ValueError(f'{fname} requires 3 arguments (x, y, window)')
                mode = fname.removeprefix('ts_')
                return _ts_pair(_as_2d(args[0], shape), _as_2d(args[1], shape), args[2], mode)
            if fname == 'cs_rank':
                if len(args) != 1:
                    raise ValueError('cs_rank requires 1 argument')
                return cs_rank(_as_2d(args[0], shape))
            if fname == 'cs_zscore':
                if len(args) != 1:
                    raise ValueError('cs_zscore requires 1 argument')
                return cs_zscore(_as_2d(args[0], shape))
            if fname == 'cs_demean':
                if len(args) != 1:
                    raise ValueError('cs_demean requires 1 argument')
                return cs_demean(_as_2d(args[0], shape))
            if fname == 'cs_winsorize':
                if not 1 <= len(args) <= 2:
                    raise ValueError('cs_winsorize takes (x) or (x, p)')
                return cs_winsorize(_as_2d(args[0], shape), float(args[1]) if len(args) == 2 else 0.05)
            if fname == 'cs_scale':
                if len(args) != 1:
                    raise ValueError('cs_scale requires 1 argument')
                return cs_scale(_as_2d(args[0], shape))
            if fname == 'abs':
                return np.abs(_as_2d(args[0], shape))
            if fname == 'log':
                x = _as_2d(args[0], shape)
                return np.where(np.isfinite(x) & (x > 0), np.log(np.where(x > 0, x, 1.0)), np.nan)
            if fname == 'log1p':
                x = _as_2d(args[0], shape)
                return np.where(np.isfinite(x) & (x > -1.0), np.log1p(np.where(x > -1.0, x, 0.0)), np.nan)
            if fname == 'sqrt':
                x = _as_2d(args[0], shape)
                return np.where(np.isfinite(x) & (x >= 0), np.sqrt(np.where(x >= 0, x, 0.0)), np.nan)
            if fname == 'sign':
                return np.sign(_as_2d(args[0], shape))
            if fname == 'clip':
                if len(args) != 3:
                    raise ValueError('clip requires (x, lo, hi)')
                return np.clip(_as_2d(args[0], shape), float(args[1]), float(args[2]))
            if fname == 'power':
                if len(args) != 2:
                    raise ValueError('power requires (x, p)')
                x = _as_2d(args[0], shape)
                p = float(args[1])
                return np.sign(x) * np.power(np.abs(x), p)
            if fname == 'where':
                if len(args) != 3:
                    raise ValueError('where requires (cond, a, b)')
                return np.where(args[0], _as_2d(args[1], shape), _as_2d(args[2], shape))
            if fname == 'max':
                if len(args) != 2:
                    raise ValueError('max requires (a, b)')
                return np.fmax(_as_2d(args[0], shape), _as_2d(args[1], shape))
            if fname == 'min':
                if len(args) != 2:
                    raise ValueError('min requires (a, b)')
                return np.fmin(_as_2d(args[0], shape), _as_2d(args[1], shape))
        raise ValueError(f'Cannot evaluate AST node {type(node).__name__}')

    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        result = _as_2d(_eval(tree), shape)
    result = np.where(np.isfinite(result), result, np.nan)
    return result, extracted


def verify_causal_invariance(
    expression: str,
    panel: dict,
    *,
    benchmark: str,
    factor_inputs: dict[str, np.ndarray] | None = None,
) -> bool:
    """Independently verify that mutating future bars never alters prefix factor outputs."""
    base, extracted = evaluate_expression(expression, panel, benchmark=benchmark, factor_inputs=factor_inputs)
    t_len = len(extracted['dates'])
    if t_len < 3:
        raise ValueError('Causality verification needs at least three observations')
    cut = max(2, t_len - max(2, t_len // 5))
    mutated = copy.deepcopy(panel)
    if 'dates' in mutated and isinstance(mutated['series'][benchmark], list):
        # Use a different backward adjustment for each symbol. Apply the
        # same suffix shock to raw and adjusted prices so existing split
        # consistency checks remain valid at and beyond the cut.
        for rank, sym in enumerate(sorted(mutated['series']), 1):
            multiplier = 0.4 + rank / (2 * (len(mutated['series']) + 1))
            for idx, row in enumerate(mutated['series'][sym]):
                if idx < cut:
                    mutated['series'][sym][idx] = [row[0], row[1], row[2] * multiplier, *row[3:]]
                    continue
                shock = 1.9 + rank / len(mutated['series'])
                revised = [row[0] * shock, row[1] * shock, row[2] * shock * multiplier,
                           row[3] * shock, row[4]]
                if len(row) >= 8:
                    revised += [row[5] * shock, row[6] * shock, row[7] * 3.0 + 100.0]
                mutated['series'][sym][idx] = revised
    else:
        dates = extracted['dates']
        for sym in mutated['series']:
            for ts in dates[cut:]:
                o, h, low, c, v = mutated['series'][sym][ts]
                mutated['series'][sym][ts] = [o * 1.9 + 5.0, h * 2.2 + 9.0, low * 1.8 + 4.0, c * 2.1 + 7.0, v * 3.0 + 100.0]
    mut_inputs = None
    if factor_inputs:
        mut_inputs = {}
        for k, arr in factor_inputs.items():
            dup = np.array(arr, dtype=float, copy=True)
            dup[cut:] = np.where(np.isfinite(dup[cut:]), dup[cut:] * 2.5 + 11.0, 99.0)
            mut_inputs[k] = dup
    perturbed, _ = evaluate_expression(expression, mutated, benchmark=benchmark, factor_inputs=mut_inputs)
    a, b = base[:cut], perturbed[:cut]
    same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
    if not bool(np.all(same)):
        raise ValueError('Causal look-ahead leakage detected: future bar mutation altered prefix factor values')
    return True


# ---------------------------------------------------------------------------
# Cross-Sectional Normalization, Neutralization & Orthogonalization
# ---------------------------------------------------------------------------

def normalize_scores(matrix: np.ndarray, *, method: str = 'winsorized_zscore', clip: float = 3.0) -> np.ndarray:
    """Normalize a (T, N) factor score matrix cross-sectionally at each decision date."""
    arr = np.asarray(matrix, dtype=float)
    if method == 'none':
        return arr.copy()
    if method == 'rank':
        return cs_rank(arr) - 0.5
    if method == 'zscore':
        return cs_zscore(arr)
    if method == 'winsorized_zscore':
        z = cs_zscore(cs_winsorize(arr, 0.05))
        return np.clip(z, -float(clip), float(clip))
    if method == 'mad_zscore':
        out = np.full_like(arr, np.nan)
        for t in range(arr.shape[0]):
            row = arr[t]
            valid = np.isfinite(row)
            if valid.sum() >= 3:
                sub = row[valid]
                med = float(np.median(sub))
                mad = float(np.median(np.abs(sub - med))) * 1.4826
                if mad > 1e-12:
                    out[t, valid] = np.clip((sub - med) / mad, -float(clip), float(clip))
        return out
    raise ValueError(f'Unsupported normalization method {method!r}')


def neutralize_scores(
    matrix: np.ndarray,
    *,
    extracted: dict[str, Any] | None = None,
    exposures: tuple[str, ...] = (),
    group_labels: dict[str, str] | None = None,
    lookback: int = 20,
) -> np.ndarray:
    """Cross-sectionally residualize factor scores against groups and/or strictly causal risk exposures."""
    arr = np.asarray(matrix, dtype=float)
    if not exposures and not group_labels:
        return arr.copy()
    t_len, n_assets = arr.shape
    design_mats: list[np.ndarray] = []

    if exposures:
        if extracted is None:
            raise ValueError('extracted panel fields required for risk-exposure neutralization')
        fields = extracted['fields']
        for exp in exposures:
            if exp == 'beta':
                design_mats.append(_ts_pair(fields['ret'], fields['mkt_ret'], lookback, 'beta'))
            elif exp == 'vol':
                design_mats.append(_ts_std(fields['ret'], lookback))
            elif exp == 'log_price':
                design_mats.append(np.log(np.maximum(fields['close'], 1e-12)))
            elif exp == 'momentum':
                design_mats.append(_ts_return(fields['tr_close'], lookback))
            else:
                raise ValueError(f'Unsupported neutralization exposure {exp!r}; choose from beta, vol, log_price, momentum')

    group_cols: np.ndarray | None = None
    if group_labels and extracted is not None:
        assets = extracted['assets']
        labels = [str(group_labels.get(a, 'Unclassified')) for a in assets]
        unique = sorted(set(labels))
        if len(unique) >= 2:
            group_cols = np.zeros((n_assets, len(unique)), dtype=float)
            for j, lbl in enumerate(labels):
                group_cols[j, unique.index(lbl)] = 1.0

    out = np.full_like(arr, np.nan)
    for t in range(t_len):
        y = arr[t]
        valid = np.isfinite(y)
        cols = []
        if group_cols is not None:
            cols.append(group_cols)
        else:
            cols.append(np.ones((n_assets, 1), dtype=float))
        for dm in design_mats:
            col = dm[t]
            valid = valid & np.isfinite(col)
            cols.append(col[:, None])
        x_full = np.hstack(cols)
        k_valid = int(valid.sum())
        if k_valid <= x_full.shape[1]:
            out[t, valid] = y[valid] - np.mean(y[valid]) if k_valid >= 2 else np.nan
            continue
        xv = x_full[valid]
        yv = y[valid]
        coef, *_ = np.linalg.lstsq(xv, yv, rcond=None)
        out[t, valid] = yv - xv @ coef
    return out


def orthogonalize_factors(
    factor_matrices: dict[str, np.ndarray],
    *,
    method: str = 'symmetric',
) -> dict[str, np.ndarray]:
    """Orthogonalize a set of (T, N) factor matrices cross-sectionally at each decision time t.

    Supports Lowdin symmetric orthogonalization (`symmetric`, preserving equal proximity to
    original factors) and sequential Gram-Schmidt (`gram_schmidt`, preserving dict order).
    """
    names = list(factor_matrices)
    if len(names) < 2:
        return {k: np.array(v, dtype=float, copy=True) for k, v in factor_matrices.items()}
    if method not in ('symmetric', 'gram_schmidt'):
        raise ValueError(f'Unsupported orthogonalization method {method!r}')

    first = np.asarray(factor_matrices[names[0]], dtype=float)
    t_len, n_assets = first.shape
    k = len(names)
    cube = np.stack([np.asarray(factor_matrices[nm], dtype=float) for nm in names], axis=-1)  # (T, N, K)
    out = np.full_like(cube, np.nan)

    for t in range(t_len):
        mat = cube[t]  # (N, K)
        valid = np.all(np.isfinite(mat), axis=1)
        if int(valid.sum()) <= k:
            continue
        sub = mat[valid]
        sub = sub - np.mean(sub, axis=0)
        sd = np.std(sub, axis=0, ddof=1)
        if np.any(sd <= 1e-12):
            continue
        z = sub / sd
        if method == 'symmetric':
            from scipy.linalg import eigh

            gram = (z.T @ z) / max(1, len(z) - 1)
            eigvals, eigvecs = eigh(gram)
            eigvals = np.maximum(eigvals, 1e-8)
            inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
            out[t, valid] = z @ inv_sqrt
        else:
            q = np.zeros_like(z)
            for j in range(k):
                v = z[:, j].copy()
                for prev in range(j):
                    denom = float(q[:, prev] @ q[:, prev])
                    if denom > 1e-12:
                        v -= (float(v @ q[:, prev]) / denom) * q[:, prev]
                norm = float(np.std(v, ddof=1))
                q[:, j] = v / norm if norm > 1e-12 else np.nan
            out[t, valid] = q

    return {nm: out[:, :, idx] for idx, nm in enumerate(names)}


# ---------------------------------------------------------------------------
# Comprehensive Factor Evaluation & Redundancy Diagnostics
# ---------------------------------------------------------------------------

def hac_mean(series: np.ndarray, maxlags: int) -> dict[str, Any]:
    raw = np.asarray(series, dtype=float)
    arr = raw[np.isfinite(raw)]
    n = len(arr)
    out: dict[str, Any] = {
        'n': int(n),
        'mean': float(np.mean(arr)) if n else None,
        'std': float(np.std(arr, ddof=1)) if n > 1 else None,
        'hac_t': None,
        'hac_p': None,
    }
    if n < max(8, 4 * maxlags) or (out['std'] or 0.0) <= 1e-12:
        return out
    # Reject interior gaps (NaNs between first and last finite observation) because dropping them
    # collapses non-adjacent dates onto Newey-West lag distances.
    finite_idx = np.flatnonzero(np.isfinite(raw))
    if len(finite_idx) == 0 or (finite_idx[-1] - finite_idx[0] + 1) != n:
        return out
    try:
        import statsmodels.api as sm

        fit = sm.OLS(arr, np.ones((n, 1))).fit(cov_type='HAC', cov_kwds={'maxlags': int(maxlags)})
        out.update(
            mean=float(fit.params[0]),
            hac_se=float(fit.bse[0]),
            hac_t=float(fit.tvalues[0]),
            hac_p=float(fit.pvalues[0]),
            maxlags=int(maxlags),
        )
    except Exception:
        pass
    return out


_hac_mean = hac_mean


def _standardized_cross_sectional_ranks(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (unit-norm centered ranks Z, finite_mask, valid_row_mask) for vectorized Spearman correlation."""
    from scipy.stats import rankdata

    arr = np.asarray(matrix, dtype=float)
    finite = np.isfinite(arr)
    counts = finite.sum(axis=1)
    ranks = rankdata(arr, axis=1, method='average', nan_policy='omit')
    ranks_z = np.where(finite, ranks, 0.0)
    means = np.divide(ranks_z.sum(axis=1), counts, out=np.zeros(arr.shape[0], dtype=float), where=counts > 0)
    centered = np.where(finite, ranks - means[:, None], 0.0)
    norms = np.sqrt(np.sum(centered * centered, axis=1))
    valid_rows = (counts >= 3) & (norms > 1e-12)
    z = np.divide(centered, norms[:, None], out=np.zeros_like(centered), where=valid_rows[:, None])
    return z, finite, valid_rows


def _pair_rank_corr_precomputed(
    a: np.ndarray,
    za: np.ndarray,
    fa: np.ndarray,
    va: np.ndarray,
    b: np.ndarray,
    zb: np.ndarray,
    fb: np.ndarray,
    vb: np.ndarray,
) -> float | None:
    from scipy.stats import rankdata

    t_common = min(a.shape[0], b.shape[0])
    if t_common <= 0 or a.shape[1] != b.shape[1]:
        return None
    fa_c, fb_c = fa[:t_common], fb[:t_common]
    common = fa_c & fb_c
    common_counts = common.sum(axis=1)
    same_mask = va[:t_common] & vb[:t_common] & np.all(fa_c == fb_c, axis=1)
    vals: list[float] = []
    if same_mask.any():
        dots = np.sum(za[:t_common][same_mask] * zb[:t_common][same_mask], axis=1)
        finite_dots = dots[np.isfinite(dots)]
        if len(finite_dots):
            vals.extend(finite_dots.tolist())
    diff_rows = np.flatnonzero((common_counts >= 3) & ~same_mask)
    for t in diff_rows:
        m = common[t]
        ra = rankdata(a[t, m], method='average')
        rb = rankdata(b[t, m], method='average')
        da = ra - np.mean(ra)
        db = rb - np.mean(rb)
        na = float(np.linalg.norm(da))
        nb = float(np.linalg.norm(db))
        if na > 1e-12 and nb > 1e-12:
            rho = float((da @ db) / (na * nb))
            if math.isfinite(rho):
                vals.append(rho)
    return float(np.mean(vals)) if vals else None


def vectorized_rank_correlations(
    candidate: np.ndarray,
    siblings: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Compute vectorized cross-sectional Spearman rank correlations against all sibling matrices."""
    if not siblings:
        return []
    cand = np.asarray(candidate, dtype=float)
    za, fa, va = _standardized_cross_sectional_ranks(cand)
    corrs: list[dict[str, Any]] = []
    for other_id, other_mat in sorted(siblings.items()):
        mat = np.asarray(other_mat, dtype=float)
        if mat.ndim != 2 or mat.shape[1] != cand.shape[1]:
            continue
        zb, fb, vb = _standardized_cross_sectional_ranks(mat)
        rho = _pair_rank_corr_precomputed(cand, za, fa, va, mat, zb, fb, vb)
        if rho is not None:
            corrs.append({'factor': other_id, 'rank_corr': round(rho, 4), 'abs_rank_corr': round(abs(rho), 4)})
    corrs.sort(key=lambda item: -item['abs_rank_corr'])
    return corrs


def pairwise_rank_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Mean cross-sectional Spearman rank correlation across common finite decision bars."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.ndim != 2 or arr_b.ndim != 2 or arr_a.shape[1] != arr_b.shape[1]:
        return None
    za, fa, va = _standardized_cross_sectional_ranks(arr_a)
    zb, fb, vb = _standardized_cross_sectional_ranks(arr_b)
    return _pair_rank_corr_precomputed(arr_a, za, fa, va, arr_b, zb, fb, vb)


def evaluate_factor_matrix(
    scores: np.ndarray,
    extracted: dict[str, Any],
    *,
    factor_name: str = 'candidate',
    horizons: tuple[int, ...] = (1, 5, 10, 20),
    quantiles: int = 3,
    cost_bps_per_side: float = 5.0,
    normalize: str = 'winsorized_zscore',
    neutralize: tuple[str, ...] = (),
    group_labels: dict[str, str] | None = None,
    neutralize_lookback: int = 20,
    existing_factors: dict[str, np.ndarray] | None = None,
    redundancy_threshold: float = 0.70,
) -> dict[str, Any]:
    """Run full Factor Factory evaluation on a (T, N) score matrix."""
    from scipy.stats import kurtosis, pearsonr, skew, spearmanr

    dates = extracted['dates']
    assets = extracted['assets']
    opens = extracted['opens_all']
    distributions = extracted['distributions_all']
    entry_lag = extracted['entry_lag']
    periods_per_year = extracted['periods_per_year']
    mkt_close_ret = extracted['mkt_close_ret']

    horizons = tuple(sorted({int(h) for h in horizons if isinstance(h, int) and 1 <= h <= MAX_WINDOW}))
    if not horizons:
        raise ValueError(f'Supply at least one horizon between 1 and {MAX_WINDOW}')
    if not 2 <= quantiles <= 5:
        raise ValueError('quantiles must be between 2 and 5')

    proc = scores
    if neutralize or group_labels:
        proc = neutralize_scores(proc, extracted=extracted, exposures=neutralize,
                                 group_labels=group_labels, lookback=neutralize_lookback)
    proc = normalize_scores(proc, method=normalize)

    has_variation = any(
        int(np.isfinite(row).sum()) >= 2 and float(np.std(row[np.isfinite(row)])) > 1e-12
        for row in proc
    )
    if not has_variation:
        raise ValueError(
            f'Degenerate or constant cross-section for factor {factor_name!r}: '
            'zero cross-sectional variation across all decision bars'
        )

    t_len = len(dates)
    coverage = float(np.mean(np.isfinite(proc)))

    # Multi-lag rank autocorrelation (signal persistence)
    autocorr: dict[str, float | None] = {}
    for lag in (1, 5, 20):
        rhos = []
        for t in range(lag, t_len):
            s0, s1 = proc[t - lag], proc[t]
            valid = np.isfinite(s0) & np.isfinite(s1)
            if valid.sum() >= 3 and np.std(s0[valid]) > 1e-12 and np.std(s1[valid]) > 1e-12:
                r = float(spearmanr(s0[valid], s1[valid]).statistic)
                if math.isfinite(r):
                    rhos.append(r)
        autocorr[f'lag_{lag}'] = float(np.mean(rhos)) if rhos else None

    # Signal-weight long-short L1 turnover (dollar-neutral unit-gross portfolio from demeaned scores)
    ls_weights = np.zeros_like(proc)
    for t in range(t_len):
        row = proc[t]
        valid = np.isfinite(row)
        if valid.sum() >= 2:
            dm = row[valid] - np.mean(row[valid])
            l1 = float(np.sum(np.abs(dm)))
            if l1 > 1e-12:
                ls_weights[t, valid] = dm / l1  # unit gross exposure (sum |w| = 1)

    turn_series = []
    for t in range(1, t_len):
        if np.any(ls_weights[t] != 0) and np.any(ls_weights[t - 1] != 0):
            turn_series.append(float(np.sum(np.abs(ls_weights[t] - ls_weights[t - 1]))))
    mean_daily_turnover = float(np.mean(turn_series)) if turn_series else None

    # Top/bottom quantile membership turnover (Alphalens-style)
    top_turns, bot_turns = [], []
    prev_top: set[int] | None = None
    prev_bot: set[int] | None = None
    for t in range(t_len):
        row = proc[t]
        valid_idx = np.flatnonzero(np.isfinite(row))
        if len(valid_idx) < max(3, quantiles):
            continue
        order = valid_idx[np.argsort(row[valid_idx], kind='stable')]
        bucket = max(1, len(order) // quantiles)
        cur_bot = set(order[:bucket].tolist())
        cur_top = set(order[-bucket:].tolist())
        if prev_top is not None and prev_bot is not None:
            top_turns.append(1.0 - len(cur_top & prev_top) / max(1, len(cur_top)))
            bot_turns.append(1.0 - len(cur_bot & prev_bot) / max(1, len(cur_bot)))
        prev_top, prev_bot = cur_top, cur_bot

    by_horizon: dict[str, Any] = {}
    for h in horizons:
        if t_len <= h + entry_lag + 8:
            continue
        fwd = _forward_open_returns(opens, distributions, h, entry_lag=entry_lag)
        n_obs = len(fwd)
        rank_ics = np.full(n_obs, np.nan)
        pearson_ics = np.full(n_obs, np.nan)
        spreads = np.full(n_obs, np.nan)
        q_returns = [[] for _ in range(quantiles)]
        ls_gross = np.full(n_obs, np.nan)
        ls_net = np.full(n_obs, np.nan)
        ls_net_2x = np.full(n_obs, np.nan)

        cost_rate = cost_bps_per_side / 10_000.0
        w_eff = np.zeros_like(ls_weights[:n_obs])
        for t in range(n_obs):
            sig = proc[t]
            y = fwd[t, :-1]
            valid = np.isfinite(sig) & np.isfinite(y)
            if valid.sum() < max(3, quantiles):
                continue
            sv, yv = sig[valid], y[valid]
            if np.std(sv) <= 1e-12 or np.std(yv) <= 1e-12:
                continue
            rank_ics[t] = float(spearmanr(sv, yv).statistic)
            pearson_ics[t] = float(pearsonr(sv, yv).statistic)
            order = np.argsort(sv, kind='stable')
            bucket = max(1, len(order) // quantiles)
            for q in range(quantiles):
                lo_i = q * bucket
                hi_i = (q + 1) * bucket if q < quantiles - 1 else len(order)
                q_returns[q].append(float(np.mean(yv[order[lo_i:hi_i]])))
            spreads[t] = float(np.mean(yv[order[-bucket:]]) - np.mean(yv[order[:bucket]]))

            # Factor-weighted long-short gross and cost-adjusted returns (rebalanced every h periods approx)
            w_t = ls_weights[t]
            if np.any(w_t != 0):
                if np.any((w_t != 0) & ~np.isfinite(y)):
                    # Re-center and L1-normalize on assets with finite forward returns to preserve dollar neutrality.
                    w_tmp = np.zeros_like(w_t)
                    sv_c = sv - np.mean(sv)
                    l1 = float(np.sum(np.abs(sv_c)))
                    if l1 > 1e-12:
                        w_tmp[valid] = sv_c / l1
                    w_t = w_tmp
                w_eff[t] = w_t
                if np.any(w_t != 0):
                    gross_r = float(np.sum(w_t[valid] * y[valid]))
                    # One-way rebalance turnover over h periods vs prior h-bar realized weights
                    w_prev = w_eff[t - h] if t >= h else np.zeros_like(w_t)
                    turn_h = float(np.sum(np.abs(w_t - w_prev)))
                    ls_gross[t] = gross_r
                    ls_net[t] = gross_r - cost_rate * turn_h
                    ls_net_2x[t] = gross_r - 2.0 * cost_rate * turn_h

        ric_stats = _hac_mean(rank_ics, maxlags=max(1, h - 1))
        pic_stats = _hac_mean(pearson_ics, maxlags=max(1, h - 1))
        spread_stats = _hac_mean(spreads, maxlags=max(1, h - 1))
        finite_ric = rank_ics[np.isfinite(rank_ics)]
        ic_ir = (ric_stats['mean'] / ric_stats['std']) if ric_stats.get('std') and ric_stats['std'] > 1e-12 else None
        hit_rate = float(np.mean(finite_ric > 0)) if len(finite_ric) else None
        q_means = [float(np.mean(qr)) if qr else None for qr in q_returns]
        monotonicity = (
            float(spearmanr(np.arange(quantiles), q_means).statistic)
            if all(v is not None for v in q_means) and np.std(q_means) > 1e-12 else None
        )

        # Breakeven transaction cost in bps per side for factor-weighted L/S
        finite_g = ls_gross[np.isfinite(ls_gross)]
        finite_n = ls_net[np.isfinite(ls_net)]
        finite_n2 = ls_net_2x[np.isfinite(ls_net_2x)]
        mean_gross = float(np.mean(finite_g)) if len(finite_g) else None
        mean_net = float(np.mean(finite_n)) if len(finite_n) else None
        mean_net_2x = float(np.mean(finite_n2)) if len(finite_n2) else None
        breakeven_bps = None
        if mean_gross is not None and mean_net is not None and cost_bps_per_side > 0:
            cost_drag = mean_gross - mean_net
            if cost_drag > 1e-12:
                breakeven_bps = float((mean_gross / cost_drag) * cost_bps_per_side)

        # Sub-period stability and rolling decay trend
        stability: dict[str, Any] = {'status': 'insufficient_sample'}
        if len(finite_ric) >= 16:
            mid = len(finite_ric) // 2
            first_ic, second_ic = float(np.mean(finite_ric[:mid])), float(np.mean(finite_ric[mid:]))
            idx_x = np.arange(len(finite_ric), dtype=float)
            slope = float(np.polyfit(idx_x, finite_ric, 1)[0])
            # Regime slices using strictly prior benchmark returns (20-bar window ending at decision t)
            regimes: dict[str, float | None] = {}
            valid_ts = np.flatnonzero(np.isfinite(rank_ics))
            if len(mkt_close_ret) >= 20:
                up_ics, down_ics, hi_vol_ics, lo_vol_ics = [], [], [], []
                vols = []
                for ti in valid_ts:
                    if ti >= 20:
                        win_m = mkt_close_ret[ti - 20:ti]
                        vols.append((ti, float(np.std(win_m, ddof=1)), float(np.prod(1.0 + win_m) - 1.0)))
                if vols:
                    med_v = float(np.median([v[1] for v in vols]))
                    for ti, v_m, tr_m in vols:
                        val = float(rank_ics[ti])
                        (up_ics if tr_m >= 0 else down_ics).append(val)
                        (hi_vol_ics if v_m >= med_v else lo_vol_ics).append(val)
                    regimes = {
                        'prior_benchmark_up_ic': float(np.mean(up_ics)) if len(up_ics) >= 4 else None,
                        'prior_benchmark_down_ic': float(np.mean(down_ics)) if len(down_ics) >= 4 else None,
                        'high_vol_ic': float(np.mean(hi_vol_ics)) if len(hi_vol_ics) >= 4 else None,
                        'low_vol_ic': float(np.mean(lo_vol_ics)) if len(lo_vol_ics) >= 4 else None,
                    }
            decayed = (
                abs(first_ic) > 0.02
                and (first_ic * second_ic < 0 or abs(second_ic) < 0.35 * abs(first_ic))
            )
            stability = {
                'status': 'computed',
                'first_half_rank_ic': first_ic,
                'second_half_rank_ic': second_ic,
                'ic_trend_slope_per_bar': slope,
                'decay_warning': bool(decayed),
                'regimes': regimes,
            }

        by_horizon[str(h)] = {
            'sessions': ric_stats['n'],
            'rank_ic': ric_stats,
            'pearson_ic': {
                'mean': pic_stats.get('mean'), 'hac_t': pic_stats.get('hac_t'), 'hac_p': pic_stats.get('hac_p'),
            },
            'ic_ir': float(ic_ir) if ic_ir is not None else None,
            'ic_hit_rate': hit_rate,
            'ic_skew': float(skew(finite_ric, bias=False)) if len(finite_ric) >= 8 else None,
            'ic_kurtosis': float(kurtosis(finite_ric, fisher=False, bias=False)) if len(finite_ric) >= 8 else None,
            'quantile_mean_returns': q_means,
            'quantile_monotonicity': monotonicity,
            'top_minus_bottom_spread': spread_stats,
            'factor_weighted_ls': {
                'mean_gross_return': mean_gross,
                'mean_net_return': mean_net,
                'mean_double_cost_return': mean_net_2x,
                'cost_bps_per_side': cost_bps_per_side,
                'breakeven_cost_bps': breakeven_bps,
            },
            'stability': stability,
        }

    # Redundancy / correlation audit against existing library factors (vectorized across ALL siblings)
    redundancy: dict[str, Any] = {
        'compared_count': 0, 'max_abs_rank_corr': None, 'redundancy_threshold': redundancy_threshold,
        'redundant': False, 'redundant_with': [], 'correlated_factors': [],
    }
    if existing_factors:
        corrs = vectorized_rank_correlations(proc, existing_factors)
        max_abs = corrs[0]['abs_rank_corr'] if corrs else None
        redundant_with = [c['factor'] for c in corrs if c['abs_rank_corr'] >= redundancy_threshold]
        redundancy = {
            'compared_count': len(corrs),
            'max_abs_rank_corr': max_abs,
            'redundancy_threshold': redundancy_threshold,
            'redundant': bool(max_abs is not None and max_abs >= redundancy_threshold),
            'redundant_with': redundant_with,
            'correlated_factors': corrs[:8],
        }

    return {
        'engine': VERSION,
        'grade': 'retrospective exploratory factor factory diagnostic',
        'factor_name': factor_name,
        'benchmark': extracted['benchmark'],
        'assets': assets,
        'date_range': [dates[0], dates[-1]],
        'periods_per_year': float(periods_per_year),
        'entry_lag_bars': entry_lag,
        'preprocessing': {
            'normalize': normalize,
            'neutralize': list(neutralize),
            'group_neutralized': bool(group_labels),
        },
        'coverage': round(coverage, 4),
        'signal_rank_autocorr': autocorr,
        'turnover': {
            'mean_signal_l1_turnover': mean_daily_turnover,
            'top_quantile_membership_turnover': float(np.mean(top_turns)) if top_turns else None,
            'bottom_quantile_membership_turnover': float(np.mean(bot_turns)) if bot_turns else None,
        },
        'by_horizon': by_horizon,
        'redundancy': redundancy,
        'limitations': [
            'Retrospective panel with fixed membership; does not verify historical constituents or delistings.',
            f'Forward returns enter {entry_lag} bar(s) after decision and hold h bars; HAC inference is exploratory.',
            'Factor diagnostics never qualify a strategy or confer broker execution authority.',
            *(
                ['Daily panel does not include true intraday High/Low/Volume (high/low are derived from open/close and volume is NaN).']
                if extracted.get('daily_synthetic_hlv') else []
            ),
        ],
    }


def evaluate_expression_factor(
    panel: dict,
    *,
    expression: str,
    benchmark: str,
    factor_name: str = 'expression_factor',
    horizons: tuple[int, ...] = (1, 5, 10, 20),
    quantiles: int = 3,
    cost_bps_per_side: float = 5.0,
    normalize: str = 'winsorized_zscore',
    neutralize: tuple[str, ...] = (),
    group_labels: dict[str, str] | None = None,
    factor_inputs: dict[str, np.ndarray] | None = None,
    existing_factors: dict[str, np.ndarray] | None = None,
    verify_causality: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate a DSL expression with optional causal prefix-invariance verification."""
    if verify_causality:
        verify_causal_invariance(expression, panel, benchmark=benchmark, factor_inputs=factor_inputs)
    raw_scores, extracted = evaluate_expression(expression, panel, benchmark=benchmark, factor_inputs=factor_inputs)
    report = evaluate_factor_matrix(
        raw_scores, extracted,
        factor_name=factor_name, horizons=horizons, quantiles=quantiles,
        cost_bps_per_side=cost_bps_per_side, normalize=normalize,
        neutralize=neutralize, group_labels=group_labels,
        existing_factors=existing_factors,
    )
    report['expression'] = expression.strip()
    report['expression_digest'] = fingerprint(expression.strip())
    report['causal_verified'] = bool(verify_causality)
    return report, raw_scores


FAIL_REDUNDANT = 'FAIL_REDUNDANT'
FAIL_SIGN_FLIP = 'FAIL_SIGN_FLIP'
FAIL_NO_SIGNAL = 'FAIL_NO_SIGNAL'
FAIL_TURNOVER = 'FAIL_TURNOVER'
FAIL_BETA_CONFOUND = 'FAIL_BETA_CONFOUND'
FAIL_OVERFIT_RISK = 'FAIL_OVERFIT_RISK'

FAILURE_CODE_PRIORITY: tuple[str, ...] = (
    FAIL_REDUNDANT,
    FAIL_SIGN_FLIP,
    FAIL_BETA_CONFOUND,
    FAIL_NO_SIGNAL,
    FAIL_TURNOVER,
    FAIL_OVERFIT_RISK,
)

FAILURE_ACTIONS: dict[str, str] = {
    FAIL_REDUNDANT: 'Abandon near-duplicate signal (|rho| >= 0.70) and switch economic mechanism.',
    FAIL_SIGN_FLIP: 'Audit formula polarity (higher = LONG) before discarding or negating.',
    FAIL_BETA_CONFOUND: 'Re-test within a homogeneous asset class or switch to exposure_mode="long_short".',
    FAIL_NO_SIGNAL: 'Abandon weak gross signal (|t| < 1.5), log to experience memory, and test a new mechanism.',
    FAIL_TURNOVER: 'Retain mechanism; apply smoothing/decay, turnover_buffer/min_trade_weight, or longer horizon.',
    FAIL_OVERFIT_RISK: 'Simplify feature set/hyperparameters or diversify risk via skfolio ("hrp"/"nco").',
}

BOND_ETFS: frozenset[str] = frozenset((
    'AGG', 'BIL', 'BIV', 'BKLN', 'BLV', 'BND', 'BNDX', 'BSV', 'EDV', 'EMB',
    'FLOT', 'GOVT', 'HYG', 'IEF', 'IEI', 'IGIB', 'IGSB', 'JNK', 'JPST', 'LQD',
    'MBB', 'MINT', 'MUB', 'SCHP', 'SGOV', 'SHV', 'SHY', 'SRLN', 'STIP', 'TBF',
    'TBT', 'TIP', 'TLT', 'TMF', 'TMV', 'USIG', 'VCIT', 'VCLT', 'VCSH', 'VGIT',
    'VGLT', 'VGSH', 'VMBS', 'VTEB', 'VTIP', 'VWOB', 'ZROZ',
))

FX_ETFS: frozenset[str] = frozenset((
    'BZF', 'CEW', 'CYB', 'EUO', 'FXA', 'FXB', 'FXC', 'FXE', 'FXF', 'FXS',
    'FXY', 'UDN', 'USDU', 'UUP', 'YCS',
))

COMMODITY_ETFS: frozenset[str] = frozenset((
    'BOIL', 'CPER', 'DBA', 'DBB', 'DBC', 'GLD', 'GSG', 'IAU', 'KOLD', 'PALL',
    'PDBC', 'PPLT', 'SGOL', 'SLV', 'UNG', 'USO',
))


def classify_symbol_asset_class(symbol: str) -> str:
    """Classify a ticker into broad asset class for homogeneous-universe checks."""
    sym = str(symbol or '').strip().upper().replace('.', '-')
    if sym in BOND_ETFS:
        return 'bond'
    if sym in FX_ETFS:
        return 'fx'
    if sym in COMMODITY_ETFS:
        return 'commodity'
    return 'equity'


def detect_mixed_asset_classes(symbols: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Detect whether a candidate universe mixes equities with bond or FX ETFs."""
    classes: dict[str, list[str]] = {}
    for sym in symbols or ():
        s = str(sym or '').strip()
        if not s:
            continue
        cls = classify_symbol_asset_class(s)
        classes.setdefault(cls, []).append(s)
    has_equity = bool(classes.get('equity'))
    non_eq_classes = [c for c in ('bond', 'fx') if classes.get(c)]
    mixed = bool(has_equity and non_eq_classes)
    warning = None
    if mixed:
        eq_sample = ','.join(sorted(classes['equity'])[:4])
        other_parts = [f"{c}=[{','.join(sorted(classes[c])[:4])}]" for c in non_eq_classes]
        warning = (
            f"Mixed asset-class universe detected: equity=[{eq_sample}] combined with "
            f"{' & '.join(other_parts)}; re-test within a homogeneous asset class or use long_short."
        )
    return {
        'mixed': mixed,
        'classes': {k: sorted(v) for k, v in sorted(classes.items())},
        'warning': warning,
    }


def ordered_failure_codes(codes: list[str] | set[str]) -> list[str]:
    seen = set(codes)
    return [code for code in FAILURE_CODE_PRIORITY if code in seen]


_ordered_failure_codes = ordered_failure_codes


def recommended_action_for(failure_codes: list[str], *, pass_message: str) -> str:
    """Return a deterministic 1-line recommended action from ordered failure_codes."""
    ordered = _ordered_failure_codes(failure_codes)
    if not ordered:
        return pass_message
    return FAILURE_ACTIONS[ordered[0]]


def _round_opt(value: Any, digits: int = 4) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return round(float(value), digits)
    return None


def factor_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Build a compact deterministic verdict summary from a full Factor Factory evaluation report."""
    by_h = report.get('by_horizon') or {}
    best_h = None
    best_key = (-1.0, -1.0)
    best_ic = None
    best_t = None
    best_be = None
    best_decay = False
    best_ls: dict[str, Any] = {}
    for h, row in by_h.items():
        ric = row.get('rank_ic') or {}
        ic_m = ric.get('mean')
        ic_t = ric.get('hac_t')
        key = (abs(ic_t) if isinstance(ic_t, (int, float)) else -1.0,
               abs(ic_m) if isinstance(ic_m, (int, float)) else -1.0)
        if key > best_key:
            best_key = key
            best_h = str(h)
            best_ic = ic_m
            best_t = ic_t
            best_ls = row.get('factor_weighted_ls') or {}
            best_be = best_ls.get('breakeven_cost_bps')
            best_decay = bool((row.get('stability') or {}).get('decay_warning'))
    red = report.get('redundancy') or {}
    redundant_with = list(red.get('redundant_with') or [])
    thr = float(red.get('redundancy_threshold', 0.70))
    if not redundant_with and red.get('redundant'):
        redundant_with = [c['factor'] for c in (red.get('correlated_factors') or []) if (c.get('abs_rank_corr') or 0.0) >= thr]
    max_abs_rho = _round_opt(red.get('max_abs_rank_corr'), 4)
    sign_flip_warning = bool(
        (isinstance(best_ic, (int, float)) and best_ic < -0.005)
        or (isinstance(best_t, (int, float)) and best_t < -1.5)
    )

    codes: list[str] = []
    if (max_abs_rho is not None and max_abs_rho >= thr) or bool(red.get('redundant')) or bool(redundant_with):
        codes.append(FAIL_REDUNDANT)
    if isinstance(best_t, (int, float)) and math.isfinite(best_t) and best_t <= -2.0:
        codes.append(FAIL_SIGN_FLIP)
    elif isinstance(best_t, (int, float)) and math.isfinite(best_t):
        if abs(best_t) < 1.5:
            codes.append(FAIL_NO_SIGNAL)
    elif by_h and (best_ic is None or (isinstance(best_ic, (int, float)) and abs(best_ic) < 0.01)):
        codes.append(FAIL_NO_SIGNAL)

    # Cost erosion on positive gross signal
    mean_gross = best_ls.get('mean_gross_return')
    mean_net = best_ls.get('mean_net_return')
    mean_net_2x = best_ls.get('mean_double_cost_return')
    cost_bps = float(best_ls.get('cost_bps_per_side') or 5.0)
    positive_gross_signal = (
        (isinstance(best_t, (int, float)) and best_t > 0.0)
        or (best_t is None and isinstance(best_ic, (int, float)) and best_ic > 0.0)
    )
    if positive_gross_signal and (
        (isinstance(mean_gross, (int, float)) and mean_gross > 0.0 and (
            (isinstance(mean_net, (int, float)) and mean_net <= 0.0)
            or (isinstance(mean_net_2x, (int, float)) and mean_net_2x <= 0.0)
            or (isinstance(best_be, (int, float)) and cost_bps > 0.0 and best_be < 2.0 * cost_bps)
        ))
        or (mean_gross is None and isinstance(best_t, (int, float)) and best_t >= 1.5
            and isinstance(best_be, (int, float)) and cost_bps > 0.0 and best_be < 2.0 * cost_bps)
    ):
        codes.append(FAIL_TURNOVER)

    mix = detect_mixed_asset_classes(report.get('assets') or [])
    if mix['mixed']:
        codes.append(FAIL_BETA_CONFOUND)
    elif isinstance(report.get('ew_excess_ir'), (int, float)) and math.isfinite(report['ew_excess_ir']) and report['ew_excess_ir'] <= 0.0:
        codes.append(FAIL_BETA_CONFOUND)

    ordered_codes = _ordered_failure_codes(codes)
    action = recommended_action_for(
        ordered_codes,
        pass_message='PASS Stage 1: causal IC and orthogonality cleared; proceed to Stage 2 portfolio construction.',
    )
    return {
        'failure_codes': ordered_codes,
        'recommended_action': action,
        'universe_warning': mix['warning'],
        'sign_flip_warning': sign_flip_warning,
        'redundant_with': redundant_with,
        'max_abs_rho': max_abs_rho,
        'best_horizon': best_h,
        'best_horizon_rank_ic': _round_opt(best_ic, 4),
        'best_horizon_ic_hac_t': _round_opt(best_t, 4),
        'turnover': _round_opt((report.get('turnover') or {}).get('mean_signal_l1_turnover'), 4),
        'breakeven_cost_bps': _round_opt(best_be, 2),
        'decay_warning': best_decay,
        'coverage': _round_opt(report.get('coverage'), 4),
    }


def diagnose_verification_verdict(
    spec: dict[str, Any],
    evidence: dict[str, Any],
    gates: dict[str, Any],
    *,
    max_abs_rho: float | None = None,
    alpha_t: float | None = None,
    min_dsr: float = 0.95,
    max_pbo: float = 0.25,
    min_cpcv_q25: float = 0.0,
    min_ew_excess_ir: float = 0.0,
    max_drawdown_cap: float | None = None,
) -> dict[str, Any]:
    """Build deterministic typed failure_codes and 1-line recommended_action for Paper verification."""
    exposure_mode = str(spec.get('exposure_mode', 'long_only'))
    dd_cap = (
        float(max_drawdown_cap)
        if max_drawdown_cap is not None
        else float((gates.get('risk') or {}).get('max_drawdown_ceiling') or (0.20 if exposure_mode == 'long_short' else 0.25))
    )
    codes: list[str] = []

    if isinstance(max_abs_rho, (int, float)) and math.isfinite(max_abs_rho) and max_abs_rho >= 0.70:
        codes.append(FAIL_REDUNDANT)

    placebo = gates.get('placebo') or {}
    placebo_matches = ' '.join(str(m) for m in (placebo.get('matches') or ())).lower()
    if (
        (isinstance(alpha_t, (int, float)) and math.isfinite(alpha_t) and alpha_t <= -2.0)
        or (placebo.get('flagged') and any(tok in placebo_matches for tok in ('sign_flip', 'signflip', 'signctl', 'sign-flip')))
    ):
        codes.append(FAIL_SIGN_FLIP)

    mix = detect_mixed_asset_classes(spec.get('symbols') or [])
    bench_ctrl = gates.get('benchmark_control') or {}
    ew_ir = evidence.get('ew_excess_ir')
    if ew_ir is None:
        ew_ir = bench_ctrl.get('ew_excess_ir')
    if mix['mixed'] or (isinstance(ew_ir, (int, float)) and math.isfinite(ew_ir) and ew_ir <= min_ew_excess_ir):
        codes.append(FAIL_BETA_CONFOUND)
    elif bench_ctrl.get('require_ew_excess') and bench_ctrl.get('passed') is False and (
        bench_ctrl.get('beats_ew_return') is False or bench_ctrl.get('beats_ew_sharpe') is False
    ):
        codes.append(FAIL_BETA_CONFOUND)

    net_ret = evidence.get('net_return')
    stress_ret = evidence.get('stress_return')
    cash_ret = evidence.get('cash_return')
    ew_ret = evidence.get('equal_weight_return')
    if isinstance(net_ret, (int, float)) and isinstance(stress_ret, (int, float)):
        cash_ref = float(cash_ret) if isinstance(cash_ret, (int, float)) else 0.0
        ew_ref = float(ew_ret) if isinstance(ew_ret, (int, float)) else 0.0
        if (
            (net_ret > cash_ref and stress_ret <= cash_ref)
            or (exposure_mode != 'long_short' and net_ret > ew_ref and stress_ret <= ew_ref)
        ):
            codes.append(FAIL_TURNOVER)

    dsr_val = evidence.get('dsr')
    if dsr_val is None:
        dsr_val = (gates.get('dsr') or {}).get('dsr')
    pbo_val = evidence.get('pbo')
    if pbo_val is None:
        pbo_val = (gates.get('cpcv') or {}).get('pbo')
    q25_val = evidence.get('cpcv_q25_oos_sharpe')
    if q25_val is None:
        q25_val = (gates.get('cpcv') or {}).get('q25_oos_sharpe')
    dd_val = evidence.get('drawdown')
    if dd_val is None:
        dd_val = (gates.get('risk') or {}).get('drawdown')

    overfit_triggered = (
        (isinstance(dsr_val, (int, float)) and math.isfinite(dsr_val) and dsr_val < min_dsr)
        or (gates.get('dsr') or {}).get('passed') is False
        or (isinstance(pbo_val, (int, float)) and math.isfinite(pbo_val) and pbo_val > max_pbo)
        or (gates.get('cpcv') or {}).get('pbo_passed') is False
        or (isinstance(q25_val, (int, float)) and math.isfinite(q25_val) and q25_val <= min_cpcv_q25)
        or (gates.get('cpcv') or {}).get('q25_passed') is False
        or (isinstance(dd_val, (int, float)) and math.isfinite(dd_val) and dd_val > dd_cap)
        or (gates.get('risk') or {}).get('passed') is False
    )
    if overfit_triggered:
        codes.append(FAIL_OVERFIT_RISK)

    turnover_val = evidence.get('turnover')
    if (
        not gates.get('passed')
        and FAIL_SIGN_FLIP not in codes
        and FAIL_TURNOVER not in codes
        and (
            (isinstance(alpha_t, (int, float)) and math.isfinite(alpha_t) and abs(alpha_t) < 1.5)
            or (isinstance(turnover_val, (int, float)) and turnover_val <= 0.0)
            or (isinstance(net_ret, (int, float)) and isinstance(cash_ret, (int, float)) and net_ret <= cash_ret)
        )
    ):
        codes.append(FAIL_NO_SIGNAL)

    ordered_codes = _ordered_failure_codes(codes)
    action = recommended_action_for(
        ordered_codes,
        pass_message='PASS: cleared paper-replay-statistical-gate-v4 for Paper forward eligibility.',
    )
    return {
        'passed': bool(gates.get('passed')) and not ordered_codes,
        'failure_codes': ordered_codes,
        'recommended_action': action,
        'universe_warning': mix['warning'],
        'ew_excess_ir': _round_opt(ew_ir, 4),
        'dsr': _round_opt(dsr_val, 4),
        'pbo': _round_opt(pbo_val, 4),
        'cpcv_q25_oos_sharpe': _round_opt(q25_val, 4),
        'drawdown': _round_opt(dd_val, 4),
    }
