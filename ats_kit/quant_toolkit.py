"""Professional quantitative factor diagnostics, ML walk-forward, and portfolio construction lab.

Uses mature scientific Python libraries (NumPy, pandas, SciPy, statsmodels, scikit-learn, arch)
under strict causal/point-in-time clock enforcement and honest multiple-testing diagnostics.

Supports multi-horizon holding/rebalance cadences, configurable annualization,
long-only and long-short/hedged research modes, custom researcher/verified-module
signals and features, execution friction modelling, and regime/sub-period robustness.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

from ._helpers import summary
from ._helpers import stationary_indices
from .core import fingerprint


VERSION = 'quant-toolkit-v4'
ESTIMATION_REVISION = 'overlap-and-liquidity-v1'
SUPERSEDED_ENGINES = {'quant-toolkit-v1', 'quant-toolkit-v2', 'quant-toolkit-v3'}
ALLOCATION_CONTRACT = 'quant-portfolio-target-v1'
LOOKBACK_FEATURES = {
    'ret_lookback': 'ret_20d', 'rel_ret_lookback': 'rel_ret_20d', 'vol_lookback': 'vol_20d',
    'drawdown_lookback': 'drawdown_20d', 'zscore_lookback': 'zscore_20d',
}
FEATURES = (
    'ret_1d', 'ret_5d', 'ret_20d', 'rel_ret_1d', 'rel_ret_20d',
    'vol_20d', 'vol_scaled_mom', 'drawdown_20d', 'zscore_20d', 'beta_residual', *LOOKBACK_FEATURES,
)
MODELS = ('ridge', 'lasso', 'elastic_net', 'gbrt', 'rank_composite')
CONSTRUCTIONS = (
    'equal_weight', 'inverse_vol', 'min_variance', 'risk_parity', 'signal_weighted',
    'hrp', 'nco', 'mean_risk',
)
SKFOLIO_CONSTRUCTIONS = ('hrp', 'nco', 'mean_risk')
FACTOR_SIGNALS = ('momentum', 'reversal', 'vol_scaled_momentum', 'realized_vol', 'beta_residual', 'drawdown', 'mean_reversion_zscore')
EXPOSURE_MODES = ('long_only', 'long_short')


def _default_periods_per_year(panel: dict) -> float:
    if 'interval_minutes' in panel and isinstance(panel.get('interval_minutes'), (int, float)) and panel['interval_minutes'] > 0:
        return 252.0 * math.ceil(390.0 / panel['interval_minutes'])
    return 252.0


def _entry_lag(panel):
    # The next intraday bar starts when the decision bar ends. Its opening
    # print is already in progress by the time that completed bar is available.
    return 2 if 'interval_minutes' in panel else 1


def _extract_arrays(panel: dict, benchmark: str):
    import numpy as np

    if benchmark not in panel['series']:
        raise ValueError(f'Benchmark {benchmark} is not in the panel')
    names = sorted(set(panel['series']) - {benchmark})
    if len(names) < 2:
        raise ValueError('Panel requires at least 2 candidate assets plus benchmark')

    # Support both daily panels ({dates, series: {sym: [[o, c, adj, div, split], ...]}})
    # and intraday panels ({interval_minutes, series: {sym: {ts: [o, h, l, c, v]}}}).
    if 'dates' in panel and isinstance(panel['series'][benchmark], list):
        dates = panel['dates']
        if dates != sorted(set(dates)):
            raise ValueError('Daily panel dates must be unique and chronological')
        values = np.asarray([panel['series'][name] for name in [*names, benchmark]], dtype=float).transpose(1, 0, 2)
        if values.ndim != 3 or values.shape[2] not in (5, 8):
            raise ValueError('Daily panel rows must contain 5 (legacy) or 8 (OHLCV+actions) columns')
        opens, closes, adj_closes, distributions, splits = values[:, :, :5].transpose(2, 0, 1)
        for t, i in zip(*np.nonzero(splits), strict=True):
            split = splits[t, i]
            if t == 0 or split <= 0 or split == 1:
                raise ValueError('Split basis is unverified')
            gap = math.log(closes[t, i] / closes[t - 1, i]) - math.log(adj_closes[t, i] / adj_closes[t - 1, i])
            if abs(gap) > 0.10 or min(abs(math.log(split) + x) for x in (0, gap, -gap)) < 0.14:
                raise ValueError('Split-normalized execution prices are unverified')
    elif isinstance(panel['series'][benchmark], dict):
        all_syms = [*names, benchmark]
        stamps = set(panel['series'][benchmark])
        if len(stamps) < 10 or any(panel['series'][sym].keys() != stamps for sym in names):
            raise ValueError('Intraday panel needs at least 10 bars on the same clock for every symbol')
        dates = sorted(stamps, key=datetime.fromisoformat)
        _validate_intraday_clock(panel, dates)
        t_len, n_all = len(dates), len(all_syms)
        opens = np.empty((t_len, n_all), dtype=float)
        closes = np.empty((t_len, n_all), dtype=float)
        for j, sym in enumerate(all_syms):
            smap = panel['series'][sym]
            for i, ts in enumerate(dates):
                bar = smap[ts]  # [open, high, low, close, volume]
                opens[i, j] = float(bar[0])
                closes[i, j] = float(bar[3])
        adj_closes = closes.copy()
        distributions = np.zeros_like(closes)
        splits = np.zeros_like(closes)
    else:
        raise ValueError('Unsupported panel format for quantitative analysis')

    if (not all(np.isfinite(x).all() and (x > 0).all() for x in (opens, closes, adj_closes))
            or not np.isfinite(distributions).all() or (distributions < 0).any()):
        raise ValueError('Panel needs finite positive prices and finite nonnegative distributions')
    # Period total return from t-1 close to t close, length T-1 (index t-1 corresponds to date t)
    daily_close_ret = (closes[1:] + distributions[1:]) / closes[:-1] - 1.0
    # 1-period open-to-open return from open[t+1] to open[t+2], length T-2
    daily_open_ret = (opens[2:] + distributions[2:]) / opens[1:-1] - 1.0
    return dates, names, opens, closes, adj_closes, distributions, splits, daily_close_ret, daily_open_ret


def _validate_intraday_clock(panel, dates):
    import exchange_calendars as xcals

    minutes = panel['interval_minutes']
    if type(minutes) is not int or not 1 <= minutes <= 390:
        raise ValueError('Invalid intraday interval')
    stamps = [datetime.fromisoformat(value) for value in dates]
    if any(t.utcoffset() is None for t in stamps) or len(set(stamps)) != len(stamps):
        raise ValueError('Intraday bar starts must be unique timezone-aware instants')
    calendar = xcals.get_calendar('XNYS')
    first, last = (t.astimezone(calendar.tz).date() for t in (stamps[0], stamps[-1]))
    expected = []
    for day in calendar.sessions_in_range(first.isoformat(), last.isoformat()):
        opened, closed = calendar.session_open(day), calendar.session_close(day)
        expected.extend(opened + timedelta(minutes=i)
                        for i in range(0, int((closed - opened).total_seconds() // 60), minutes))
    expected = [t for t in expected if stamps[0] <= t <= stamps[-1]]
    if stamps != expected:
        raise ValueError('Intraday bars must follow the complete regular-session grid between the first and last bar')


def _forward_open_returns(opens, distributions, holding_sessions: int, *, entry_lag: int = 1):
    """Compute forward open-to-open total return using the actual replay clock.

    Index d corresponds to decision close[d]. The label becomes available at
    open[d + entry_lag + holding_sessions]. Distributions are accrued without reinvestment.
    """
    import numpy as np

    t_len = opens.shape[0]
    n_all = opens.shape[1]
    out_len = t_len - holding_sessions - entry_lag
    if out_len <= 0:
        raise ValueError('Panel is too short for the requested holding_sessions')
    out = np.empty((out_len, n_all), dtype=float)
    cum_dist = np.cumsum(distributions, axis=0)
    entry = slice(entry_lag, entry_lag + out_len)
    exit_ = slice(entry_lag + holding_sessions, None)
    out[:] = (opens[exit_] + cum_dist[exit_] - cum_dist[entry]) / opens[entry] - 1.0
    return out


def _compute_feature_cube(daily_close_ret, lookback: int, selected: tuple[str, ...],
                          *, names: list[str] | None = None,
                          custom_features: dict[str, dict[str, list[float | None]]] | None = None,
                          feature_formulas: dict | None = None,
                          factor_expressions: dict[str, str] | None = None,
                          factor_preprocessing: dict[str, dict[str, Any]] | None = None,
                          panel: dict | None = None,
                          benchmark: str | None = None):
    """Compute strictly lagged features at decision close t (using returns <= t only).

    Returns array of shape (T, N, F) indexed by decision day t (valid for t >= lookback).
    """
    import numpy as np

    t_len = daily_close_ret.shape[0] + 1
    n_assets = daily_close_ret.shape[1] - 1
    builtin_names = [f for f in selected if f in FEATURES]
    formulas = feature_formulas or {}
    expressions = factor_expressions or {}
    custom_names = [f for f in selected if f not in FEATURES and f not in formulas and f not in expressions]
    if custom_names and (not custom_features or not names):
        raise ValueError(f'Unknown features {custom_names} without custom_features mapping')

    cube = np.full((t_len, n_assets, len(selected)), np.nan, dtype=float)
    asset_ret = daily_close_ret[:, :-1]
    mkt_ret = daily_close_ret[:, -1:]
    rel_ret = asset_ret - mkt_ret
    cum_idx = np.vstack([np.ones((1, n_assets)), np.cumprod(1.0 + asset_ret, axis=0)])

    if builtin_names:
        for t in range(lookback, t_len):
            # daily_close_ret[:t] are returns up to and including close[t] (strictly <= decision t!)
            win_a = asset_ret[t - lookback:t]
            win_m = mkt_ret[t - lookback:t, 0]
            win_r = rel_ret[t - lookback:t]
            vol = np.std(win_a, axis=0, ddof=1)
            vol_safe = np.where(vol > 1e-12, vol, np.nan)
            for fi, fname in enumerate(selected):
                fname = LOOKBACK_FEATURES.get(fname, fname)
                if fname == 'ret_1d':
                    cube[t, :, fi] = asset_ret[t - 1]
                elif fname == 'ret_5d':
                    k = min(5, lookback)
                    cube[t, :, fi] = np.prod(1.0 + asset_ret[t - k:t], axis=0) - 1.0
                elif fname == 'ret_20d':
                    cube[t, :, fi] = np.prod(1.0 + win_a, axis=0) - 1.0
                elif fname == 'rel_ret_1d':
                    cube[t, :, fi] = rel_ret[t - 1]
                elif fname == 'rel_ret_20d':
                    cube[t, :, fi] = np.prod(1.0 + win_a, axis=0) - float(np.prod(1.0 + win_m))
                elif fname == 'vol_20d':
                    cube[t, :, fi] = vol
                elif fname == 'vol_scaled_mom':
                    mom = np.prod(1.0 + win_a, axis=0) - 1.0
                    cube[t, :, fi] = mom / (vol_safe * math.sqrt(lookback))
                elif fname == 'drawdown_20d':
                    peak = np.max(cum_idx[t - lookback:t + 1], axis=0)
                    cube[t, :, fi] = cum_idx[t] / np.maximum(peak, 1e-12) - 1.0
                elif fname == 'zscore_20d':
                    prior = win_r[:-1]
                    sd = np.std(prior, axis=0, ddof=1)
                    cube[t, :, fi] = np.where(sd > 1e-12, (win_r[-1] - np.mean(prior, axis=0)) / sd, 0.0)
                elif fname == 'beta_residual':
                    xm = win_m[:-1] - np.mean(win_m[:-1])
                    var_m = float(xm @ xm)
                    if var_m > 1e-20:
                        ya = win_a[:-1] - np.mean(win_a[:-1], axis=0)
                        betas = (xm @ ya) / var_m
                        cube[t, :, fi] = asset_ret[t - 1] - betas * mkt_ret[t - 1, 0]
                    else:
                        cube[t, :, fi] = rel_ret[t - 1]

    evaluated_exprs: dict[str, Any] = {}
    if expressions:
        from . import factor_factory

        _validate_referenced_factor_expressions(expressions, selected)
        if panel is None or benchmark is None:
            raise ValueError('Panel and benchmark required to evaluate factor_expressions')
        preproc_map = factor_preprocessing or {}
        visiting: set[str] = set()

        def _eval_expr_name(ename: str):
            if ename in evaluated_exprs:
                return evaluated_exprs[ename]
            if ename in visiting:
                raise ValueError(f'Cyclic factor_expressions reference involving {ename!r}')
            visiting.add(ename)
            deps = factor_factory.expression_dependencies(expressions[ename]).get('factors') or []
            for dep in deps:
                if dep not in expressions:
                    raise ValueError(f'factor_expressions {ename!r} references missing dependency {dep!r}')
                _eval_expr_name(dep)
            mat, extracted = factor_factory.evaluate_expression(
                expressions[ename], panel, benchmark=benchmark, factor_inputs=evaluated_exprs,
            )
            pp = preproc_map.get(ename) or {}
            if pp.get('neutralize'):
                mat = factor_factory.neutralize_scores(mat, extracted=extracted, exposures=tuple(pp['neutralize']))
            if pp.get('normalize'):
                mat = factor_factory.normalize_scores(mat, method=str(pp['normalize']))
            visiting.remove(ename)
            evaluated_exprs[ename] = mat
            return mat

        for ename in expressions:
            _eval_expr_name(ename)

    for fi, fname in enumerate(selected):
        if fname in FEATURES:
            continue
        if fname in expressions:
            cube[:, :, fi] = evaluated_exprs[fname]
            continue
        if fname in formulas:
            from . import research_paired

            for t in range(lookback, t_len):
                market = mkt_ret[t - lookback:t, 0]
                for ai in range(n_assets):
                    asset = asset_ret[t - lookback:t, ai]
                    score = research_paired._formula(formulas[fname], asset, market, asset - market)
                    cube[t, ai, fi] = np.nan if score is None else score
            continue
        series_map = custom_features.get(fname)
        if not isinstance(series_map, dict):
            raise ValueError(f'Custom feature {fname!r} must map symbols to length-{t_len} sequences')
        for ai, sym in enumerate(names):
            vals = series_map.get(sym)
            if not isinstance(vals, list) or len(vals) != t_len:
                raise ValueError(f'Custom feature {fname!r} for {sym} must have length {t_len}')
            arr = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=float)
            cube[:, ai, fi] = arr
    return cube


def validate_referenced_factor_expressions(factor_exprs: dict[str, str], selected_features) -> set[str]:
    """Raise ValueError if any declared factor_expressions key is unused by features or transitive factor() deps."""
    if not factor_exprs:
        return set()
    from . import factor_factory

    referenced: set[str] = set()
    stack = [f for f in selected_features if f in factor_exprs]
    while stack:
        name = stack.pop()
        if name in referenced:
            continue
        referenced.add(name)
        for dep in factor_factory.expression_dependencies(factor_exprs[name]).get('factors') or []:
            if dep in factor_exprs and dep not in referenced:
                stack.append(dep)
    unused = sorted(set(factor_exprs) - referenced)
    if unused:
        raise ValueError(
            f'Declared factor_expressions not referenced in features (or transitive factor() dependencies): {unused}. '
            'Include every declared factor_expressions key in features (or reference it via factor("name")) '
            'so the tested specification matches execution.'
        )
    return referenced


_validate_referenced_factor_expressions = validate_referenced_factor_expressions


def compile_factor_expressions(expressions):
    """Validate Factor Factory DSL expressions as strictly causal reproducible features."""
    from . import factor_factory

    if not expressions:
        return {}
    if (not isinstance(expressions, dict) or len(expressions) > 16
            or any(not isinstance(name, str) or not name.isidentifier() or len(name) > 48 or name in FEATURES
                   for name in expressions)):
        raise ValueError('Invalid factor_expressions names or mapping')
    cleaned = {}
    for key, expr in expressions.items():
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError(f'Factor expression for {key!r} must be a nonempty string')
        factor_factory.validate_expression(expr)
        cleaned[key] = expr.strip()
    return cleaned


def compile_factor_preprocessing(preprocessing, factor_exprs):
    """Validate optional per-factor preprocessing directives bound to factor_expressions."""
    if not preprocessing:
        return {}
    if not isinstance(preprocessing, dict) or not set(preprocessing) <= set(factor_exprs):
        raise ValueError('factor_preprocessing keys must match declared factor_expressions')
    valid_norm = {'none', 'rank', 'zscore', 'winsorized_zscore', 'mad_zscore'}
    valid_neut = {'beta', 'vol', 'log_price', 'momentum'}
    cleaned = {}
    for name, cfg in preprocessing.items():
        if not isinstance(cfg, dict) or set(cfg) - {'normalize', 'neutralize'}:
            raise ValueError(f'Invalid factor_preprocessing config for {name!r}')
        item = {}
        if 'normalize' in cfg and cfg['normalize'] is not None:
            norm = str(cfg['normalize'])
            if norm not in valid_norm:
                raise ValueError(f'Unsupported factor normalization {norm!r}')
            item['normalize'] = norm
        if 'neutralize' in cfg and cfg['neutralize']:
            if not isinstance(cfg['neutralize'], list) or any(str(x) not in valid_neut for x in cfg['neutralize']):
                raise ValueError(f'Unsupported factor neutralization exposures for {name!r}')
            item['neutralize'] = [str(x) for x in cfg['neutralize']]
        if item:
            cleaned[name] = item
    return cleaned


def compile_feature_formulas(formulas):
    """Compile operators over the same completed total returns used by built-ins."""
    if isinstance(formulas, dict) and not formulas:
        return {}
    from . import research_paired

    if (not isinstance(formulas, dict) or len(formulas) > len(FEATURES)
            or any(not isinstance(name, str) or not name.isidentifier() or len(name) > 40 or name in FEATURES
                   for name in formulas)):
        raise ValueError('Invalid custom feature names or formula mapping')
    compiled = {key: research_paired.compile_score(value) for key, value in formulas.items()}
    if any(method in research_paired.SCORES for method in compiled.values()):
        raise ValueError('Use an arithmetic expression over trailing asset, market or relative returns')
    return compiled


def _hac_mean_test(series, maxlags: int) -> dict[str, Any]:
    """Newey-West HAC t-statistic and two-sided p-value for mean != 0."""
    import numpy as np

    raw = np.asarray(series, dtype=float)
    arr = raw[np.isfinite(raw)]
    n = len(arr)
    descriptive = {'n': n, 'mean': float(np.mean(arr)) if n else None,
                   'std': float(np.std(arr, ddof=1)) if n > 1 else None,
                   'hac_t': None, 'hac_p': None}
    if n < max(8, 4 * maxlags) or descriptive['std'] <= 1e-12 or n != len(raw):
        return descriptive
    try:
        import statsmodels.api as sm

        lags = int(maxlags)
        fit = sm.OLS(arr, np.ones((n, 1))).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
        return {
            'n': int(n),
            'mean': float(fit.params[0]),
            'std': float(np.std(arr, ddof=1)),
            'hac_se': float(fit.bse[0]),
            'hac_t': float(fit.tvalues[0]),
            'hac_p': float(fit.pvalues[0]),
            'maxlags': int(lags),
        }
    except ImportError:
        return descriptive


def factor_diagnostics(panel: dict, *, benchmark: str, signal: str = 'momentum',
                       lookback: int = 20, horizons: tuple[int, ...] = (1, 5, 10, 20),
                       quantiles: int = 3,
                       custom_scores: dict[str, list[float | None]] | None = None,
                       periods_per_year: float | None = None) -> dict[str, Any]:
    """Cross-sectional factor IC, HAC significance, horizon decay, quantile spread, and signal persistence.

    Accepts either a built-in signal name from FACTOR_SIGNALS or researcher-supplied
    `custom_scores` ({symbol: [score_t for t in dates]}) for arbitrary/verified-module signals.
    Works on both daily and multi-frequency intraday panels.
    """
    import numpy as np
    from scipy import stats

    if periods_per_year is None:
        periods_per_year = _default_periods_per_year(panel)
    if custom_scores is None and signal not in FACTOR_SIGNALS:
        raise ValueError(f'Unsupported signal {signal!r}; choose from {FACTOR_SIGNALS} or supply custom_scores')
    if not isinstance(lookback, int) or not 3 <= lookback <= 756:
        raise ValueError('lookback must be an integer between 3 and 756')
    if not isinstance(quantiles, int) or not 2 <= quantiles <= 5:
        raise ValueError('quantiles must be between 2 and 5')
    if not isinstance(periods_per_year, (int, float)) or not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError('periods_per_year must be positive and finite')
    horizons = tuple(sorted({int(h) for h in horizons if isinstance(h, int) and 1 <= h <= 504}))
    if not horizons:
        raise ValueError('Supply at least one horizon between 1 and 504 periods')

    dates, names, opens, closes, _, distributions, _, daily_close_ret, _ = _extract_arrays(panel, benchmark)
    entry_lag = _entry_lag(panel)
    if len(dates) < lookback + max(horizons) + entry_lag + 11:
        raise ValueError('Panel has too few dates for requested lookback and horizons')

    if custom_scores is not None:
        scores = np.full((len(dates), len(names)), np.nan, dtype=float)
        for ai, sym in enumerate(names):
            vals = custom_scores.get(sym)
            if not isinstance(vals, list) or len(vals) != len(dates):
                raise ValueError(f'custom_scores for {sym} must be a list of length {len(dates)}')
            scores[:, ai] = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=float)
        signal_label = signal or 'custom'
    else:
        feature_map = {
            'momentum': ('ret_20d', 1.0),
            'reversal': ('ret_20d', -1.0),
            'vol_scaled_momentum': ('vol_scaled_mom', 1.0),
            'realized_vol': ('vol_20d', -1.0),
            'beta_residual': ('beta_residual', 1.0),
            'drawdown': ('drawdown_20d', 1.0),
            'mean_reversion_zscore': ('zscore_20d', -1.0),
        }
        fname, sign = feature_map[signal]
        scores = sign * _compute_feature_cube(daily_close_ret, lookback, (fname,))[:, :, 0]
        signal_label = signal

    # Signal persistence (1-period cross-sectional rank autocorrelation)
    autocorrs = []
    for t in range(lookback + 1, len(dates) - 1):
        s0, s1 = scores[t - 1], scores[t]
        valid = np.isfinite(s0) & np.isfinite(s1)
        if valid.sum() >= 3 and np.std(s0[valid]) > 1e-12 and np.std(s1[valid]) > 1e-12:
            rho = stats.spearmanr(s0[valid], s1[valid]).statistic
            if math.isfinite(rho):
                autocorrs.append(float(rho))

    by_horizon = {}
    for h in horizons:
        labels = _forward_open_returns(opens, distributions, h, entry_lag=entry_lag)
        count = len(labels) - lookback
        rank_ics, pearson_ics, spreads = (np.full(count, np.nan) for _ in range(3))
        for t in range(lookback, len(labels)):
            sig = scores[t]
            fwd_ret = labels[t, :-1]
            valid = np.isfinite(sig) & np.isfinite(fwd_ret)
            if valid.sum() < max(3, quantiles):
                continue
            sv, rv = sig[valid], fwd_ret[valid]
            if np.std(sv) <= 1e-12 or np.std(rv) <= 1e-12:
                continue
            ric = float(stats.spearmanr(sv, rv).statistic)
            pic = float(stats.pearsonr(sv, rv).statistic)
            rank_ics[t - lookback] = ric
            pearson_ics[t - lookback] = pic
            order = np.argsort(sv, kind='stable')
            bucket = max(1, len(order) // quantiles)
            ranked = sv[order]
            if ranked[bucket - 1] < ranked[bucket] and ranked[-bucket - 1] < ranked[-bucket]:
                spreads[t - lookback] = np.mean(rv[order[-bucket:]]) - np.mean(rv[order[:bucket]])

        ric_stats = _hac_mean_test(rank_ics, maxlags=max(1, h - 1))
        pic_stats = _hac_mean_test(pearson_ics, maxlags=max(1, h - 1))
        spread_stats = _hac_mean_test(spreads, maxlags=max(1, h - 1))
        ir = (ric_stats['mean'] / ric_stats['std']) if ric_stats.get('std') and ric_stats['std'] > 1e-12 else None
        by_horizon[str(h)] = {
            'sessions': ric_stats['n'],
            'rank_ic': ric_stats,
            'pearson_ic': {'mean': pic_stats.get('mean'), 'hac_t': pic_stats.get('hac_t'), 'hac_p': pic_stats.get('hac_p')},
            'ic_ir': float(ir) if ir is not None else None,
            'top_minus_bottom_spread': spread_stats,
        }

    return {
        'engine': VERSION,
        'grade': 'retrospective exploratory factor diagnostic',
        'signal': signal_label,
        'custom_signal': custom_scores is not None,
        'lookback': lookback,
        'periods_per_year': float(periods_per_year),
        'assets': names,
        'benchmark': benchmark,
        'date_range': [dates[lookback], dates[-1]],
        'signal_rank_autocorr_1d': float(np.mean(autocorrs)) if autocorrs else None,
        'by_horizon': by_horizon,
        'limitations': [
            'Retrospective panel with fixed membership; does not verify historical universe or delistings.',
            f'Forward returns enter {entry_lag} bars after decision and hold h bars. HAC is exploratory with overlapping labels.',
            *(['Custom scores were supplied as arrays; point-in-time availability is unverified.'] if custom_scores is not None else []),
        ],
    }


def _project_caps(w, target_sum: float, max_weight: float):
    import numpy as np

    result = np.zeros_like(w, dtype=float)
    active = w > 0
    remaining = min(target_sum, max_weight * int(active.sum()))
    while remaining > 1e-12 and active.any():
        scaled = w[active] / w[active].sum() * remaining
        capped = scaled >= max_weight
        if not capped.any():
            result[active] = scaled
            break
        indices = np.flatnonzero(active)[capped]
        result[indices] = max_weight
        active[indices] = False
        remaining -= len(indices) * max_weight
    return result


def _synthetic_returns_from_cov(sub_cov):
    """Build deterministic covariance-matched pseudo-returns when only a covariance matrix is supplied."""
    import numpy as np

    k = sub_cov.shape[0]
    sym = 0.5 * (sub_cov + sub_cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-12)
    root = eigvecs @ np.diag(np.sqrt(eigvals))
    # Construct a deterministic orthogonal matrix Z of shape (2*k, k) with Z.T @ Z / (2*k) = I.
    eye = np.eye(k, dtype=float)
    z = np.vstack([eye, -eye]) * math.sqrt(float(k))
    return z @ root.T


def _skfolio_leg_weights(sub_returns, sub_cov, method: str, leg_gross: float, max_weight: float):
    """Optimize positive leg weights with skfolio (HRP, NCO, MeanRisk + ShrunkCovariance)."""
    import numpy as np
    from skfolio import RiskMeasure
    from skfolio.moments import ShrunkCovariance
    from skfolio.optimization import (
        HierarchicalRiskParity,
        MeanRisk,
        NestedClustersOptimization,
        ObjectiveFunction,
    )
    from skfolio.prior import EmpiricalPrior

    k = sub_cov.shape[0]
    if k == 1:
        return np.array([min(leg_gross, max_weight)], dtype=float)

    if sub_returns is not None and sub_returns.ndim == 2 and sub_returns.shape[0] >= 4 and sub_returns.shape[1] == k:
        x_mat = np.asarray(sub_returns, dtype=float)
        if not np.isfinite(x_mat).all():
            col_means = np.nanmean(np.where(np.isfinite(x_mat), x_mat, np.nan), axis=0)
            col_means = np.where(np.isfinite(col_means), col_means, 0.0)
            x_mat = np.where(np.isfinite(x_mat), x_mat, col_means[None, :])
        # Guard constant columns that can make correlation distance singular.
        col_stds = np.std(x_mat, axis=0, ddof=1)
        if (col_stds <= 1e-12).any():
            x_mat = _synthetic_returns_from_cov(sub_cov)
    else:
        x_mat = _synthetic_returns_from_cov(sub_cov)

    unit_max = min(1.0, max(1.0 / k + 1e-6, max_weight / max(leg_gross, 1e-12)))

    try:
        if method == 'hrp':
            est = HierarchicalRiskParity(
                risk_measure=RiskMeasure.VARIANCE,
                prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
                min_weights=0.0,
                max_weights=unit_max,
            )
        elif method == 'nco':
            inner = MeanRisk(
                objective_function=ObjectiveFunction.MINIMIZE_RISK,
                risk_measure=RiskMeasure.VARIANCE,
                prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
                min_weights=0.0,
                max_weights=1.0,
            )
            outer = MeanRisk(
                objective_function=ObjectiveFunction.MINIMIZE_RISK,
                risk_measure=RiskMeasure.VARIANCE,
                prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
                min_weights=0.0,
                max_weights=1.0,
            )
            est = NestedClustersOptimization(
                inner_estimator=inner,
                outer_estimator=outer,
            )
        elif method == 'mean_risk':
            est = MeanRisk(
                objective_function=ObjectiveFunction.MINIMIZE_RISK,
                risk_measure=RiskMeasure.VARIANCE,
                prior_estimator=EmpiricalPrior(covariance_estimator=ShrunkCovariance()),
                min_weights=0.0,
                max_weights=unit_max,
            )
        else:
            raise ValueError(f'Unsupported skfolio construction method {method!r}')

        est.fit(x_mat)
        raw = np.asarray(est.weights_, dtype=float)
        if raw.shape != (k,) or not np.isfinite(raw).all() or float(np.maximum(raw, 0.0).sum()) <= 1e-12:
            raise ValueError('Non-finite or degenerate skfolio weights')
        return _project_caps(np.maximum(raw, 0.0), leg_gross, max_weight)
    except Exception:
        iv = 1.0 / np.sqrt(np.maximum(np.diag(sub_cov), 1e-12))
        return _project_caps(iv, leg_gross, max_weight)


def _optimize_leg(scores_leg, sub_cov, method: str, leg_gross: float, max_weight: float,
                  *, sub_returns=None):
    import numpy as np
    from scipy.optimize import minimize

    k = len(scores_leg)
    leg_gross = min(leg_gross, k * max_weight)
    if k == 0 or leg_gross <= 1e-12:
        return np.zeros(k, dtype=float)
    if method == 'equal_weight':
        return _project_caps(np.ones(k, dtype=float), leg_gross, max_weight)
    if method == 'inverse_vol':
        iv = 1.0 / np.sqrt(np.maximum(np.diag(sub_cov), 1e-12))
        return _project_caps(iv, leg_gross, max_weight)
    if method == 'signal_weighted':
        pos = np.maximum(scores_leg, 0.0)
        if float(pos.sum()) <= 1e-12:
            return np.zeros(k, dtype=float)
        return _project_caps(pos, leg_gross, max_weight)
    if method in SKFOLIO_CONSTRUCTIONS:
        return _skfolio_leg_weights(sub_returns, sub_cov, method, leg_gross, max_weight)
    if method == 'min_variance':
        w0 = np.full(k, leg_gross / k)
        bounds = [(0.0, max_weight)] * k
        cons = ({'type': 'eq', 'fun': lambda x: float(np.sum(x) - leg_gross)},)
        scaled_cov = sub_cov / max(float(np.abs(sub_cov).max()), 1e-30)
        res = minimize(lambda x: float(x @ scaled_cov @ x), w0, method='SLSQP',
                       jac=lambda x: 2 * scaled_cov @ x, bounds=bounds, constraints=cons,
                       options={'ftol': 1e-12})
        w = np.clip(res.x, 0.0, max_weight) if res.success else w0
        return _project_caps(w, leg_gross, max_weight)
    if method == 'risk_parity':
        # Exact strictly-convex Spinu (2013) ERC formulation:
        #   min_{y > 0} 0.5 * y^T Sigma y - (1/k) * sum(log y_i)
        # Global optimum satisfies y_i (Sigma y)_i = 1/k identically for all assets.
        scale = max(float(np.abs(sub_cov).max()), 1e-30)
        scaled_cov = sub_cov / scale + np.eye(k) * 1e-10
        iv = 1.0 / np.sqrt(np.maximum(np.diag(scaled_cov), 1e-12))
        y0 = iv / max(float(iv.sum()), 1e-12)
        inv_k = 1.0 / k

        def erc_obj(y):
            sy = scaled_cov @ y
            return float(0.5 * (y @ sy) - inv_k * np.sum(np.log(y)))

        def erc_jac(y):
            return scaled_cov @ y - inv_k / y

        res = minimize(erc_obj, y0, method='L-BFGS-B', jac=erc_jac,
                       bounds=[(1e-8, None)] * k, options={'ftol': 1e-13, 'gtol': 1e-10})
        y = np.maximum(res.x, 1e-12) if res.success and np.all(np.isfinite(res.x)) else y0
        return _project_caps(y, leg_gross, max_weight)
    raise ValueError(f'Unsupported construction method {method!r}')


def _optimize_weights(scores, cov_matrix, method: str, positions: int, gross: float, max_weight: float,
                      *, exposure_mode: str = 'long_only', net_exposure_target: float = 0.0,
                      risk_returns=None):
    """Construct long-only or long-short/hedged portfolio weights using shrinkage covariance & optimization."""
    import numpy as np

    n_total = len(scores)
    weights = np.zeros(n_total, dtype=float)
    eligible = np.flatnonzero(np.isfinite(scores))
    ranked = eligible[np.argsort(-scores[eligible], kind='stable')]

    if exposure_mode == 'long_only':
        order = ranked[:positions]
        sub_cov = cov_matrix[np.ix_(order, order)]
        sub_ret = risk_returns[:, order] if risk_returns is not None else None
        weights[order] = _optimize_leg(scores[order], sub_cov, method, gross, max_weight, sub_returns=sub_ret)
        return weights

    if exposure_mode == 'long_short':
        # Split gross = long_gross + short_gross, net = long_gross - short_gross
        net = max(-gross, min(gross, float(net_exposure_target)))
        long_gross = 0.5 * (gross + net)
        short_gross = 0.5 * (gross - net)
        k_each = min(positions, len(ranked) // 2)
        if k_each < 1:
            return weights
        long_idx = ranked[:k_each]
        short_idx = ranked[-k_each:]
        if method == 'min_variance' and long_gross > 1e-12 and short_gross > 1e-12:
            # Joint long-short variance minimization exploiting cross-leg covariance Sigma_LS.
            from scipy.optimize import minimize

            eff_l = min(long_gross, k_each * max_weight)
            eff_s = min(short_gross, k_each * max_weight)
            joint_idx = np.concatenate([long_idx, short_idx])
            signs = np.concatenate([np.ones(k_each), -np.ones(k_each)])
            q_mat = (signs[:, None] * signs[None, :]) * cov_matrix[np.ix_(joint_idx, joint_idx)]
            q_scale = max(float(np.abs(q_mat).max()), 1e-30)
            q_scaled = q_mat / q_scale
            x0 = np.concatenate([np.full(k_each, eff_l / k_each), np.full(k_each, eff_s / k_each)])
            cons = (
                {'type': 'eq', 'fun': lambda x: float(np.sum(x[:k_each]) - eff_l)},
                {'type': 'eq', 'fun': lambda x: float(np.sum(x[k_each:]) - eff_s)},
            )
            res = minimize(
                lambda x: float(x @ q_scaled @ x), x0, method='SLSQP',
                jac=lambda x: 2.0 * (q_scaled @ x), bounds=[(0.0, max_weight)] * (2 * k_each),
                constraints=cons, options={'ftol': 1e-12},
            )
            x_opt = np.clip(res.x, 0.0, max_weight) if res.success and np.all(np.isfinite(res.x)) else x0
            weights[long_idx] = _project_caps(x_opt[:k_each], eff_l, max_weight)
            weights[short_idx] = -_project_caps(x_opt[k_each:], eff_s, max_weight)
        else:
            if long_gross > 1e-12:
                sub_cov_l = cov_matrix[np.ix_(long_idx, long_idx)]
                sub_ret_l = risk_returns[:, long_idx] if risk_returns is not None else None
                weights[long_idx] = _optimize_leg(
                    scores[long_idx], sub_cov_l, method, long_gross, max_weight, sub_returns=sub_ret_l,
                )
            if short_gross > 1e-12:
                sub_cov_s = cov_matrix[np.ix_(short_idx, short_idx)]
                sub_ret_s = risk_returns[:, short_idx] if risk_returns is not None else None
                weights[short_idx] = -_optimize_leg(
                    -scores[short_idx], sub_cov_s, method, short_gross, max_weight, sub_returns=sub_ret_s,
                )
        if long_gross > 1e-12 and short_gross > 1e-12:
            # Reduce both legs together if either side cannot attain its target.
            got_long, got_short = weights[long_idx].sum(), -weights[short_idx].sum()
            scale_long, scale_short = got_long / long_gross, got_short / short_gross
            if scale_long > scale_short:
                weights[long_idx] *= scale_short / scale_long
            elif scale_short > scale_long:
                weights[short_idx] *= scale_long / scale_short
        return weights

    raise ValueError(f'Unsupported exposure_mode {exposure_mode!r}')


def _standardize_features(cube, mode):
    import numpy as np

    if mode == 'pooled':
        return cube
    if mode != 'cross_sectional':
        raise ValueError('feature_scaling must be pooled or cross_sectional')
    # Each date is transformed independently. Preserve missing inputs and map
    # cross-sectionally constant features to zero.
    valid = np.isfinite(cube)
    clean = np.where(valid, cube, 0.)
    count = valid.sum(axis=1, keepdims=True)
    center = clean.sum(axis=1, keepdims=True) / count.clip(min=1)
    centered = np.where(valid, clean - center, 0.)
    scale = np.sqrt((centered ** 2).sum(axis=1, keepdims=True) / count.clip(min=1))
    return np.where(valid, centered / np.where(scale > 1e-12, scale, 1.), np.nan)


def _fit_model(model_kind: str, x_train, y_train, alpha: float, *, holding: int = 1, overlap_adjusted=True):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import ElasticNet, Lasso, Ridge
    from sklearn.preprocessing import RobustScaler

    valid = np.all(np.isfinite(x_train), axis=1) & np.isfinite(y_train)
    if valid.sum() < 10:
        return None
    scaler = RobustScaler()
    xt = scaler.fit_transform(x_train[valid])
    yt = y_train[valid]
    # The effective count falls by up to the holding length for overlapping decisions.
    # Average-loss models need an explicit penalty change because they normalize weights.
    overlap = max(1, int(holding))

    if model_kind == 'ridge':
        est = Ridge(alpha=alpha * overlap)
    elif model_kind == 'lasso':
        est = Lasso(alpha=alpha * (math.sqrt(overlap) if overlap_adjusted else 1.), max_iter=2000)
    elif model_kind == 'elastic_net':
        est = ElasticNet(alpha=alpha * (math.sqrt(overlap) if overlap_adjusted else 1.), l1_ratio=0.5, max_iter=2000)
    elif model_kind == 'gbrt':
        est = HistGradientBoostingRegressor(max_depth=3, max_iter=40, learning_rate=0.05,
                                            min_samples_leaf=max(5, int(alpha)) * (overlap if overlap_adjusted else 1), random_state=20261127)
    else:
        raise ValueError(f'Unsupported model {model_kind!r}')
    est.fit(xt, yt)
    return scaler, est


def _score_model(model_kind, fitted, features):
    import numpy as np
    from scipy.stats import rankdata

    valid = np.all(np.isfinite(features), axis=1)
    scores = np.full(len(features), np.nan)
    current = features[valid]
    if len(current) < 2:
        return scores
    if model_kind == 'rank_composite':
        # True outlier-resistant cross-sectional percentile ranks mapped to [-1, +1], averaged across features.
        n_cur = current.shape[0]
        ranked = np.empty_like(current, dtype=float)
        for j in range(current.shape[1]):
            col = current[:, j]
            if np.std(col) <= 1e-12:
                ranked[:, j] = 0.0
            else:
                ranked[:, j] = 2.0 * (rankdata(col, method='average') - 1.0) / max(1, n_cur - 1) - 1.0
        scores[valid] = np.mean(ranked, axis=1)
    elif fitted is not None:
        scaler, estimator = fitted
        scores[valid] = estimator.predict(scaler.transform(current))
    return scores


def _target_weights(model_kind, model, features, cov, construction, positions, gross, max_weight,
                    exposure_mode, net_exposure_target, *, risk_returns=None):
    import numpy as np

    prediction = _score_model(model_kind, model, features)
    weights = _optimize_weights(prediction, cov, construction, positions, gross, max_weight,
                                exposure_mode=exposure_mode, net_exposure_target=net_exposure_target,
                                risk_returns=risk_returns)
    return np.append(weights, 0.0)


def _fit_at(start, feature_cube, labels, model, alpha, training, purge_gap, *, holding: int = 1, overlap_adjusted=True):
    if model == 'rank_composite':
        return None
    stop = start - purge_gap + 1
    features = feature_cube[stop - training:stop]
    return _fit_model(model, features.reshape(-1, features.shape[-1]), labels[stop - training:stop].ravel(),
                      alpha, holding=holding, overlap_adjusted=overlap_adjusted)


def _allocation_event(day, anchor, holding, rebalance):
    phase = (day - anchor) % rebalance
    if phase == 0:
        return 'target'
    return 'exit' if phase == holding else 'hold'


def _liquidity_inputs(panel, dates, names, closes, returns, risk_periods):
    import numpy as np

    if 'interval_minutes' in panel:
        volume = np.asarray([[panel['series'][symbol][day][4] for symbol in names] for day in dates])
        bars_per_day = math.ceil(390 / panel['interval_minutes'])
    else:
        if any(len(row) != 8 for symbol in names for row in panel['series'][symbol]):
            raise ValueError('ADV impact requires complete OHLCV volume')
        volume = np.asarray([[row[7] for row in panel['series'][symbol]] for symbol in names]).T
        bars_per_day = 1
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError('ADV impact requires finite nonnegative volume')
    notional = volume * closes
    # Use only observations visible at the decision, including the completed
    # decision bar. Intraday ADV is the same-clock mean scaled by regular bars/day.
    adv = np.empty_like(closes)
    volatility = np.empty_like(closes)
    adv[:risk_periods] = volatility[:risk_periods] = np.nan
    for day in range(risk_periods, len(dates)):
        adv[day] = notional[day - risk_periods + 1:day + 1].mean(axis=0) * bars_per_day
        volatility[day] = returns[day - risk_periods:day].std(axis=0, ddof=1) * math.sqrt(bars_per_day)
    if not (adv[risk_periods:] > 0).all():
        raise ValueError('ADV impact requires positive trailing dollar volume')
    return volatility / np.sqrt(adv)


def _apply_turnover_buffer(holdings, target, *, turnover_buffer: float = 0.0,
                           min_trade_weight: float = 0.0, exposure_mode: str = 'long_only',
                           gross_cap: float = 1.0):
    """Apply a reusable per-asset weight-drift deadband without blocking exits or reversals."""
    import numpy as np

    active_mask = (np.abs(holdings) > 1e-12) | (np.abs(target) > 1e-12)
    evaluated = int(np.sum(active_mask))
    if turnover_buffer <= 0.0 and min_trade_weight <= 0.0:
        return target, 0, evaluated, False

    adjusted = target.copy()
    kept_mask = np.zeros(len(target), dtype=bool)
    buffered = 0
    for idx in range(len(target)):
        h = float(holdings[idx])
        t = float(target[idx])
        if abs(h) <= 1e-12 or abs(t) <= 1e-12 or (h * t) <= 0.0:
            # Always execute fresh entries, full exits, and direction reversals.
            continue
        abs_diff = abs(t - h)
        rel_diff = abs_diff / max(abs(t), abs(h))
        if ((turnover_buffer > 0.0 and rel_diff <= turnover_buffer)
                or (min_trade_weight > 0.0 and abs_diff < min_trade_weight)):
            adjusted[idx] = h
            kept_mask[idx] = True
            buffered += 1

    # Preserve exposure/cash feasibility by scaling only the unbuffered trading leg if needed.
    kept_gross = float(np.abs(adjusted[kept_mask]).sum())
    trade_mask = (~kept_mask) & (np.abs(adjusted) > 1e-12)
    trade_gross = float(np.abs(adjusted[trade_mask]).sum())
    max_allowed = min(1.0, max(gross_cap, kept_gross)) if exposure_mode == 'long_only' else max(gross_cap, kept_gross)
    if kept_gross + trade_gross > max_allowed + 1e-12 and trade_gross > 1e-12:
        room = max(0.0, max_allowed - kept_gross)
        adjusted[trade_mask] *= room / trade_gross

    fully_suppressed = bool(np.allclose(adjusted, holdings, atol=1e-12, rtol=0.0))
    return adjusted, buffered, evaluated, fully_suppressed


def _simulate_nav(targets, opens, distributions, decisions, bps: float, *,
                  impact_bps_per_turnover: float = 0.0,
                  borrow_bps_annual: float = 0.0,
                  cash_rate_annual: float = 0.0,
                  periods_per_year: float = 252.0, entry_lag: int = 1,
                  liquidity=None, impact_coefficient=0., reference_capital=10_000.,
                  turnover_buffer: float = 0.0, min_trade_weight: float = 0.0,
                  exposure_mode: str = 'long_only', gross_cap: float = 1.0,
                  record_trace: bool = False):
    """Apply targets at execution opens. A None target carries existing shares."""
    import numpy as np
    from scipy.optimize import brentq

    holdings = np.zeros(opens.shape[1], dtype=float)
    rate = bps / 10_000.0
    impact_rate = impact_bps_per_turnover / 10_000.0
    borrow_per_period = (borrow_bps_annual / 10_000.0) / periods_per_year
    cash_per_period = (cash_rate_annual / 10_000.0) / periods_per_year

    returns, turnover, fees = [], [], []
    gross_exposures, net_exposures, max_weights = [], [], []
    applied_weights_trace = [] if record_trace else None
    rebalance_events = 0
    suppressed_rebalances = 0
    buffered_asset_decisions = 0
    total_asset_decisions = 0
    gross_contrib = np.zeros_like(holdings)
    insolvent = False
    cumulative_growth = 1.0
    for idx, (day, target) in enumerate(zip(decisions, targets, strict=True)):
        if insolvent:
            returns.append(0.0)
            turnover.append(0.0)
            if applied_weights_trace is not None:
                applied_weights_trace.append(np.zeros_like(holdings))
            continue
        remaining, traded, trade_cost = 1.0, 0.0, 0.0
        notionals = holdings
        if liquidity is not None:
            impact_scale = impact_coefficient * math.sqrt(cumulative_growth * reference_capital) * liquidity[day]
        else:
            impact_scale = None

        def execution_cost(trades, nav=1.):
            fees = rate * float(trades.sum())
            if impact_scale is not None:
                return fees + float(impact_scale @ (trades ** 1.5))
            return fees + impact_rate * float(trades @ trades) / nav

        if target is not None:
            rebalance_events += 1
            eff_target, n_buf, n_eval, suppressed = _apply_turnover_buffer(
                holdings, target,
                turnover_buffer=turnover_buffer,
                min_trade_weight=min_trade_weight,
                exposure_mode=exposure_mode,
                gross_cap=gross_cap,
            )
            buffered_asset_decisions += n_buf
            total_asset_decisions += n_eval
            if suppressed:
                suppressed_rebalances += 1
            else:
                def budget(nav):
                    diff = np.abs(nav * eff_target - holdings)
                    return nav + execution_cost(diff) - 1.0

                if budget(0.0) >= 0.0:
                    returns.append(-1.0)
                    turnover.append(0.0)
                    if applied_weights_trace is not None:
                        applied_weights_trace.append(np.zeros_like(holdings))
                    insolvent = True
                    continue
                remaining = brentq(budget, 0.0, 1.0)
                notionals = remaining * eff_target
                traded = float(np.abs(notionals - holdings).sum())
                trade_cost = 1.0 - remaining
        if applied_weights_trace is not None:
            applied_weights_trace.append((notionals / remaining).copy())
        gross_exposures.append(float(np.abs(notionals).sum() / remaining))
        net_exposures.append(float(notionals.sum() / remaining))
        max_weights.append(float(np.max(np.abs(notionals)) / remaining))

        # Price return + dividends (signed: shorts pay dividends and lose when price rises)
        entry = day + entry_lag
        price_ratio = opens[entry + 1] / opens[entry]
        asset_pnl = notionals * (price_ratio - 1.0 + distributions[entry + 1] / opens[entry])
        gross_contrib += asset_pnl

        short_notional = float(np.abs(np.minimum(notionals, 0.0)).sum())
        # Short proceeds are collateral with zero rebate. Debit cash pays the
        # declared cash rate, and the separate stock borrow fee applies to shorts.
        cash_balance = remaining - float(np.maximum(notionals, 0.0).sum())
        financing = cash_balance * cash_per_period - short_notional * borrow_per_period

        nav = remaining + float(asset_pnl.sum()) + financing
        exit_notionals = np.abs(notionals * price_ratio)
        exit_turn = float(exit_notionals.sum()) if idx == len(decisions) - 1 and nav > 0 else 0.0
        exit_cost = execution_cost(exit_notionals, nav) if exit_turn else 0.0
        end_nav = nav - exit_cost
        insolvent = end_nav <= 1e-12
        if not insolvent:
            holdings = (notionals * price_ratio) / nav
        cumulative_growth *= max(0.0, end_nav)
        returns.append(float(max(0.0, end_nav) - 1.0))
        turnover.append(float(traded + exit_turn))
        fees.append(float(trade_cost + exit_cost))
    stats = {
        'turnover_sum': float(sum(turnover)),
        'average_turnover': float(sum(turnover) / len(returns)),
        'fee_fraction_sum': float(sum(fees)),
        'asset_contribution_sum': [float(x) for x in gross_contrib],
        'mean_marked_gross_exposure': float(np.mean(gross_exposures)) if gross_exposures else 0.0,
        'mean_marked_net_exposure': float(np.mean(net_exposures)) if net_exposures else 0.0,
        'max_marked_asset_weight': max(max_weights, default=0.0),
        'rebalance_events': rebalance_events,
        'suppressed_rebalances': suppressed_rebalances,
        'buffered_asset_decisions': buffered_asset_decisions,
        'total_asset_decisions': total_asset_decisions,
        'buffer_binding_rate': float(buffered_asset_decisions / total_asset_decisions) if total_asset_decisions else 0.0,
        'insolvent': insolvent,
    }
    if record_trace:
        stats['_trace'] = {'weights': applied_weights_trace, 'turnover': turnover}
    return returns, stats


def _risk_and_factor_report(returns, market_returns, *, periods_per_year: float = 252.0,
                            cash_return: float = 0.0, holding_sessions: int = 1) -> dict[str, Any]:
    import numpy as np

    r = np.asarray(returns, dtype=float)
    m = np.asarray(market_returns, dtype=float) - cash_return
    n = len(r)
    excess = r - cash_return
    mean_d = float(np.mean(excess))
    std_d = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    down_std = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    var_95 = float(np.quantile(r, 0.05))
    tail_mass = 0.05 * n
    count = int(tail_mass)
    ordered = np.sort(r)
    cvar_95 = float((ordered[:count].sum() + (tail_mass - count) * ordered[count]) / tail_mass)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    underwater = equity < peak - 1e-12
    max_dur, cur = 0, 0
    for flag in underwater:
        cur = cur + 1 if flag else 0
        max_dur = max(max_dur, cur)

    factor = {'alpha_period_bps': None, 'alpha_hac_t': None, 'alpha_hac_p': None, 'market_beta': None, 'r_squared': None}
    if n >= 12 and float(np.std(m)) > 1e-12:
        if std_d <= 1e-12:
            factor = {'alpha_period_bps': float(mean_d * 10_000.0), 'alpha_hac_t': None, 'alpha_hac_p': None,
                      'market_beta': 0.0, 'r_squared': 0.0}
        else:
            try:
                import statsmodels.api as sm

                nw_lags = max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0))), max(0, int(holding_sessions) - 1))
                nw_lags = min(nw_lags, max(1, n // 4))
                x = sm.add_constant(m)
                fit = sm.OLS(excess, x).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                factor = {
                    'alpha_period_bps': float(fit.params[0] * 10_000.0),
                    'alpha_hac_t': float(fit.tvalues[0]) if np.isfinite(fit.tvalues[0]) else None,
                    'alpha_hac_p': float(fit.pvalues[0]) if np.isfinite(fit.pvalues[0]) else None,
                    'market_beta': float(fit.params[1]),
                    'r_squared': float(fit.rsquared),
                }
            except ImportError:
                cov = float(np.cov(excess, m)[0, 1])
                beta = cov / float(np.var(m, ddof=1))
                factor['market_beta'] = float(beta)
                factor['alpha_period_bps'] = float((mean_d - beta * float(np.mean(m))) * 10_000.0)

    ann = math.sqrt(float(periods_per_year))
    return {
        'sample_annualized_sharpe': float(mean_d / std_d * ann) if std_d > 1e-12 else None,
        'sample_annualized_sortino': float(mean_d / down_std * ann) if down_std > 1e-12 else None,
        'empirical_period_var_95': var_95,
        'empirical_period_cvar_95': cvar_95,
        'max_drawdown_duration_sessions': int(max_dur),
        'factor_regression': factor,
    }


def _robustness_report(variant_path, baseline_path, mkt_close_ret, decisions, lookback: int,
                       *, periods_per_year: float = 252.0) -> dict[str, Any]:
    """Sub-period stability and market-regime slices using strictly prior benchmark history."""
    import numpy as np

    r = np.asarray(variant_path, dtype=float)
    b = np.asarray(baseline_path, dtype=float)
    n = len(r)
    if n < 12:
        return {'status': 'insufficient_sample', 'sessions': n}

    def _slice_stats(mask):
        idx = np.where(mask)[0]
        if len(idx) < 4:
            return {'sessions': int(len(idx)), 'return': None, 'excess_vs_equal_weight': None}
        sub_r, sub_b = r[idx], b[idx]
        ret = float(np.prod(1.0 + sub_r) - 1.0)
        bret = float(np.prod(1.0 + sub_b) - 1.0)
        sd = float(np.std(sub_r, ddof=1))
        sharpe = float(np.mean(sub_r) / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else None
        return {
            'sessions': int(len(idx)),
            'return': ret,
            'excess_vs_equal_weight': ret - bret,
            'sample_annualized_sharpe': sharpe,
        }

    mid = n // 2
    first_half = np.zeros(n, dtype=bool)
    first_half[:mid] = True
    # Strictly prior benchmark trend and vol at each decision day (returns <= decision day)
    prior_trend = np.array([
        float(np.prod(1.0 + mkt_close_ret[day - lookback:day]) - 1.0) for day in decisions
    ])
    prior_vol = np.array([
        float(np.std(mkt_close_ret[day - lookback:day], ddof=1)) for day in decisions
    ])
    med_vol = float(np.median(prior_vol))
    return {
        'status': 'computed',
        'sub_periods': {
            'first_half': _slice_stats(first_half),
            'second_half': _slice_stats(~first_half),
        },
        'regimes': {
            'prior_benchmark_up': _slice_stats(prior_trend >= 0.0),
            'prior_benchmark_down': _slice_stats(prior_trend < 0.0),
            'high_volatility': _slice_stats(prior_vol >= med_vol),
            'low_volatility': _slice_stats(prior_vol < med_vol),
        },
    }


def _multiple_testing(paths: dict[str, list[float]], baseline_name: str, variants: list[str],
                      block: int, *, seed: int = 20261127) -> dict[str, Any]:
    """Hansen SPA (via arch when installed) or centered max-t stationary bootstrap fallback."""
    import numpy as np

    base = np.asarray(paths[baseline_name], dtype=float)
    diffs = np.column_stack([np.asarray(paths[name], dtype=float) - base for name in variants])
    size = len(base)
    meta = {'control': baseline_name, 'variants': variants, 'sessions': size, 'mean_block_sessions': block}
    if size < max(24, 6 * block) or (np.std(diffs, axis=0) <= 1e-12).any():
        return {**meta, 'status': 'abstain', 'reason': 'insufficient blocks or constant differential'}

    try:
        from arch.bootstrap import SPA

        loss_bench = -base
        loss_models = np.column_stack([-np.asarray(paths[name], dtype=float) for name in variants])
        spa = SPA(loss_bench, loss_models, block_size=block, reps=1999, bootstrap='stationary',
                  studentize=True, seed=seed)
        spa.compute()
        pvals = {k: float(v) for k, v in spa.pvalues.items()}
        return {
            **meta,
            'status': 'arch_hansen_spa',
            'replicates': 1999,
            'seed': seed,
            'family_p_value': pvals.get('consistent'),
            'spa_p_values': pvals,
            'daily_excess_bps': {name: float(np.mean(diffs[:, i]) * 10_000.0) for i, name in enumerate(variants)},
        }
    except Exception:
        rng = np.random.default_rng(seed)
        reps = 1999
        centered = diffs - diffs.mean(axis=0)
        means = np.array([centered[stationary_indices(rng, size, block)].mean(axis=0) for _ in range(reps)])
        scale = means.std(axis=0, ddof=1)
        if (scale <= 1e-12).any():
            return {**meta, 'status': 'abstain', 'reason': 'degenerate resampled standard error'}
        maximum = (means / scale).max(axis=1)
        observed = diffs.mean(axis=0) / scale
        pvals = (1 + (maximum[:, None] >= observed).sum(axis=0)) / (reps + 1)
        return {
            **meta,
            'status': 'centered_stationary_max_t',
            'replicates': reps,
            'seed': seed,
            'family_p_value': float(min(pvals)),
            'adjusted_p_values': dict(zip(variants, pvals.tolist())),
            'daily_excess_bps': {name: float(np.mean(diffs[:, i]) * 10_000.0) for i, name in enumerate(variants)},
        }


def quant_experiment(panel: dict, spec: dict, *,
                     custom_features: dict[str, dict[str, list[float | None]]] | None = None,
                     _record_trace: bool = False) -> dict[str, Any]:
    """Run a purged/embargoed chronological walk-forward quantitative strategy experiment.

    Supports configurable holding/rebalance horizons (with multi-step label purging),
    long-only or long-short hedging research modes, custom features, execution friction
    parameters, and sub-period/regime robustness analysis.
    """
    import numpy as np
    from sklearn.covariance import LedoitWolf

    dates, names, opens, closes, _, distributions, _, daily_close_ret, _ = _extract_arrays(
        panel, spec['benchmark']
    )
    model_kind = spec.get('model', 'ridge')
    construction = spec.get('construction', 'inverse_vol')
    exposure_mode = spec.get('exposure_mode', 'long_only')
    net_exposure_target = float(spec.get('net_exposure_target', 0.0))
    features = tuple(spec.get('features') or ('rel_ret_1d', 'rel_ret_lookback', 'vol_lookback', 'beta_residual'))
    feature_scaling = spec.get('feature_scaling', 'pooled')
    overlap_adjusted = spec.get('overlap_adjusted', True)
    if type(overlap_adjusted) is not bool:
        raise ValueError('overlap_adjusted must be boolean')
    if model_kind not in MODELS:
        raise ValueError(f'Unsupported model {model_kind!r}; choose from {MODELS}')
    if construction not in CONSTRUCTIONS:
        raise ValueError(f'Unsupported construction {construction!r}; choose from {CONSTRUCTIONS}')
    if exposure_mode not in EXPOSURE_MODES:
        raise ValueError(f'Unsupported exposure_mode {exposure_mode!r}; choose from {EXPOSURE_MODES}')
    formulas = compile_feature_formulas(spec.get('feature_formulas', {}))
    factor_exprs = compile_factor_expressions(spec.get('factor_expressions', {}))
    factor_preproc = compile_factor_preprocessing(spec.get('factor_preprocessing', {}), factor_exprs)
    if set(formulas) & set(factor_exprs):
        raise ValueError('A feature cannot be both a feature_formula and a factor_expression')
    if custom_features and (set(formulas) | set(factor_exprs)).intersection(custom_features):
        raise ValueError('A feature cannot be both a formula/expression and a supplied array')
    allowed_features = set(FEATURES) | set(formulas) | set(factor_exprs) | (set(custom_features) if custom_features else set())
    if not features or any(f not in allowed_features for f in features):
        raise ValueError(f'Features must be a nonempty subset of {sorted(allowed_features)}')
    _validate_referenced_factor_expressions(factor_exprs, features)

    lookback = int(spec.get('lookback', 20))
    risk_sessions = int(spec.get('risk_sessions', 20))
    training = int(spec.get('training_sessions', 60))
    test = int(spec.get('test_sessions', 20))
    holding = int(spec.get('holding_sessions', 1))
    rebalance_every = int(spec.get('rebalance_every', holding))
    embargo = int(spec.get('embargo_sessions', 1))
    positions = int(spec.get('positions', min(3, len(names))))
    max_gross = 2.0 if exposure_mode == 'long_short' else 1.0
    gross_exposure_cap = float(spec['gross_exposure_cap']) if 'gross_exposure_cap' in spec else None
    if gross_exposure_cap is not None and (not math.isfinite(gross_exposure_cap) or not 0 < gross_exposure_cap <= max_gross):
        raise ValueError('gross_exposure_cap must be finite and within exposure mode bounds')
    if 'gross' in spec:
        gross = float(spec['gross'])
        if gross_exposure_cap is not None and gross > gross_exposure_cap + 1e-12:
            raise ValueError('gross cannot exceed gross_exposure_cap')
    else:
        gross = min(0.9, gross_exposure_cap) if gross_exposure_cap is not None else 0.9
    effective_gross_cap = gross_exposure_cap if gross_exposure_cap is not None else gross
    max_weight = float(spec.get('max_weight', max(0.5, gross / max(1, positions))))
    cost_bps = float(spec.get('cost_bps_per_side', 5))
    impact_bps = float(spec.get('impact_bps_per_turnover', 0.0))
    impact_coefficient = float(spec.get('adv_impact_coefficient', 0.))
    reference_capital = float(spec.get('reference_capital_usd', 10_000.))
    if (not math.isfinite(impact_coefficient) or impact_coefficient < 0
            or not math.isfinite(reference_capital) or reference_capital <= 0
            or impact_coefficient and impact_bps):
        raise ValueError('Use finite positive reference capital and one impact model')
    borrow_bps_annual = float(spec.get('borrow_bps_annual', 50.0 if exposure_mode == 'long_short' else 0.0))
    cash_rate_annual = float(spec.get('cash_rate_annual', 0.0))
    periods_per_year = float(spec.get('periods_per_year', _default_periods_per_year(panel)))
    bootstrap_block = int(spec.get('bootstrap_block', max(5, min(holding, 60))))
    turnover_buffer = float(spec.get('turnover_buffer', 0.0))
    min_trade_weight = float(spec.get('min_trade_weight', 0.0))
    verify_causality = spec.get('verify_causality', False)
    if type(verify_causality) is not bool:
        raise ValueError('verify_causality must be boolean')
    hyperparams = list(spec.get('hyperparams') or ([0.1, 1.0, 10.0] if model_kind != 'rank_composite' else [1.0]))

    min_pos = 1 if exposure_mode == 'long_short' else 2
    if (not min_pos <= positions <= len(names) or not 3 <= lookback <= 756 or not 5 <= risk_sessions <= 504
            or not 15 <= training <= 5040 or not 2 <= test <= 1008 or not 1 <= holding <= 504
            or not 1 <= rebalance_every <= 504 or not 0 <= embargo <= 126
            or not 0 < gross <= max_gross or not 0 < max_weight <= max_gross
            or not -max_gross <= net_exposure_target <= max_gross
            or not 0 <= cost_bps <= 200 or not 0 <= impact_bps <= 200
            or not 0 <= borrow_bps_annual <= 2000 or not 0 <= cash_rate_annual <= 2000
            or not math.isfinite(turnover_buffer) or not 0.0 <= turnover_buffer < 1.0
            or not math.isfinite(min_trade_weight) or not 0.0 <= min_trade_weight <= 0.5
            or not math.isfinite(periods_per_year) or periods_per_year <= 0
            or not 1 <= len(hyperparams) <= 7 or not 2 <= bootstrap_block <= 252):
        raise ValueError('Experiment parameters exceed valid bounds')

    entry_lag = _entry_lag(panel)
    # The label ends at open[d + entry_lag + holding], at or before the
    # embargo cutoff. Test decisions observe their own completed bar.
    purge_gap = holding + entry_lag + embargo
    first = max(risk_sessions, lookback + training - 1 + purge_gap)
    if first + test + entry_lag + 1 > len(dates):
        raise ValueError('Insufficient panel dates for lookback, training, purge/embargo, and test window')

    feature_cube = _compute_feature_cube(
        daily_close_ret, lookback, features, names=names, custom_features=custom_features,
        feature_formulas=formulas, factor_expressions=factor_exprs, factor_preprocessing=factor_preproc,
        panel=panel, benchmark=spec['benchmark'],
    )
    feature_cube = _standardize_features(feature_cube, feature_scaling)
    fwd_open = _forward_open_returns(opens, distributions, holding, entry_lag=entry_lag)
    labels = fwd_open[:, :-1] - fwd_open[:, -1:]  # index d corresponds to decision day d

    variants = {f'{model_kind}_{i + 1}': float(hp) for i, hp in enumerate(hyperparams)}
    if any(not math.isfinite(hp) or hp <= 0 for hp in variants.values()):
        raise ValueError('Model hyperparameters must be finite and positive')
    if model_kind == 'rank_composite' and len(variants) != 1:
        raise ValueError('Rank composite has no fitted hyperparameters')
    decisions, folds = [], []
    weights = {name: [] for name in (*variants, 'equal_weight', 'market', 'cash')}
    n_all = len(names) + 1

    last_rebalance_weights = {name: np.zeros(n_all, dtype=float) for name in weights}
    for start in range(first, len(dates) - entry_lag - 1, test):
        stop = min(start + test, len(dates) - entry_lag - 1)
        train_end_excl = start - purge_gap + 1  # max train day = start - purge_gap; label closes at start - embargo
        train_days = np.arange(train_end_excl - training, train_end_excl)
        fitted = {name: _fit_at(start, feature_cube, labels, model_kind, hp, training, purge_gap,
                                holding=holding, overlap_adjusted=overlap_adjusted)
                  for name, hp in variants.items()}
        folds.append({
            'decision_start': dates[start],
            'decision_through': dates[stop - 1],
            'training_start': dates[int(train_days[0])],
            'training_end': dates[int(train_days[-1])],
            'last_training_label_available': dates[int(train_days[-1]) + holding + entry_lag],
            'purge_plus_embargo_sessions': purge_gap,
        })
        for day in range(start, stop):
            decisions.append(day)
            event = _allocation_event(day, first, holding, rebalance_every)
            if event == 'target':
                ret_win = daily_close_ret[day - risk_sessions:day, :-1]
                cov = LedoitWolf().fit(ret_win).covariance_
                for vname, model in fitted.items():
                    last_rebalance_weights[vname] = _target_weights(
                        model_kind, model, feature_cube[day], cov, construction, positions, gross,
                        max_weight, exposure_mode, net_exposure_target, risk_returns=ret_win,
                    )
                last_rebalance_weights['equal_weight'][:-1] = min(gross, 1.0) / len(names)
                last_rebalance_weights['market'][-1] = min(gross, 1.0)
            elif event == 'exit':
                for target in last_rebalance_weights.values():
                    target.fill(0.0)
            for name, target in last_rebalance_weights.items():
                weights[name].append(target.copy() if event != 'hold' else None)

    market = np.zeros(n_all, dtype=float)
    market[-1] = 1.0
    mkt_path, _ = _simulate_nav(
        [market, *([None] * (len(decisions) - 1))], opens, distributions, decisions, 0.0,
        periods_per_year=periods_per_year, entry_lag=entry_lag,
    )
    liquidity = (_liquidity_inputs(panel, dates, [*names, spec['benchmark']], closes, daily_close_ret, risk_sessions)
                 if impact_coefficient else None)
    reports, paths, stress_paths, traces = {}, {}, {}, {}
    for name, w_rows in weights.items():
        use_buffer = name in variants
        path, costs = _simulate_nav(
            w_rows, opens, distributions, decisions, cost_bps,
            impact_bps_per_turnover=impact_bps, liquidity=liquidity,
            impact_coefficient=impact_coefficient, reference_capital=reference_capital,
            borrow_bps_annual=borrow_bps_annual if use_buffer else 0.0,
            cash_rate_annual=cash_rate_annual,
            periods_per_year=periods_per_year, entry_lag=entry_lag,
            turnover_buffer=turnover_buffer if use_buffer else 0.0,
            min_trade_weight=min_trade_weight if use_buffer else 0.0,
            exposure_mode=exposure_mode,
            gross_cap=effective_gross_cap,
            record_trace=_record_trace and use_buffer,
        )
        if _record_trace and '_trace' in costs:
            traces[name] = costs.pop('_trace')
        stress, _ = _simulate_nav(
            w_rows, opens, distributions, decisions, cost_bps * 2.0,
            impact_bps_per_turnover=impact_bps * 2.0, liquidity=liquidity,
            impact_coefficient=impact_coefficient * 2., reference_capital=reference_capital,
            borrow_bps_annual=borrow_bps_annual if use_buffer else 0.0,
            cash_rate_annual=cash_rate_annual,
            periods_per_year=periods_per_year, entry_lag=entry_lag,
            turnover_buffer=turnover_buffer if use_buffer else 0.0,
            min_trade_weight=min_trade_weight if use_buffer else 0.0,
            exposure_mode=exposure_mode,
            gross_cap=effective_gross_cap,
        )
        risk = _risk_and_factor_report(path, mkt_path, periods_per_year=periods_per_year,
                                       cash_return=cash_rate_annual / (10_000.0 * periods_per_year),
                                       holding_sessions=holding)
        w_arr = np.asarray([row for row in w_rows if row is not None], dtype=float)
        abs_w = np.abs(w_arr)
        metrics = summary(path)
        scale = math.sqrt(periods_per_year / 252)
        metrics['annual_vol'] *= scale
        if metrics['sharpe_zero_cash_rate'] is not None:
            metrics['sharpe_zero_cash_rate'] *= scale
        stress_metrics = summary(stress)
        if stress_metrics['sharpe_zero_cash_rate'] is not None:
            stress_metrics['sharpe_zero_cash_rate'] *= scale
        reports[name] = {
            **metrics,
            **costs,
            'double_cost_return': stress_metrics['return'],
            'double_cost_sharpe': stress_metrics['sharpe_zero_cash_rate'],
            'mean_gross_exposure': float(np.mean(abs_w.sum(axis=1))),
            'mean_net_exposure': float(np.mean(w_arr.sum(axis=1))),
            'max_asset_weight': float(abs_w.max()),
            'average_hhi': float(np.mean((w_arr ** 2).sum(axis=1))),
            **risk,
        }
        paths[name] = path
        stress_paths[name] = stress

    baseline_for_spa = 'cash' if exposure_mode == 'long_short' and abs(net_exposure_target) < 0.25 else 'equal_weight'
    control_ret = float(reports[baseline_for_spa]['return'])
    for vname in variants:
        turn_sum = float(reports[vname]['turnover_sum'])
        reports[vname]['breakeven_extra_cost_bps_vs_control'] = (
            float((reports[vname]['return'] - control_ret) / turn_sum * 10_000.0)
            if turn_sum > 1e-12 else None
        )
    family = _multiple_testing(paths, baseline_for_spa, list(variants), bootstrap_block)
    primary_variant = max(variants, key=lambda v: reports[v]['return'])
    robustness = _robustness_report(
        paths[primary_variant], paths['equal_weight'], daily_close_ret[:, -1],
        decisions, lookback, periods_per_year=periods_per_year,
    )
    report = {
        'engine': VERSION, 'estimation_revision': ESTIMATION_REVISION,
        'grade': 'retrospective purged walk-forward development',
        'selection': {'state': 'NO_TRIAL', 'orders': 0},
        'model': model_kind,
        'panel_digest': fingerprint(panel),
        'construction': construction,
        'exposure_mode': exposure_mode,
        'holding_sessions': holding,
        'rebalance_every': rebalance_every,
        'periods_per_year': periods_per_year,
        'features': list(features),
        'variants': variants,
        'symbol_order': [*names, spec['benchmark']],
        'benchmark': spec['benchmark'],
        'specification': spec,
        'allocation_specification': {
            'variant_hyperparameters': variants, 'features': list(features), 'lookback': lookback,
            'risk_periods': risk_sessions, 'training_periods': training, 'refit_periods': test,
            'embargo_periods': embargo, 'positions': positions, 'gross': gross, 'max_weight': max_weight,
            'exposure_mode': exposure_mode,
            'net_exposure_target': net_exposure_target,
            'gross_exposure_cap': effective_gross_cap,
            'borrow_bps_annual': borrow_bps_annual,
            'has_external_features': any(feature not in FEATURES and feature not in formulas and feature not in factor_exprs
                                         for feature in features),
            **({'feature_formulas': formulas} if formulas else {}),
            **({'factor_expressions': factor_exprs} if factor_exprs else {}),
            **({'factor_preprocessing': factor_preproc} if factor_preproc else {}),
            **({'turnover_buffer': turnover_buffer} if turnover_buffer > 0.0 else {}),
            **({'min_trade_weight': min_trade_weight} if min_trade_weight > 0.0 else {}),
            'interval_minutes': panel.get('interval_minutes'),
            'feature_scaling': feature_scaling, 'overlap_adjusted': overlap_adjusted, 'start': dates[0],
        },
        'first_decision': dates[decisions[0]],
        'first_entry': dates[decisions[0] + entry_lag],
        'entry_lag_bars': entry_lag,
        'last_exit': dates[decisions[-1] + entry_lag + 1],
        'folds': folds,
        'summaries': reports,
        'family': family,
        'robustness': {'variant': primary_variant, **robustness},
        'aligned_returns': paths,
        'aligned_stress_returns': stress_paths,
        'limitations': [
            'Retrospective panel with fixed membership; no live execution or delisting proceeds modeled.',
            'Hypothetical open-to-open fills with modeled transaction, impact, and financing assumptions.',
            'Targets change on rebalance, expiry or final liquidation. Held shares drift between trades.',
            'Target exposure statistics describe trade decisions. Marked exposure may drift beyond target caps.',
            'Square-root annualization is a descriptive iid scaling. Intraday periods include overnight gaps.',
            'Family inference covers this run only, conditional on its declared variants and observed sample.',
            *(['Custom feature arrays have unverified point-in-time availability.'] if custom_features else []),
            *(
                ['Long-short/hedged mode is retrospective research only; standing Paper authority remains long-only USD equities.']
                if exposure_mode == 'long_short' else []
            ),
        ],
    }
    if _record_trace:
        report['_trace'] = traces
    if verify_causality and not _record_trace:
        causality = verify_experiment_causality(panel, spec, custom_features=custom_features, report=report)
        report['causality_verification'] = causality
        if causality['passed'] is False:
            raise ValueError(f"End-to-end causality prefix verification failed: {causality.get('reason', 'prefix mismatch')}")
    return report


def _truncate_panel(panel: dict, cutoff_len: int, benchmark: str) -> dict:
    """Return a strict prefix of a daily or intraday panel containing only the first cutoff_len bars."""
    if 'dates' in panel and isinstance(panel['series'][benchmark], list):
        return {
            **panel,
            'dates': panel['dates'][:cutoff_len],
            'series': {sym: rows[:cutoff_len] for sym, rows in panel['series'].items()},
        }
    stamps = sorted(panel['series'][benchmark].keys(), key=datetime.fromisoformat)[:cutoff_len]
    keep = set(stamps)
    return {
        **panel,
        'series': {
            sym: {ts: bar for ts, bar in bars.items() if ts in keep}
            for sym, bars in panel['series'].items()
        },
    }


def verify_experiment_causality(
    panel: dict,
    spec: dict,
    *,
    custom_features: dict[str, dict[str, list[float | None]]] | None = None,
    report: dict[str, Any] | None = None,
    cutoffs: int = 3,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """End-to-end truncation/cutoff prefix check across features, fitting, sizing, buffering, and NAV.

    Truncates input bars strictly at interior historical cutoffs, reruns quant_experiment from scratch,
    and asserts exact agreement on every prior fold, applied weight vector, turnover, and net return
    before the truncation boundary's artificial terminal liquidation bar.
    """
    import numpy as np

    if not 1 <= int(cutoffs) <= 5:
        raise ValueError('cutoffs must be between 1 and 5')
    base_spec = {k: v for k, v in spec.items() if k != 'verify_causality'}
    dates, _, _, _, _, _, _, _, _ = _extract_arrays(panel, base_spec['benchmark'])
    full = quant_experiment(panel, base_spec, custom_features=custom_features, _record_trace=True)
    full_traces = full.pop('_trace')
    if report is not None:
        # Ensure supplied report aligns with the traced run.
        for vname in full['variants']:
            if not np.allclose(report['aligned_returns'][vname], full['aligned_returns'][vname], atol=tolerance, rtol=0.0):
                return {'status': 'failed', 'passed': False, 'reason': f'non_deterministic_replay:{vname}',
                        'cutoffs_checked': 0, 'checks': []}

    lookback = int(base_spec.get('lookback', 20))
    risk_sessions = int(base_spec.get('risk_sessions', 20))
    training = int(base_spec.get('training_sessions', 60))
    test = int(base_spec.get('test_sessions', 20))
    holding = int(base_spec.get('holding_sessions', 1))
    embargo = int(base_spec.get('embargo_sessions', 1))
    entry_lag = _entry_lag(panel)
    purge_gap = holding + entry_lag + embargo
    first = max(risk_sessions, lookback + training - 1 + purge_gap)
    # Truncated panel needs at least first + test + entry_lag + 2 bars so at least one non-terminal prefix bar exists.
    min_len = first + test + entry_lag + 2
    total_len = len(dates)
    if min_len >= total_len:
        return {
            'status': 'abstain',
            'passed': None,
            'reason': 'panel_too_short_for_cutoff_truncation',
            'cutoffs_checked': 0,
            'checks': [],
        }

    available = list(range(min_len, total_len))
    k = min(int(cutoffs), len(available))
    if k == 1:
        cutoff_lengths = [available[len(available) // 2]]
    else:
        idxs = [round(i * (len(available) - 1) / (k - 1)) for i in range(k)]
        cutoff_lengths = sorted({available[idx] for idx in idxs})

    checks = []
    max_ret_diff = 0.0
    max_wt_diff = 0.0
    max_turn_diff = 0.0
    all_passed = True
    first_reason = None

    for cut_len in cutoff_lengths:
        trunc_panel = _truncate_panel(panel, cut_len, base_spec['benchmark'])
        trunc_custom = None
        if custom_features:
            trunc_custom = {
                fname: {sym: vals[:cut_len] for sym, vals in smap.items()}
                for fname, smap in custom_features.items()
            }
        trunc = quant_experiment(trunc_panel, base_spec, custom_features=trunc_custom, _record_trace=True)
        trunc_traces = trunc.pop('_trace')
        sample_v = next(iter(full['variants']))
        n_trunc = len(trunc['aligned_returns'][sample_v])
        n_prefix = n_trunc - 1  # Exclude artificial terminal liquidation on the final truncated bar.

        cutoff_ok = True
        reason = None
        if trunc['first_decision'] != full['first_decision'] or trunc['first_entry'] != full['first_entry']:
            cutoff_ok = False
            reason = 'decision_anchor_shifted'
        for tf, ff in zip(trunc['folds'], full['folds']):
            if any(tf[k] != ff[k] for k in ('decision_start', 'training_start', 'training_end', 'last_training_label_available')):
                cutoff_ok = False
                reason = reason or 'fold_boundary_shifted'
                break

        c_ret = 0.0
        c_wt = 0.0
        c_turn = 0.0
        for vname in full['variants']:
            r_diff = float(np.max(np.abs(
                np.asarray(trunc['aligned_returns'][vname][:n_prefix], dtype=float)
                - np.asarray(full['aligned_returns'][vname][:n_prefix], dtype=float)
            ))) if n_prefix > 0 else 0.0
            # Compare applied weights through the entire truncated decision range including the final pre-liquidation decision.
            w_trunc = np.asarray(trunc_traces[vname]['weights'][:n_trunc], dtype=float)
            w_full = np.asarray(full_traces[vname]['weights'][:n_trunc], dtype=float)
            w_diff = float(np.max(np.abs(w_trunc - w_full))) if n_trunc > 0 else 0.0
            t_diff = float(np.max(np.abs(
                np.asarray(trunc_traces[vname]['turnover'][:n_prefix], dtype=float)
                - np.asarray(full_traces[vname]['turnover'][:n_prefix], dtype=float)
            ))) if n_prefix > 0 else 0.0
            c_ret = max(c_ret, r_diff)
            c_wt = max(c_wt, w_diff)
            c_turn = max(c_turn, t_diff)
            if r_diff > tolerance or w_diff > tolerance or t_diff > tolerance:
                cutoff_ok = False
                reason = reason or f'prefix_leak:{vname}'

        max_ret_diff = max(max_ret_diff, c_ret)
        max_wt_diff = max(max_wt_diff, c_wt)
        max_turn_diff = max(max_turn_diff, c_turn)
        if not cutoff_ok:
            all_passed = False
            first_reason = first_reason or reason
        checks.append({
            'cutoff_date': dates[cut_len - 1],
            'bars_included': cut_len,
            'prefix_decisions_checked': n_prefix,
            'weight_decisions_checked': n_trunc,
            'max_return_diff': c_ret,
            'max_weight_diff': c_wt,
            'max_turnover_diff': c_turn,
            'passed': cutoff_ok,
            **({'reason': reason} if reason else {}),
        })

    return {
        'status': 'passed' if all_passed else 'failed',
        'passed': all_passed,
        'tolerance': tolerance,
        'cutoffs_checked': len(checks),
        'max_return_diff': max_ret_diff,
        'max_weight_diff': max_wt_diff,
        'max_turnover_diff': max_turn_diff,
        **({'reason': first_reason} if first_reason else {}),
        'checks': checks,
    }


def freeze_allocation(report, panel, variant):
    """Freeze one declared fitted recipe for independently collected observations."""
    if report.get('engine') != VERSION or report.get('panel_digest') != fingerprint(panel):
        raise ValueError('Replay and input panel must match the current quant engine receipt')
    settings = report['allocation_specification']
    exposure_mode = report.get('exposure_mode', 'long_only')
    if exposure_mode not in EXPOSURE_MODES or settings['has_external_features']:
        raise ValueError('This handoff requires a supported exposure mode and causally reproducible features')
    if variant not in settings['variant_hyperparameters']:
        raise ValueError('Freeze one explicit variant from the research receipt')
    original = report['specification']
    rationale = original.get('hypothesis')
    is_ls = exposure_mode == 'long_short'
    gross_cap = float(settings.get('gross_exposure_cap', settings['gross']))
    net_target = float(settings.get('net_exposure_target', 0.0))
    borrow_bps = float(settings.get('borrow_bps_annual', 50.0 if is_ls else 0.0))
    exposure_fields: dict[str, Any] = {}
    if is_ls:
        exposure_fields = {
            'exposure_mode': 'long_short',
            'net_exposure_target': net_target,
            'gross_exposure_cap': gross_cap,
            'borrow_bps_annual': borrow_bps,
        }
    else:
        if 'gross_exposure_cap' in original:
            exposure_fields['gross_exposure_cap'] = gross_cap
        if borrow_bps > 0.0:
            exposure_fields['borrow_bps_annual'] = borrow_bps
    spec = {
        **{k: settings[k] for k in ('features', 'lookback', 'risk_periods', 'training_periods', 'refit_periods',
                                   'embargo_periods', 'positions', 'gross', 'max_weight', 'interval_minutes', 'start')},
        **{k: settings[k] for k in ('feature_scaling', 'overlap_adjusted') if k in settings},
        **exposure_fields,
        'schema': ALLOCATION_CONTRACT, 'engine': VERSION, 'benchmark': report['benchmark'],
        'symbols': report['symbol_order'][:-1], 'model': report['model'], 'construction': report['construction'],
        'alpha': settings['variant_hyperparameters'][variant], 'holding_periods': report['holding_sessions'],
        'rebalance_periods': report['rebalance_every'], 'decision_anchor': report['first_decision'],
        'development_through': report['last_exit'], 'entry_lag_bars': report['entry_lag_bars'],
        'expected_source': panel['source'], 'research_digest': fingerprint(report),
        'qualification': 'independent_forward_evidence_required',
        'execution_costs': {'fee_bps': float(original.get('cost_bps_per_side', 5)),
                            'impact_bps': float(original.get('impact_bps_per_turnover', 0)),
                            'cash_rate_annual_bps': float(original.get('cash_rate_annual', 0))},
        **({'adv_impact_coefficient': float(original['adv_impact_coefficient']),
            'reference_capital_usd': float(original.get('reference_capital_usd', 10_000.))}
           if original.get('adv_impact_coefficient') else {}),
        **({'turnover_buffer': float(settings['turnover_buffer'])} if settings.get('turnover_buffer') else {}),
        **({'min_trade_weight': float(settings['min_trade_weight'])} if settings.get('min_trade_weight') else {}),
        **({'feature_formulas': settings['feature_formulas']} if settings.get('feature_formulas') else {}),
        **({'factor_expressions': settings['factor_expressions']} if settings.get('factor_expressions') else {}),
        **({'factor_preprocessing': settings['factor_preprocessing']} if settings.get('factor_preprocessing') else {}),
        **({'economic_rationale': rationale.strip()} if isinstance(rationale, str)
           and rationale.strip() and len(rationale) <= 1000 else {}),
    }
    return {'allocation_id': fingerprint(spec), 'specification': spec}


def observe_allocation(contract, panel, *, now, development_panel=None):
    """Compute a target from a completed daily or intraday prefix with no order side effects."""
    import exchange_calendars as xcals
    import numpy as np
    from sklearn.covariance import LedoitWolf

    spec = contract['specification']
    formulas = compile_feature_formulas(spec.get('feature_formulas', {}))
    factor_exprs = compile_factor_expressions(spec.get('factor_expressions', {}))
    factor_preproc = compile_factor_preprocessing(spec.get('factor_preprocessing', {}), factor_exprs)
    if (contract['allocation_id'] != fingerprint(spec) or spec['schema'] != ALLOCATION_CONTRACT
            or spec['engine'] != VERSION or not set(spec['features']) <= set(FEATURES) | set(formulas) | set(factor_exprs)):
        raise ValueError('Invalid or obsolete allocation contract')
    dates, names, opens, _, _, distributions, _, returns, _ = _extract_arrays(panel, spec['benchmark'])
    if (names != spec['symbols'] or panel['source'] != spec['expected_source']
            or panel.get('interval_minutes') != spec['interval_minutes'] or _entry_lag(panel) != spec['entry_lag_bars']):
        raise ValueError('Panel universe, source or frequency differs from the frozen recipe')
    retrieved = datetime.fromisoformat(panel['retrieved_at'])
    cal = xcals.get_calendar('XNYS')
    if spec['interval_minutes'] is None:
        if dates[0] < spec['start']:
            raise ValueError('Allocation prefix starts before the frozen data vintage')
        if [str(day.date()) for day in cal.sessions_in_range(dates[0], dates[-1])] != dates:
            raise ValueError('Daily observation requires the complete exchange-session clock')
        closed = cal.session_close(dates[-1])
        planned_open = cal.session_open(cal.next_session(dates[-1]))
        anchor = (1 - cal.sessions_distance(spec['decision_anchor'], dates[0])
                  if dates[0] > spec['decision_anchor'] else dates.index(spec['decision_anchor']))
    else:
        width = timedelta(minutes=spec['interval_minutes'])
        bar_start = datetime.fromisoformat(dates[-1])
        first = datetime.fromisoformat(dates[0])
        frozen = datetime.fromisoformat(spec['decision_anchor'])
        if first < datetime.fromisoformat(spec['start']):
            raise ValueError('Allocation prefix starts before the frozen data vintage')
        session = bar_start.astimezone(cal.tz).date().isoformat()
        closed = min(bar_start + width, cal.session_close(session))
        planned_open = bar_start
        for _ in range(spec['entry_lag_bars']):
            planned_open += width
            if planned_open >= cal.session_close(session):
                session = cal.next_session(session)
                planned_open = cal.session_open(session)
        if first > frozen:
            anchor = -sum(
                frozen <= cal.session_open(day) + offset * width < first
                for day in cal.sessions_in_range(frozen.astimezone(cal.tz).date().isoformat(),
                                                 first.astimezone(cal.tz).date().isoformat())
                for offset in range(math.ceil((cal.session_close(day) - cal.session_open(day)) / width)))
        else:
            anchor = dates.index(spec['decision_anchor'])
    if not closed <= retrieved <= now:
        raise ValueError('Observation has no eligible completed-bar receipt')
    day = len(dates) - 1
    event = _allocation_event(day, anchor, spec['holding_periods'], spec['rebalance_periods'])
    if dates[day] <= spec['development_through']:
        grade = 'development replay'
    else:
        grade = 'unqualified observation' if retrieved < planned_open else 'late observation'
    exposure_mode = spec.get('exposure_mode', 'long_only')
    if exposure_mode not in EXPOSURE_MODES:
        raise ValueError(f'Unsupported frozen exposure_mode {exposure_mode!r}')
    net_exposure_target = float(spec.get('net_exposure_target', 0.0))
    gross_cap = float(spec.get('gross_exposure_cap', spec['gross']))
    effective_gross = min(float(spec['gross']), gross_cap)
    borrow_bps_annual = float(spec.get('borrow_bps_annual', 0.0))
    response = {'allocation_id': contract['allocation_id'], 'panel_digest': fingerprint(panel), 'decision': dates[day],
                'available_at': panel['retrieved_at'], 'modeled_execution_open': planned_open.isoformat(),
                'event': event, 'grade': grade,
                'exposure_mode': exposure_mode,
                'net_exposure_target': net_exposure_target,
                'gross_exposure_cap': gross_cap,
                'borrow_bps_annual': borrow_bps_annual,
                'entry_lag_bars': spec['entry_lag_bars'], 'order_authority': 'none'}
    if event == 'hold':
        return response
    weights = np.zeros(len(names) + 1)
    if event == 'target':
        holding = spec['holding_periods']
        lag = spec['entry_lag_bars']
        cube = _compute_feature_cube(returns, spec['lookback'], tuple(spec['features']),
                                     feature_formulas=formulas, factor_expressions=factor_exprs,
                                     factor_preprocessing=factor_preproc,
                                     panel=panel, benchmark=spec['benchmark'])
        cube = _standardize_features(cube, spec.get('feature_scaling', 'pooled'))
        fold = day - (day - anchor) % spec['refit_periods']
        purge = holding + lag + spec['embargo_periods']
        training = spec['training_periods']
        if day < spec['lookback'] or not np.isfinite(cube[day]).all(axis=1).sum() >= 2:
            raise ValueError('Allocation prefix lacks complete point-in-time signal inputs')
        if fold - purge + 1 - training >= spec['lookback'] and day >= spec['risk_periods']:
            labels = _forward_open_returns(opens, distributions, holding, entry_lag=lag)
            model = _fit_at(fold, cube, labels[:, :-1] - labels[:, -1:], spec['model'], spec['alpha'],
                            training, purge, holding=holding, overlap_adjusted=spec.get('overlap_adjusted', False))
            risk_returns = returns[day - spec['risk_periods']:day, :-1]
        elif development_panel is not None:
            old_dates, old_names, old_opens, _, _, old_dist, _, old_returns, _ = _extract_arrays(
                development_panel, spec['benchmark'])
            if (old_names != names or development_panel['source'] != panel['source']
                    or development_panel.get('interval_minutes') != spec['interval_minutes']
                    or old_dates[0] != spec['start'] or old_dates[-1] != spec['development_through']
                    or dates[0] <= old_dates[-1]):
                raise ValueError('Independent development panel does not bind to the frozen allocation')
            old_anchor = old_dates.index(spec['decision_anchor'])
            old_end = len(old_dates) - lag - 2
            old_fold = old_end - (old_end - old_anchor) % spec['refit_periods']
            if old_fold - purge + 1 - training < spec['lookback']:
                raise ValueError('Independent development fold lacks complete training inputs')
            old_cube = _compute_feature_cube(old_returns, spec['lookback'], tuple(spec['features']),
                                             feature_formulas=formulas, factor_expressions=factor_exprs,
                                             factor_preprocessing=factor_preproc,
                                             panel=development_panel, benchmark=spec['benchmark'])
            old_cube = _standardize_features(old_cube, spec.get('feature_scaling', 'pooled'))
            labels = _forward_open_returns(old_opens, old_dist, holding, entry_lag=lag)
            model = _fit_at(old_fold, old_cube, labels[:, :-1] - labels[:, -1:], spec['model'],
                            spec['alpha'], training, purge, holding=holding, overlap_adjusted=spec.get('overlap_adjusted', False))
            risk_returns = (returns[day - spec['risk_periods']:day, :-1] if day >= spec['risk_periods']
                            else old_returns[-spec['risk_periods']:, :-1])
            response['fit_basis'] = 'independently_replayed_development_fold'
            response['fit_panel_digest'] = fingerprint(development_panel)
        else:
            raise ValueError('Allocation prefix lacks complete point-in-time model warm-up')
        cov = LedoitWolf().fit(risk_returns).covariance_
        weights = _target_weights(spec['model'], model, cube[day], cov, spec['construction'], spec['positions'],
                                  effective_gross, spec['max_weight'], exposure_mode, net_exposure_target,
                                  risk_returns=risk_returns)
    out = {**response, 'target_weights': dict(zip(names, weights[:-1].tolist(), strict=True))}
    if spec.get('turnover_buffer'):
        out['turnover_buffer'] = float(spec['turnover_buffer'])
    if spec.get('min_trade_weight'):
        out['min_trade_weight'] = float(spec['min_trade_weight'])
    return out
