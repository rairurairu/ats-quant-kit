"""Selection diagnostics and statistical promotion gates powered by ml4t-diagnostic."""
from __future__ import annotations

from math import comb, isfinite, sqrt
from typing import Any

import numpy as np

from .validation_policy import DEFAULT_POLICY, VerificationPolicy, detect_placebo


def _matrix(paths, names):
    if not names or len(set(names)) != len(names):
        raise ValueError('Specify distinct aligned paths')
    rows = np.asarray([paths[name] for name in names], dtype=float).T
    if rows.ndim != 2 or len(rows) < 4 or not np.isfinite(rows).all() or (rows <= -1).any():
        raise ValueError('Need at least four finite aligned observations with positive NAV')
    return rows


def _annualized_sharpe(returns: np.ndarray, periods_per_year: float) -> float | None:
    arr = np.asarray(returns, dtype=float)
    if len(arr) < 2 or not np.isfinite(arr).all():
        return None
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return None
    return float(np.mean(arr) / sd * sqrt(float(periods_per_year)))


def cscv(paths, family, blocks, *, criterion):
    """Rank the in-sample winner on complementary contiguous blocks via ml4t-diagnostic."""
    from ml4t.diagnostic.evaluation.stats import compute_pbo
    from ml4t.diagnostic.splitters import CombinatorialCV

    rows = _matrix(paths, family)
    if (type(blocks) is not int or blocks < 4 or blocks % 2 or len(rows) // blocks < 2
            or comb(blocks, blocks // 2) > 20_000):
        raise ValueError('Use an even number of contiguous blocks with adequate rows and feasible enumeration')
    if criterion not in ('compound_return', 'sharpe'):
        raise ValueError('Use the original selection criterion')
    distinct = np.unique(rows, axis=1).shape[1]
    result = {
        'criterion': criterion,
        'declared_trials': len(family),
        'distinct_paths': distinct,
        'blocks': blocks,
        'backend': 'ml4t-diagnostic',
    }
    if distinct < 2:
        return result | {'status': 'uninformative_identical_or_single_path', 'pbo': None}

    # Canonicalize column ordering by series values so exact IS/OOS ties are invariant to declaration order.
    col_order = sorted(range(len(family)), key=lambda i: (tuple(rows[:, i].tolist()), str(family[i])))
    ordered_rows = rows[:, col_order]

    # Equal-sized blocks give both complementary samples identical lengths.
    remainder = len(ordered_rows) % blocks
    trimmed = ordered_rows[remainder:]
    cv = CombinatorialCV(n_groups=blocks, n_test_groups=blocks // 2, label_horizon=0, embargo_size=0)

    def score(subset: np.ndarray) -> np.ndarray:
        if criterion == 'compound_return':
            return np.log1p(subset).sum(axis=0)
        deviation = subset.std(axis=0, ddof=1)
        if (deviation == 0).any():
            raise ValueError('Sharpe criterion is undefined for a constant path in a split')
        return subset.mean(axis=0) / deviation

    is_scores = []
    oos_scores = []
    ties = 0
    for train_idx, test_idx in cv.split(trimmed):
        fit = score(trimmed[train_idx])
        test = score(trimmed[test_idx])
        ties += int(len(np.flatnonzero(fit == fit.max())) > 1)
        is_scores.append(fit)
        oos_scores.append(test)

    is_perf = np.asarray(is_scores, dtype=float)
    oos_perf = np.asarray(oos_scores, dtype=float)
    pbo_res = compute_pbo(is_perf, oos_perf)
    return result | {
        'status': 'retrospective_selection_diagnostic',
        'oldest_rows_omitted': remainder,
        'splits': int(pbo_res.n_combinations),
        'in_sample_ties': ties,
        'pbo': float(pbo_res.pbo),
        'is_best_rank_oos_median': float(pbo_res.is_best_rank_oos_median),
        'is_best_rank_oos_mean': float(pbo_res.is_best_rank_oos_mean),
        'degradation_mean': float(pbo_res.degradation_mean),
        'degradation_std': float(pbo_res.degradation_std),
    }


def sharpe_evidence(paths, family, selected, benchmark, *, effective_observations=None,
                    effective_trials=None, periods_per_year: float = 252.0,
                    allow_cumulative_trials: bool = False):
    """PSR and conditional DSR powered by ml4t-diagnostic."""
    from ml4t.diagnostic.evaluation.stats import (
        compute_return_statistics,
        deflated_sharpe_ratio_from_statistics,
    )

    values = _matrix(paths, [*family, benchmark])
    excess = values[:, :-1] - values[:, -1:]
    n = len(excess) if effective_observations is None else float(effective_observations)
    if not 3 < n <= len(excess):
        raise ValueError('Effective observations must be between 4 and the aligned sample length')
    deviations = excess.std(axis=0, ddof=1)
    if (deviations <= 0).any():
        return {'status': 'undefined_constant_excess', 'dsr': None, 'psr': None, 'backend': 'ml4t-diagnostic'}

    ratios = excess.mean(axis=0) / deviations
    index = list(family).index(selected)
    sample = excess[:, index]
    ratio, skewness, pearson_kurt, rho, _ = compute_return_statistics(sample)
    ex_kurt = float(pearson_kurt - 3.0)
    # When caller already adjusted n via Newey-West effective_observations, pass autocorrelation=0.0
    # to avoid double-penalizing serial correlation; otherwise use ml4t-diagnostic's native AR(1) correction,
    # clamped strictly inside (-1, 1) for degenerate perfectly-alternating series.
    eff_rho = 0.0 if effective_observations is not None else max(-0.9999, min(0.9999, float(rho)))
    n_samples_int = max(4, int(round(n)))
    ppy = max(1, int(round(float(periods_per_year))))

    variance_factor = 1.0 - float(skewness) * float(ratio) + (float(pearson_kurt) - 1.0) * (float(ratio) ** 2) / 4.0
    if variance_factor <= 0:
        return {'status': 'undefined_sharpe_variance', 'dsr': None, 'psr': None, 'backend': 'ml4t-diagnostic'}

    psr_res = deflated_sharpe_ratio_from_statistics(
        observed_sharpe=float(ratio),
        n_samples=n_samples_int,
        n_trials=1,
        variance_trials=0.0,
        benchmark_sharpe=0.0,
        skewness=float(skewness),
        excess_kurtosis=ex_kurt,
        autocorrelation=eff_rho,
        confidence_level=0.95,
        periods_per_year=ppy,
    )

    min_trl = float(psr_res.min_trl) if (psr_res.min_trl is not None and isfinite(psr_res.min_trl) and ratio > 0) else None
    result: dict[str, Any] = {
        'status': 'conditional_on_sampling_and_trial_assumptions',
        'backend': 'ml4t-diagnostic',
        'observations': len(excess),
        'effective_observations': n,
        'period_excess_sharpe': float(ratio),
        'sharpe_ratio_annualized': float(psr_res.sharpe_ratio_annualized),
        'skewness': float(skewness),
        'pearson_kurtosis': float(pearson_kurt),
        'autocorrelation': float(rho),
        'psr': float(psr_res.probability),
        'minimum_observations_psr_95': min_trl,
        'dsr': None,
    }

    if effective_trials is not None:
        max_allowed = float('inf') if allow_cumulative_trials else float(len(family))
        if not np.isfinite(effective_trials) or not 1.0 <= float(effective_trials) <= max_allowed:
            raise ValueError('Effective trial count must be within the declared family size')

    if effective_trials is not None and float(effective_trials) > 1.0 and np.ptp(ratios) > 0.0:
        variance_trials = float(np.var(ratios, ddof=1))
        dsr_res = deflated_sharpe_ratio_from_statistics(
            observed_sharpe=float(ratio),
            n_samples=n_samples_int,
            n_trials=max(len(family), int(np.ceil(float(effective_trials)))),
            variance_trials=variance_trials,
            benchmark_sharpe=0.0,
            skewness=float(skewness),
            excess_kurtosis=ex_kurt,
            autocorrelation=eff_rho,
            confidence_level=0.95,
            periods_per_year=ppy,
            effective_trials=float(effective_trials),
        )
        # Guard negative Gumbel expected-max regime (1 < k_eff < ~1.285): DSR must never exceed PSR.
        if dsr_res.expected_max_sharpe < 0.0:
            hurdle = 0.0
            dsr_prob = float(psr_res.probability)
            z_score = float(psr_res.z_score)
        else:
            hurdle = float(dsr_res.expected_max_sharpe)
            dsr_prob = float(min(psr_res.probability, dsr_res.probability))
            z_score = float(dsr_res.z_score)
        result |= {
            'dsr': dsr_prob,
            'effective_trials': float(effective_trials),
            'deflated_hurdle': hurdle,
            'variance_trials': variance_trials,
            'z_score': z_score,
        }
    else:
        result['dsr_reason'] = 'Requires defensible effective trial count and dispersed trial Sharpes'
    return result


def cpcv_oos_sharpe_and_pbo(
    paths: dict[str, list[float] | np.ndarray],
    family: list[str],
    selected: str,
    *,
    benchmark: str | None = None,
    n_groups: int = 8,
    n_test_groups: int = 2,
    label_horizon: int = 0,
    embargo_size: int = 0,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Run Combinatorial Purged Cross-Validation (CPCV) via ml4t-diagnostic for OOS Sharpe Q25 and PBO."""
    from ml4t.diagnostic.evaluation.stats import compute_pbo
    from ml4t.diagnostic.splitters import CombinatorialCV

    names = list(family)
    if selected not in names:
        names = [selected, *names]
    all_names = [*names, benchmark] if benchmark and benchmark not in names else list(names)
    raw = _matrix(paths, all_names)
    n_obs = len(raw)

    if benchmark is not None:
        bench_idx = all_names.index(benchmark)
        bench_col = raw[:, bench_idx:bench_idx + 1]
    else:
        bench_col = np.zeros((n_obs, 1), dtype=float)

    fam_indices = [all_names.index(nm) for nm in names]
    fam_excess = raw[:, fam_indices] - bench_col
    sel_pos = names.index(selected)

    # Adapt group count safely to sample size while staying >= 4 groups with >= 2 obs per group.
    eff_groups = min(int(n_groups), max(4, n_obs // 4))
    if eff_groups < 4 or n_obs < 12:
        return {
            'status': 'abstain_insufficient_observations',
            'backend': 'ml4t-diagnostic',
            'observations': n_obs,
            'q25_oos_sharpe': None,
            'median_oos_sharpe': None,
            'mean_oos_sharpe': None,
            'pbo': None,
            'splits': 0,
        }
    eff_test_groups = min(max(1, int(n_test_groups)), eff_groups // 2)
    eff_horizon = max(0, min(int(label_horizon), max(0, n_obs // (eff_groups * 2) - 1)))
    eff_embargo = max(0, min(int(embargo_size), max(0, n_obs // (eff_groups * 2) - 1)))

    cv = CombinatorialCV(
        n_groups=eff_groups,
        n_test_groups=eff_test_groups,
        label_horizon=eff_horizon,
        embargo_size=eff_embargo,
    )

    # Canonicalize distinct non-constant columns for order-invariant PBO calculation.
    nonconst_cols = [
        i for i in range(fam_excess.shape[1])
        if float(np.std(fam_excess[:, i], ddof=1)) > 1e-12
    ]
    seen_sigs: set[tuple[float, ...]] = set()
    pbo_cols: list[int] = []
    for i in sorted(nonconst_cols, key=lambda idx: (tuple(np.round(fam_excess[:, idx], 10).tolist()), names[idx])):
        sig = tuple(np.round(fam_excess[:, i], 10).tolist())
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            pbo_cols.append(i)

    oos_sharpes_sel: list[float] = []
    is_perf_rows: list[list[float]] = []
    oos_perf_rows: list[list[float]] = []
    ann = sqrt(float(periods_per_year))

    for train_idx, test_idx in cv.split(fam_excess):
        if len(train_idx) < 3 or len(test_idx) < 3:
            continue
        sel_oos = _annualized_sharpe(fam_excess[test_idx, sel_pos], periods_per_year)
        if sel_oos is not None:
            oos_sharpes_sel.append(sel_oos)

        if len(pbo_cols) >= 2:
            tr_sub = fam_excess[np.ix_(train_idx, pbo_cols)]
            te_sub = fam_excess[np.ix_(test_idx, pbo_cols)]
            tr_sd = np.std(tr_sub, axis=0, ddof=1)
            te_sd = np.std(te_sub, axis=0, ddof=1)
            if np.all(tr_sd > 1e-12) and np.all(te_sd > 1e-12):
                is_perf_rows.append((np.mean(tr_sub, axis=0) / tr_sd * ann).tolist())
                oos_perf_rows.append((np.mean(te_sub, axis=0) / te_sd * ann).tolist())

    if not oos_sharpes_sel:
        return {
            'status': 'abstain_degenerate_splits',
            'backend': 'ml4t-diagnostic',
            'observations': n_obs,
            'n_groups': eff_groups,
            'n_test_groups': eff_test_groups,
            'q25_oos_sharpe': None,
            'median_oos_sharpe': None,
            'mean_oos_sharpe': None,
            'pbo': None,
            'splits': 0,
        }

    pbo_val: float | None = None
    pbo_degradation: float | None = None
    pbo_splits = 0
    if len(pbo_cols) >= 2 and len(is_perf_rows) >= 2:
        pbo_res = compute_pbo(np.asarray(is_perf_rows, dtype=float), np.asarray(oos_perf_rows, dtype=float))
        pbo_val = float(pbo_res.pbo)
        pbo_degradation = float(pbo_res.degradation_mean)
        pbo_splits = int(pbo_res.n_combinations)

    arr = np.asarray(oos_sharpes_sel, dtype=float)
    return {
        'status': 'computed',
        'backend': 'ml4t-diagnostic',
        'observations': n_obs,
        'n_groups': eff_groups,
        'n_test_groups': eff_test_groups,
        'label_horizon': eff_horizon,
        'embargo_size': eff_embargo,
        'splits': len(oos_sharpes_sel),
        'q25_oos_sharpe': float(np.quantile(arr, 0.25)),
        'median_oos_sharpe': float(np.median(arr)),
        'mean_oos_sharpe': float(np.mean(arr)),
        'min_oos_sharpe': float(np.min(arr)),
        'max_oos_sharpe': float(np.max(arr)),
        'pbo': pbo_val,
        'pbo_n_strategies': len(pbo_cols),
        'pbo_splits': pbo_splits,
        'pbo_degradation_mean': pbo_degradation,
    }


def evaluate_promotion_gates(
    spec: dict[str, Any],
    *,
    strategy_returns: list[float] | np.ndarray,
    strategy_stress_returns: list[float] | np.ndarray,
    equal_weight_returns: list[float] | np.ndarray,
    cash_returns: list[float] | np.ndarray,
    drawdown: float,
    turnover: float,
    periods_per_year: float = 252.0,
    market_returns: list[float] | np.ndarray | None = None,
    sibling_paths: dict[str, list[float]] | None = None,
    cumulative_k_eff: float = 1.0,
    trial_sharpe_variance: float | None = None,
    candidate_name: str | None = None,
    policy: VerificationPolicy = DEFAULT_POLICY,
) -> dict[str, Any]:
    """Evaluate all Phase 2 statistical, benchmark-control, placebo, and drawdown gates."""
    from ml4t.diagnostic.evaluation.stats import (
        compute_return_statistics,
        deflated_sharpe_ratio,
        deflated_sharpe_ratio_from_statistics,
    )

    exposure_mode = str(spec.get('exposure_mode', 'long_only'))
    net_target = float(spec.get('net_exposure_target', 0.0))
    strat_net = np.asarray(strategy_returns, dtype=float)
    strat_stress = np.asarray(strategy_stress_returns, dtype=float)
    ew = np.asarray(equal_weight_returns, dtype=float)
    cash = np.asarray(cash_returns, dtype=float)
    n_obs = len(strat_stress)

    # 1. Placebo / control / sign-flip detection
    placebo_flagged, placebo_matches = detect_placebo(spec, candidate_name=candidate_name)

    # 2. Own-universe Equal-Weight excess alpha (double-cost return, Sharpe, and Strat - EW IR)
    stress_ret = float(np.prod(1.0 + strat_stress) - 1.0) if n_obs else 0.0
    ew_ret = float(np.prod(1.0 + ew) - 1.0) if n_obs else 0.0
    cash_ret = float(np.prod(1.0 + cash) - 1.0) if n_obs else 0.0
    stress_sharpe = _annualized_sharpe(strat_stress - cash, periods_per_year)
    ew_sharpe = _annualized_sharpe(ew - cash, periods_per_year)
    ew_excess = strat_stress - ew
    ew_excess_ir = _annualized_sharpe(ew_excess, periods_per_year)

    require_ew = (
        policy.require_ew_excess_for_long_short if exposure_mode == 'long_short'
        else policy.require_ew_excess_for_long_only
    )
    beats_cash = stress_ret > cash_ret
    beats_ew_return = stress_ret > ew_ret
    beats_ew_sharpe = stress_sharpe is not None and (ew_sharpe is None or stress_sharpe > ew_sharpe)
    ew_ir_ok = ew_excess_ir is not None and ew_excess_ir > policy.min_ew_excess_ir
    benchmark_passed = bool(
        turnover > 0.0
        and beats_cash
        and (not require_ew or (beats_ew_return and beats_ew_sharpe and ew_ir_ok))
    )

    # 3. CPCV OOS Q25 Sharpe & PBO via ml4t-diagnostic CombinatorialCV + compute_pbo
    # Evaluate statistical excess over equal_weight for long-only / directional, or cash for market-neutral L/S.
    stat_bench_name = '__cash__' if (exposure_mode == 'long_short' and abs(net_target) < 0.25) else '__ew__'
    cpcv_paths: dict[str, list[float] | np.ndarray] = {
        '__candidate__': strat_stress,
        '__ew__': ew,
        '__cash__': cash,
    }
    if market_returns is not None and len(market_returns) == n_obs:
        cpcv_paths['__market__'] = np.asarray(market_returns, dtype=float)

    aligned_siblings = {
        k: v for k, v in (sibling_paths or {}).items()
        if len(v) == n_obs and k not in cpcv_paths
    }
    if aligned_siblings:
        cpcv_paths.update(aligned_siblings)
        pbo_family = ['__candidate__', *sorted(aligned_siblings)]
        pbo_source = 'aligned_ledger_family'
    else:
        pbo_family = ['__candidate__', '__ew__', '__cash__']
        if '__market__' in cpcv_paths:
            pbo_family.append('__market__')
        pbo_source = 'comparator_cohort'

    holding_p = int(spec.get('holding_periods', 1))
    embargo_p = int(spec.get('embargo_periods', 1))
    # For PBO we evaluate raw/cash-excess Sharpe across the cohort (so __ew__ isn't identically zero when stat_bench == '__ew__').
    cpcv_excess_diag = cpcv_oos_sharpe_and_pbo(
        cpcv_paths,
        ['__candidate__'],
        '__candidate__',
        benchmark=stat_bench_name,
        n_groups=policy.cpcv_n_groups,
        n_test_groups=policy.cpcv_n_test_groups,
        label_horizon=holding_p,
        embargo_size=embargo_p,
        periods_per_year=periods_per_year,
    )
    cpcv_pbo_diag = cpcv_oos_sharpe_and_pbo(
        cpcv_paths,
        pbo_family,
        '__candidate__',
        benchmark='__cash__',
        n_groups=policy.cpcv_n_groups,
        n_test_groups=policy.cpcv_n_test_groups,
        label_horizon=holding_p,
        embargo_size=embargo_p,
        periods_per_year=periods_per_year,
    )
    q25_sharpe = cpcv_excess_diag.get('q25_oos_sharpe')
    pbo_val = cpcv_pbo_diag.get('pbo')
    cpcv_q25_passed = q25_sharpe is not None and q25_sharpe > policy.min_cpcv_q25_sharpe
    pbo_passed = pbo_val is not None and pbo_val <= policy.max_pbo

    # 4. Deflated Sharpe Ratio (DSR >= 0.95 at effective k_eff from experiment_ledger)
    stat_bench = cash if stat_bench_name == '__cash__' else ew
    stat_excess = strat_stress - stat_bench
    k_eff = max(1.0, float(cumulative_k_eff or 1.0))
    ppy = max(1, int(round(float(periods_per_year))))

    dsr_val: float | None = None
    psr_val: float | None = None
    deflated_hurdle = 0.0
    used_var_trials = 0.0
    z_score: float | None = None
    min_trl: float | None = None

    if n_obs >= policy.min_observations and float(np.std(stat_excess, ddof=1)) > 1e-12:
        obs_sr, comp_skew, comp_kurt, comp_rho, _ = compute_return_statistics(stat_excess)
        safe_rho = max(-0.9999, min(0.9999, float(comp_rho)))
        psr_res = deflated_sharpe_ratio(
            stat_excess,
            periods_per_year=ppy,
            confidence_level=policy.min_dsr,
            autocorrelation=safe_rho,
        )
        psr_val = float(psr_res.probability)
        min_trl = float(psr_res.min_trl) if (psr_res.min_trl is not None and isfinite(psr_res.min_trl)) else None

        if k_eff > 1.0:
            # Determine cross-sectional variance of trial Sharpes from aligned siblings or ledger summary stats.
            var_trials = 0.0
            if aligned_siblings:
                cohort_srs = [float(obs_sr)]
                for svec in aligned_siblings.values():
                    sexc = np.asarray(svec, dtype=float) - stat_bench
                    ssd = float(np.std(sexc, ddof=1))
                    if ssd > 1e-12:
                        cohort_srs.append(float(np.mean(sexc) / ssd))
                if len(cohort_srs) >= 2:
                    var_trials = float(np.var(cohort_srs, ddof=1))
            if var_trials <= 0.0 and trial_sharpe_variance is not None and isfinite(trial_sharpe_variance) and trial_sharpe_variance > 0.0:
                var_trials = float(trial_sharpe_variance)
            if var_trials <= 0.0:
                # Conservative default variance when cumulative k_eff > 1 lacks cross-sectional trial dispersion.
                var_trials = max(1e-6, 0.25 / float(ppy))
            used_var_trials = var_trials
            dsr_res = deflated_sharpe_ratio_from_statistics(
                observed_sharpe=float(obs_sr),
                n_samples=n_obs,
                n_trials=max(2, int(np.ceil(k_eff))),
                variance_trials=var_trials,
                benchmark_sharpe=0.0,
                skewness=float(comp_skew),
                excess_kurtosis=float(comp_kurt - 3.0),
                autocorrelation=safe_rho,
                confidence_level=policy.min_dsr,
                periods_per_year=ppy,
                effective_trials=k_eff,
            )
            if dsr_res.expected_max_sharpe < 0.0:
                deflated_hurdle = 0.0
                dsr_val = psr_val
                z_score = float(psr_res.z_score)
            else:
                deflated_hurdle = float(dsr_res.expected_max_sharpe)
                dsr_val = float(min(psr_val, dsr_res.probability))
                z_score = float(dsr_res.z_score)
        else:
            dsr_val = psr_val
            z_score = float(psr_res.z_score)

    dsr_passed = dsr_val is not None and dsr_val >= policy.min_dsr

    # 5. Risk / Drawdown ceiling
    dd_ceiling = policy.max_drawdown_for(exposure_mode)
    dd_passed = isfinite(float(drawdown)) and float(drawdown) <= dd_ceiling

    stats_and_risk_passed = bool(
        n_obs >= policy.min_observations
        and benchmark_passed
        and cpcv_q25_passed
        and pbo_passed
        and dsr_passed
        and dd_passed
    )
    calibration_warning = bool(placebo_flagged and stats_and_risk_passed)

    reasons: list[str] = []
    if placebo_flagged:
        reasons.append('placebo_control_or_signflip_rejected')
    if calibration_warning:
        reasons.append('placebo_calibration_warning')
    if n_obs < policy.min_observations:
        reasons.append(f'insufficient_observations:{n_obs}<{policy.min_observations}')
    if turnover <= 0.0:
        reasons.append('zero_turnover')
    if not beats_cash:
        reasons.append('stress_return_below_cash')
    if require_ew and not beats_ew_return:
        reasons.append('stress_return_below_equal_weight')
    if require_ew and not beats_ew_sharpe:
        reasons.append('stress_sharpe_below_equal_weight')
    if require_ew and not ew_ir_ok:
        reasons.append('ew_excess_ir_nonpositive')
    if not cpcv_q25_passed:
        reasons.append('cpcv_q25_oos_sharpe_failed')
    if not pbo_passed:
        reasons.append('pbo_ceiling_exceeded')
    if not dsr_passed:
        reasons.append('dsr_threshold_unmet')
    if not dd_passed:
        reasons.append('max_drawdown_exceeded')

    return {
        'passed': bool(stats_and_risk_passed and not placebo_flagged),
        'reasons': reasons,
        'backend': 'ml4t-diagnostic',
        'placebo': {
            'flagged': placebo_flagged,
            'matches': placebo_matches,
            'calibration_warning': calibration_warning,
        },
        'benchmark_control': {
            'passed': benchmark_passed,
            'require_ew_excess': require_ew,
            'stress_return': stress_ret,
            'equal_weight_return': ew_ret,
            'cash_return': cash_ret,
            'stress_sharpe': stress_sharpe,
            'equal_weight_sharpe': ew_sharpe,
            'ew_excess_ir': ew_excess_ir,
            'beats_cash': beats_cash,
            'beats_ew_return': beats_ew_return,
            'beats_ew_sharpe': beats_ew_sharpe,
            'ew_excess_ir_positive': ew_ir_ok,
        },
        'cpcv': {
            'q25_oos_sharpe': q25_sharpe,
            'median_oos_sharpe': cpcv_excess_diag.get('median_oos_sharpe'),
            'mean_oos_sharpe': cpcv_excess_diag.get('mean_oos_sharpe'),
            'splits': cpcv_excess_diag.get('splits', 0),
            'n_groups': cpcv_excess_diag.get('n_groups'),
            'n_test_groups': cpcv_excess_diag.get('n_test_groups'),
            'pbo': pbo_val,
            'pbo_source': pbo_source,
            'pbo_n_strategies': cpcv_pbo_diag.get('pbo_n_strategies', 0),
            'q25_passed': cpcv_q25_passed,
            'pbo_passed': pbo_passed,
            'benchmark': stat_bench_name,
        },
        'dsr': {
            'passed': dsr_passed,
            'dsr': dsr_val,
            'psr': psr_val,
            'k_eff': k_eff,
            'variance_trials': used_var_trials,
            'deflated_hurdle': deflated_hurdle,
            'z_score': z_score,
            'min_trl': min_trl,
            'threshold': policy.min_dsr,
        },
        'risk': {
            'passed': dd_passed,
            'drawdown': float(drawdown),
            'max_drawdown_ceiling': dd_ceiling,
            'exposure_mode': exposure_mode,
        },
    }


def stationary_scenarios(paths, selected, benchmarks, *, blocks, replicates, seed):
    """Resample aligned returns jointly. Results describe the observed historical regime mix."""
    from arch.bootstrap import StationaryBootstrap

    values = _matrix(paths, [selected, *benchmarks])
    if type(replicates) is not int or not 100 <= replicates <= 50_000:
        raise ValueError('Use 100 to 50,000 replicates per block length')
    if (not blocks or len(set(blocks)) != len(blocks)
            or any(type(block) is not int or not 2 <= block <= len(values) // 4 for block in blocks)):
        raise ValueError('Require distinct block lengths and at least four expected blocks')
    results = {}
    log_values = np.log1p(values)
    for block in blocks:
        terminal = np.empty((replicates, values.shape[1]))
        drawdowns = np.empty(replicates)
        bootstrap = StationaryBootstrap(block, log_values, seed=seed)
        for i, ((sample,), _) in enumerate(bootstrap.bootstrap(replicates)):
            nav = np.r_[0, sample[:, 0].cumsum()]
            drawdowns[i] = -np.expm1((nav - np.maximum.accumulate(nav)).min())
            terminal[i] = np.expm1(sample.sum(axis=0))
        results[str(block)] = {
            'net_return_p05_p50_p95': np.quantile(terminal[:, 0], [.05, .5, .95]).tolist(),
            'drawdown_p05_p50_p95': np.quantile(drawdowns, [.05, .5, .95]).tolist(),
            'negative_return_frequency': float(np.mean(terminal[:, 0] < 0)),
            'underperformance_frequency': {name: float(np.mean(terminal[:, 0] < terminal[:, i]))
                                           for i, name in enumerate(benchmarks, 1)},
        }
    return {'status': 'historical_resampling_scenarios', 'observations': len(values),
            'replicates_per_block': replicates, 'seed': seed, 'blocks': results}


def experiment_diagnostics(report, settings):
    """Optional diagnostics for this declared family using ATS's compound-return ranking."""
    if not isinstance(settings, dict) or settings.keys() - {'cscv_blocks', 'scenarios', 'sharpe'}:
        raise ValueError('Specify cscv_blocks, scenarios or sharpe diagnostics for this family')
    family = list(report['variants'])
    paths = report['aligned_returns']
    selected = max(family, key=lambda name: report['summaries'][name]['return'])
    result = {'selected': selected, 'family': family, 'grade': 'retrospective declared-family diagnostics'}
    if 'cscv_blocks' in settings:
        result['cscv'] = cscv(paths, family, settings['cscv_blocks'], criterion='compound_return')
    if 'scenarios' in settings:
        result['scenarios'] = stationary_scenarios(paths, selected, **settings['scenarios'])
    if 'sharpe' in settings:
        result['sharpe'] = sharpe_evidence(paths, family, selected, **settings['sharpe'])
    return result
