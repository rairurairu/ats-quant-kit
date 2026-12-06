"""Complete Quantitative Experiment and Trial Accounting Ledger.

Retains durable, queryable records of research hypotheses, candidate factors,
strategy families, model variants, hyperparameter trials, data/feature versions,
evaluation intervals, return paths, unsuccessful/abandoned candidates, duplicate
return-path equivalence classes, trial relationships, and research conclusions.

Design invariants:
- Model invocations (LLM calls) are NEVER counted as quantitative experiments.
- Correlated variants are NEVER assumed to be statistically independent trials.
- Duplicate or identical return paths are explicitly detected via canonical path
  digests so CSCV/PBO and DSR cannot be distorted by equivalent parameterizations.
- Statistical selection-bias diagnostics (CSCV/PBO, PSR/DSR, stationary bootstrap)
  reuse `quant_validation` ONLY when their evidential preconditions are satisfied,
  and explicitly abstain with clear reasons otherwise.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from . import quant_validation
from .core import fingerprint
from .locks import broker_strategy_lock
from .us_screen_handoff import publish, read


CONTRACT = 'ats-experiment-ledger-v1'
PATH_ARTIFACT_LIMIT = 4_000_000


def _exp_dir(root: str | Path) -> Path:
    return Path(root) / 'research-proposals' / 'experiments'


def _db_path(root: str | Path) -> Path:
    return _exp_dir(root) / 'ledger.sqlite'


def _paths_dir(root: str | Path) -> Path:
    return _exp_dir(root) / 'paths'


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_file: Path) -> sqlite3.Connection:
    db_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(db_file, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute("""CREATE TABLE IF NOT EXISTS experiments (
        experiment_id TEXT PRIMARY KEY,
        logical_session_id TEXT,
        recorded_at TEXT NOT NULL,
        hypothesis TEXT NOT NULL,
        strategy_family TEXT NOT NULL,
        candidate_factors TEXT NOT NULL,
        model_variant TEXT NOT NULL,
        hyperparameters TEXT NOT NULL,
        panel_id TEXT,
        data_version TEXT,
        feature_versions TEXT,
        selection_criterion TEXT,
        evaluation_start TEXT,
        evaluation_end TEXT,
        evaluation_sessions INTEGER,
        frequency TEXT,
        control_name TEXT,
        return_path_digest TEXT,
        control_path_digest TEXT,
        duplicate_of TEXT,
        metrics TEXT NOT NULL,
        outcome_status TEXT NOT NULL,
        parent_experiment_id TEXT,
        methodological_changes TEXT,
        conclusion TEXT,
        artifact_id TEXT
    )""")
    db.execute("""CREATE INDEX IF NOT EXISTS idx_experiments_family
                  ON experiments(strategy_family, panel_id, evaluation_start, evaluation_end)""")
    db.execute("""CREATE INDEX IF NOT EXISTS idx_experiments_path_digest
                  ON experiments(return_path_digest)""")
    return db


def canonical_return_path_digest(returns: list[float] | np.ndarray) -> str:
    """Canonical digest of a return vector (rounded to 1e-10) to detect equivalent return paths."""
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError('Return path must be a nonempty 1-D sequence of finite floats')
    rounded = [round(float(x), 10) for x in arr]
    return fingerprint(['return-path-v1', rounded])


def _save_return_path(root: Path, path_digest: str, returns: list[float] | np.ndarray) -> str:
    pdir = _paths_dir(root)
    pdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    fpath = pdir / f'{path_digest}.json'
    if not fpath.exists():
        arr = [float(x) for x in returns]
        publish(fpath, {'digest': path_digest, 'length': len(arr), 'returns': arr}, mode=0o600)
    return path_digest


def load_return_path(root: str | Path, path_digest: str) -> list[float] | None:
    fpath = _paths_dir(Path(root)) / f'{path_digest}.json'
    if not fpath.is_file():
        return None
    blob = read(fpath, PATH_ARTIFACT_LIMIT)
    return [float(x) for x in blob.get('returns', [])]


def record_trial(
    root: str | Path,
    *,
    hypothesis: str,
    strategy_family: str,
    model_variant: str,
    outcome_status: str = 'completed',
    candidate_factors: list[str] = (),
    hyperparameters: dict[str, Any] | None = None,
    panel_id: str | None = None,
    data_version: str | None = None,
    feature_versions: dict[str, Any] | None = None,
    selection_criterion: str = 'compound_return',
    evaluation_start: str | None = None,
    evaluation_end: str | None = None,
    evaluation_sessions: int | None = None,
    frequency: str = '1d',
    control_name: str | None = None,
    return_path: list[float] | None = None,
    control_path: list[float] | None = None,
    metrics: dict[str, Any] | None = None,
    parent_experiment_id: str | None = None,
    methodological_changes: str = '',
    conclusion: str = '',
    artifact_id: str | None = None,
    logical_session_id: str | None = None,
) -> dict[str, Any]:
    """Record a single quantitative trial (completed, rejected, failed, or abandoned)."""
    valid_outcomes = {'completed', 'rejected', 'abandoned', 'no_trial', 'failed', 'duplicate_path'}
    if outcome_status not in valid_outcomes:
        raise ValueError(f'Unsupported outcome_status {outcome_status!r}; choose from {sorted(valid_outcomes)}')
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError('hypothesis must be a nonempty string')
    if not isinstance(strategy_family, str) or not strategy_family.strip():
        raise ValueError('strategy_family must be a nonempty string')

    root_path = Path(root)
    db_file = _db_path(root_path)
    path_digest = None
    ctrl_digest = None
    if return_path is not None and len(return_path) > 0:
        path_digest = canonical_return_path_digest(return_path)
        _save_return_path(root_path, path_digest, return_path)
    if control_path is not None and len(control_path) > 0:
        ctrl_digest = canonical_return_path_digest(control_path)
        _save_return_path(root_path, ctrl_digest, control_path)

    hp_clean = dict(hyperparameters or {})
    factors_clean = [str(f) for f in candidate_factors]
    fvers_clean = dict(feature_versions or {})
    metrics_clean = dict(metrics or {})
    now = _now_iso()

    exp_id = fingerprint([
        CONTRACT, strategy_family.strip(), model_variant.strip(), hp_clean,
        factors_clean, panel_id, evaluation_start, evaluation_end, path_digest,
        artifact_id, outcome_status, hypothesis.strip()[:200],
    ])[:32]

    with broker_strategy_lock(_exp_dir(root_path) / 'ledger.lock', timeout=2), closing(_connect(db_file)) as db:
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT * FROM experiments WHERE experiment_id=?', (exp_id,)).fetchone()
        if existing is not None:
            db.commit()
            return _row_to_dict(existing)

        duplicate_of = None
        if path_digest is not None:
            dup = db.execute(
                """SELECT experiment_id FROM experiments
                   WHERE return_path_digest=? AND panel_id IS ?
                     AND evaluation_start IS ? AND evaluation_end IS ?
                   ORDER BY recorded_at ASC LIMIT 1""",
                (path_digest, panel_id, evaluation_start, evaluation_end),
            ).fetchone()
            if dup is not None:
                duplicate_of = dup['experiment_id']

        db.execute(
            """INSERT INTO experiments (
                experiment_id, logical_session_id, recorded_at, hypothesis, strategy_family,
                candidate_factors, model_variant, hyperparameters, panel_id, data_version,
                feature_versions, selection_criterion, evaluation_start, evaluation_end,
                evaluation_sessions, frequency, control_name, return_path_digest,
                control_path_digest, duplicate_of, metrics, outcome_status,
                parent_experiment_id, methodological_changes, conclusion, artifact_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                exp_id, logical_session_id, now, hypothesis.strip()[:600], strategy_family.strip()[:120],
                json.dumps(factors_clean), model_variant.strip()[:120], json.dumps(hp_clean, sort_keys=True),
                panel_id, data_version, json.dumps(fvers_clean, sort_keys=True),
                selection_criterion, evaluation_start, evaluation_end,
                int(evaluation_sessions) if evaluation_sessions is not None else None,
                frequency, control_name, path_digest, ctrl_digest, duplicate_of,
                json.dumps(metrics_clean, sort_keys=True), outcome_status,
                parent_experiment_id, methodological_changes.strip()[:600],
                conclusion.strip()[:600], artifact_id,
            ),
        )
        db.commit()
        row = db.execute('SELECT * FROM experiments WHERE experiment_id=?', (exp_id,)).fetchone()
        return _row_to_dict(row)


def record_quant_experiment(
    root: str | Path,
    report: dict[str, Any],
    *,
    panel_id: str,
    artifact_id: str | None = None,
    hypothesis: str = '',
    strategy_family: str | None = None,
    logical_session_id: str | None = None,
    feature_versions: dict[str, Any] | None = None,
    verdict: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Automatically record every variant trial from a quant_experiment report into the ledger."""
    family = strategy_family or f"{report.get('model', 'quant')}_{report.get('construction', 'portfolio')}_{report.get('exposure_mode', 'long_only')}"
    hyp = hypothesis or f"Purged walk-forward {family} on {len(report.get('features', []))} features"
    control_name = (report.get('family') or {}).get('control', 'equal_weight')
    paths = report.get('aligned_returns') or {}
    control_path = paths.get(control_name)
    ew_ret = ((report.get('summaries') or {}).get('equal_weight') or {}).get('return')
    freq = f"{report['allocation_specification']['interval_minutes']}m" if (report.get('allocation_specification') or {}).get('interval_minutes') else '1d'
    recorded = []
    for variant, hp in (report.get('variants') or {}).items():
        summary_row = (report.get('summaries') or {}).get(variant) or {}
        metrics = {
            k: summary_row[k]
            for k in ('return', 'double_cost_return', 'drawdown', 'sample_annualized_sharpe',
                      'turnover_sum', 'mean_gross_exposure', 'mean_net_exposure',
                      'buffer_binding_rate', 'suppressed_rebalances', 'breakeven_extra_cost_bps_vs_control')
            if k in summary_row
        }
        if ew_ret is not None:
            metrics['equal_weight_return'] = ew_ret
        metrics['family_p_value'] = (report.get('family') or {}).get('family_p_value')
        if isinstance(report.get('causality_verification'), dict):
            metrics['causality_status'] = report['causality_verification'].get('status')
        if isinstance(verdict, dict):
            if verdict.get('failure_codes') is not None:
                metrics['failure_codes'] = list(verdict['failure_codes'])
            if verdict.get('max_abs_rho') is not None:
                metrics['max_abs_rho'] = verdict['max_abs_rho']
            if verdict.get('ew_excess_ir') is not None:
                metrics['ew_excess_ir'] = verdict['ew_excess_ir']
        alloc_spec = report.get('allocation_specification') or {}
        rec = record_trial(
            root,
            hypothesis=hyp,
            strategy_family=family,
            model_variant=variant,
            candidate_factors=list(report.get('features') or []),
            hyperparameters={
                'alpha': hp,
                'holding_sessions': report.get('holding_sessions'),
                'rebalance_every': report.get('rebalance_every'),
                'exposure_mode': report.get('exposure_mode'),
                'construction': report.get('construction'),
                **({'turnover_buffer': alloc_spec['turnover_buffer']} if alloc_spec.get('turnover_buffer') else {}),
                **({'min_trade_weight': alloc_spec['min_trade_weight']} if alloc_spec.get('min_trade_weight') else {}),
            },
            panel_id=panel_id,
            data_version=report.get('panel_digest'),
            feature_versions=feature_versions,
            selection_criterion='compound_return',
            evaluation_start=report.get('first_decision'),
            evaluation_end=report.get('last_exit'),
            evaluation_sessions=len(paths.get(variant, [])) if variant in paths else None,
            frequency=freq,
            control_name=control_name,
            return_path=paths.get(variant),
            control_path=control_path,
            metrics=metrics,
            outcome_status='no_trial' if (report.get('selection') or {}).get('state') == 'NO_TRIAL' else 'completed',
            conclusion=f"engine={report.get('engine')}, selection={(report.get('selection') or {}).get('state', 'NO_TRIAL')}",
            artifact_id=artifact_id,
            logical_session_id=logical_session_id,
        )
        recorded.append(rec)
    return recorded


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    for field in ('candidate_factors', 'hyperparameters', 'feature_versions', 'metrics'):
        if out.get(field) is not None:
            out[field] = json.loads(out[field])
    return out


def list_trials(
    root: str | Path,
    *,
    strategy_family: str | None = None,
    panel_id: str | None = None,
    logical_session_id: str | None = None,
    outcome_status: str | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    db_file = _db_path(root)
    if not db_file.is_file():
        return []
    clauses, params = [], []
    if strategy_family:
        clauses.append('strategy_family=?')
        params.append(strategy_family)
    if panel_id:
        clauses.append('panel_id=?')
        params.append(panel_id)
    if logical_session_id:
        clauses.append('logical_session_id=?')
        params.append(logical_session_id)
    if outcome_status:
        clauses.append('outcome_status=?')
        params.append(outcome_status)
    where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
    with closing(_connect(db_file)) as db:
        rows = db.execute(
            f'SELECT * FROM experiments {where} ORDER BY recorded_at DESC LIMIT ?',
            (*params, int(limit)),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def estimate_effective_trials(matrix: np.ndarray, *, control_path: list[float] | np.ndarray | None = None) -> dict[str, Any]:
    """Estimate effective independent trial count from aligned return paths via eigenvalue participation ratio.

    Let R be the correlation matrix of the K distinct non-constant trial excess return paths
    (over control_path when supplied, preventing shared market beta from collapsing distinct
    cross-sectional alpha trials toward 1).
    The participation ratio N_eff = (sum lambda_i)^2 / sum(lambda_i^2) equals:
    - K when all trials are mutually orthogonal (correlation = 0),
    - 1 when all trials are perfectly collinear (correlation = 1),
    and lies continuously in [1, K] otherwise.
    """
    n_obs, k = matrix.shape
    if k <= 1:
        return {'effective_trials': float(k), 'mean_pairwise_corr': None, 'method': 'single_distinct_path'}

    def _participation(arr: np.ndarray) -> tuple[float, float | None, float | None, str]:
        stds = np.std(arr, axis=0, ddof=1)
        nonconst = stds > 1e-12
        k_nc = int(nonconst.sum())
        if k_nc <= 1:
            return float(max(1, k_nc)), None, None, 'degenerate_constant_paths'
        corr = np.corrcoef(arr[:, nonconst], rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        # Clamp negative correlations to 0 before eigendecomposition so sign-flipped opposite
        # strategies (rho = -1) count as independent trials rather than collapsing N_eff -> 1.
        corr_pos = np.maximum(corr, 0.0)
        eigvals = np.linalg.eigvalsh(corr_pos)
        eigvals = np.maximum(eigvals, 0.0)
        sum_l = float(np.sum(eigvals))
        sum_l2 = float(np.sum(eigvals ** 2))
        n_eff = (sum_l ** 2) / sum_l2 if sum_l2 > 1e-12 else 1.0
        n_eff = max(1.0, min(float(k_nc), float(n_eff)))
        off_diag = corr[~np.eye(k_nc, dtype=bool)]
        return (
            round(n_eff, 4),
            round(float(np.mean(off_diag)), 4) if len(off_diag) else None,
            round(float(np.max(off_diag)), 4) if len(off_diag) else None,
            'correlation_eigenvalue_participation_ratio',
        )

    raw_eff, raw_mean, raw_max, raw_method = _participation(matrix)
    if control_path is not None and len(control_path) == n_obs:
        ctrl = np.asarray(control_path, dtype=float)[:, None]
        if np.std(ctrl) > 1e-12:
            exc_eff, exc_mean, exc_max, exc_method = _participation(matrix - ctrl)
            return {
                'effective_trials': exc_eff,
                'mean_pairwise_corr': exc_mean,
                'max_pairwise_corr': exc_max,
                'method': f'excess_return_{exc_method}',
                'raw_effective_trials': raw_eff,
                'raw_mean_pairwise_corr': raw_mean,
            }
    return {
        'effective_trials': raw_eff,
        'mean_pairwise_corr': raw_mean,
        'max_pairwise_corr': raw_max,
        'method': raw_method,
    }


def analyze_family_trials(
    root: str | Path,
    *,
    strategy_family: str | None = None,
    panel_id: str | None = None,
    experiment_ids: list[str] | None = None,
    cscv_blocks: int | None = 8,
    criterion: str = 'compound_return',
    bootstrap_blocks: tuple[int, ...] = (5, 10),
    bootstrap_replicates: int = 500,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Run honest, aligned selection-bias diagnostics (CSCV/PBO, PSR/DSR, stationary bootstrap).

    Strictly checks return-clock alignment, deduplicates identical return paths,
    estimates effective independent trials from pairwise correlation, and abstains
    explicitly whenever a statistic's preconditions are unmet.
    """
    root_path = Path(root)
    if cscv_blocks is not None:
        try:
            cscv_blocks = int(cscv_blocks)
        except (TypeError, ValueError):
            raise ValueError('cscv_blocks must be an integer') from None
        if cscv_blocks < 2:
            raise ValueError('cscv_blocks must be at least 2')
    if experiment_ids:
        db_file = _db_path(root_path)
        if not db_file.is_file():
            raise ValueError('Experiment ledger is empty')
        with closing(_connect(db_file)) as db:
            placeholders = ','.join('?' for _ in experiment_ids)
            rows = [_row_to_dict(r) for r in db.execute(
                f'SELECT * FROM experiments WHERE experiment_id IN ({placeholders})', tuple(experiment_ids)
            ).fetchall()]
    else:
        rows = list_trials(root_path, strategy_family=strategy_family, panel_id=panel_id, limit=200)

    if not rows:
        return {'status': 'no_trials_found', 'raw_trials': 0, 'distinct_paths': 0}

    with_paths = [r for r in rows if r.get('return_path_digest')]
    if not with_paths:
        return {
            'status': 'abstain_no_return_paths',
            'raw_trials': len(rows),
            'distinct_paths': 0,
            'reason': 'Recorded trials have no aligned return paths saved.',
        }

    # Check strict clock alignment (panel_id, evaluation_start, evaluation_end, evaluation_sessions)
    clocks = {(r['panel_id'], r['evaluation_start'], r['evaluation_end'], r['evaluation_sessions']) for r in with_paths}
    if len(clocks) > 1:
        return {
            'status': 'abstain_unaligned_clocks',
            'raw_trials': len(with_paths),
            'distinct_clocks': len(clocks),
            'reason': 'CSCV/PBO and DSR require trials evaluated on the exact same panel and return clock.',
        }

    # Deduplicate identical return paths while tracking exact raw vs distinct counts
    distinct_paths: dict[str, list[float]] = {}
    digest_to_trials: dict[str, list[str]] = {}
    control_path: list[float] | None = None
    control_name = with_paths[0].get('control_name') or 'control'
    for r in with_paths:
        d = r['return_path_digest']
        digest_to_trials.setdefault(d, []).append(r['experiment_id'])
        if d not in distinct_paths:
            vec = load_return_path(root_path, d)
            if vec is not None:
                distinct_paths[d] = vec
        if control_path is None and r.get('control_path_digest'):
            control_path = load_return_path(root_path, r['control_path_digest'])

    family_names = list(distinct_paths)
    if not family_names:
        return {'status': 'abstain_missing_path_files', 'raw_trials': len(with_paths), 'distinct_paths': 0}

    mat = np.column_stack([distinct_paths[name] for name in family_names])
    n_obs = mat.shape[0]
    eff_info = estimate_effective_trials(mat, control_path=control_path)

    # Identify best distinct path using the declared selection criterion
    compound_returns = {nm: float(np.prod(1.0 + np.asarray(distinct_paths[nm])) - 1.0) for nm in family_names}
    if criterion == 'sharpe':
        ctrl_arr = np.asarray(control_path, dtype=float) if control_path is not None and len(control_path) == n_obs else np.zeros(n_obs)

        def _sharpe_key(nm: str) -> float:
            exc = np.asarray(distinct_paths[nm], dtype=float) - ctrl_arr
            sd = float(np.std(exc, ddof=1)) if len(exc) > 1 else 0.0
            return float(np.mean(exc) / sd) if sd > 1e-12 else float('-inf')

        selected = max(family_names, key=_sharpe_key)
    else:
        selected = max(family_names, key=lambda nm: compound_returns[nm])

    result: dict[str, Any] = {
        'status': 'analyzed',
        'clock': {
            'panel_id': with_paths[0]['panel_id'],
            'evaluation_start': with_paths[0]['evaluation_start'],
            'evaluation_end': with_paths[0]['evaluation_end'],
            'observations': n_obs,
        },
        'raw_trials': len(with_paths),
        'distinct_return_paths': len(family_names),
        'duplicate_path_groups': {d[:12]: ids for d, ids in digest_to_trials.items() if len(ids) > 1},
        'effective_trials': eff_info,
        'selected_path_digest': selected,
        'selected_compound_return': compound_returns[selected],
    }

    # 1. CSCV / PBO (only when >= 2 distinct paths and sufficient observations)
    if cscv_blocks is not None:
        if len(family_names) < 2:
            result['cscv'] = {
                'status': 'abstain_single_distinct_path',
                'distinct_paths': len(family_names),
                'pbo': None,
                'reason': 'CSCV/PBO requires at least 2 distinct return paths.',
            }
        elif n_obs // cscv_blocks < 2:
            result['cscv'] = {
                'status': 'abstain_insufficient_observations',
                'observations': n_obs,
                'blocks': cscv_blocks,
                'pbo': None,
            }
        else:
            result['cscv'] = quant_validation.cscv(distinct_paths, family_names, cscv_blocks, criterion=criterion)

    # 2. PSR / DSR (conditional on benchmark, autocorrelation-adjusted N_obs & effective trial count)
    bench_vec = control_path if control_path is not None and len(control_path) == n_obs else [0.0] * n_obs
    bench_label = control_name if control_path is not None else 'cash'
    paths_with_bench = {**distinct_paths, bench_label: bench_vec}
    if n_obs >= 8:
        eff_n = eff_info['effective_trials'] if len(family_names) >= 2 else None
        sel_excess = np.asarray(distinct_paths[selected], dtype=float) - np.asarray(bench_vec, dtype=float)
        eff_obs = float(n_obs)
        x = sel_excess - float(np.mean(sel_excess))
        gamma0 = float(np.dot(x, x) / n_obs)
        if gamma0 > 1e-18:
            max_lag = min(n_obs // 4, max(1, int(round(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))))
            eta = 1.0 + 2.0 * sum(
                (1.0 - lag / (max_lag + 1.0)) * (float(np.dot(x[lag:], x[:-lag]) / n_obs) / gamma0)
                for lag in range(1, max_lag + 1)
            )
            eff_obs = max(4.0, min(float(n_obs), float(n_obs) / max(1.0, eta)))
        result['sharpe'] = quant_validation.sharpe_evidence(
            paths_with_bench, family_names, selected, bench_label,
            effective_observations=eff_obs,
            effective_trials=eff_n,
        )
    else:
        result['sharpe'] = {'status': 'abstain_insufficient_observations', 'psr': None, 'dsr': None}

    # 3. Stationary bootstrap scenarios against benchmark/cash
    valid_blocks = [b for b in bootstrap_blocks if 2 <= b <= n_obs // 4]
    if valid_blocks and n_obs >= 12:
        result['stationary_scenarios'] = quant_validation.stationary_scenarios(
            paths_with_bench, selected, [bench_label],
            blocks=valid_blocks, replicates=bootstrap_replicates, seed=seed,
        )
    else:
        result['stationary_scenarios'] = {'status': 'abstain_insufficient_observations'}

    return result


def summary_inventory(root: str | Path, *, limit: int = 10) -> dict[str, Any]:
    db_file = _db_path(root)
    if not db_file.is_file():
        return {'total_trials': 0, 'distinct_return_paths': 0, 'by_status': {}, 'recent_trials': []}
    with closing(_connect(db_file)) as db:
        total = int(db.execute('SELECT count(*) FROM experiments').fetchone()[0])
        distinct_paths = int(db.execute(
            'SELECT count(DISTINCT return_path_digest) FROM experiments WHERE return_path_digest IS NOT NULL'
        ).fetchone()[0])
        by_status = {r[0]: int(r[1]) for r in db.execute(
            'SELECT outcome_status, count(*) FROM experiments GROUP BY outcome_status'
        ).fetchall()}
        recent = [_row_to_dict(r) for r in db.execute(
            'SELECT * FROM experiments ORDER BY recorded_at DESC LIMIT ?', (limit,)
        ).fetchall()]
    return {
        'total_trials': total,
        'distinct_return_paths': distinct_paths,
        'by_status': by_status,
        'recent_trials': [
            {
                'experiment_id': r['experiment_id'][:16],
                'strategy_family': r['strategy_family'],
                'model_variant': r['model_variant'],
                'outcome_status': r['outcome_status'],
                'duplicate_of': r['duplicate_of'][:16] if r.get('duplicate_of') else None,
                'net_return': (r.get('metrics') or {}).get('return'),
                'recorded_at': r['recorded_at'],
            }
            for r in recent
        ],
    }


def cumulative_effective_trials(
    root: str | Path | None,
    *,
    panel_id: str | None = None,
    evaluation_start: str | None = None,
    evaluation_end: str | None = None,
    evaluation_sessions: int | None = None,
    strategy_family: str | None = None,
    current_path: list[float] | np.ndarray | None = None,
    control_path: list[float] | np.ndarray | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Compute cumulative correlation-adjusted effective trials (k_eff) and aligned sibling paths from the ledger.

    Combines:
    - Exact eigenvalue participation-ratio k_eff over aligned distinct return paths matching the candidate clock,
    - Cumulative distinct non-duplicate trial count across the ledger so multiple-testing pressure never resets.
    """
    empty: dict[str, Any] = {
        'k_eff': 1.0,
        'raw_trials': 0,
        'distinct_trials': 0,
        'aligned_paths': {},
        'variance_trials': None,
        'method': 'no_ledger',
    }
    if root is None:
        return empty
    root_path = Path(root)
    db_file = _db_path(root_path)
    if not db_file.is_file():
        return empty

    with closing(_connect(db_file)) as db:
        if strategy_family:
            rows = [_row_to_dict(r) for r in db.execute(
                "SELECT * FROM experiments WHERE outcome_status != 'no_trial' AND strategy_family=? ORDER BY recorded_at ASC",
                (strategy_family,),
            ).fetchall()]
        else:
            rows = [_row_to_dict(r) for r in db.execute(
                "SELECT * FROM experiments WHERE outcome_status != 'no_trial' ORDER BY recorded_at ASC",
            ).fetchall()]

    if not rows:
        return empty

    distinct_digests: set[str] = set()
    aligned_paths: dict[str, list[float]] = {}
    recorded_period_sharpes: list[float] = []
    ann_scale = math.sqrt(max(1.0, float(periods_per_year)))
    current_digest = (
        canonical_return_path_digest(current_path)
        if current_path is not None and len(current_path) > 0
        else None
    )

    for r in rows:
        d = r.get('return_path_digest')
        if d:
            distinct_digests.add(d)
        elif not r.get('duplicate_of'):
            distinct_digests.add(r['experiment_id'])
        sr_ann = (r.get('metrics') or {}).get('sample_annualized_sharpe')
        if isinstance(sr_ann, (int, float)) and math.isfinite(sr_ann):
            recorded_period_sharpes.append(float(sr_ann) / ann_scale)

        if (d and d != current_digest and d not in aligned_paths
                and (panel_id is None or r.get('panel_id') == panel_id)
                and (evaluation_start is None or r.get('evaluation_start') == evaluation_start)
                and (evaluation_end is None or r.get('evaluation_end') == evaluation_end)
                and (evaluation_sessions is None or r.get('evaluation_sessions') == evaluation_sessions)):
            vec = load_return_path(root_path, d)
            if vec is not None and (current_path is None or len(vec) == len(current_path)):
                aligned_paths[d] = vec

    aligned_k_eff = 1.0
    var_trials: float | None = None
    method = 'cumulative_distinct_ledger_trials'

    if current_path is not None and aligned_paths:
        cols = [np.asarray(current_path, dtype=float)] + [
            np.asarray(v, dtype=float) for v in aligned_paths.values()
        ]
        mat = np.column_stack(cols)
        eff_info = estimate_effective_trials(mat, control_path=control_path)
        aligned_k_eff = float(eff_info['effective_trials'])
        method = str(eff_info['method'])
        ctrl = (
            np.asarray(control_path, dtype=float)[:, None]
            if control_path is not None and len(control_path) == len(current_path)
            else np.zeros((len(current_path), 1), dtype=float)
        )
        exc = mat - ctrl
        sds = np.std(exc, axis=0, ddof=1)
        valid = sds > 1e-12
        if int(valid.sum()) >= 2:
            srs = np.mean(exc[:, valid], axis=0) / sds[valid]
            var_trials = float(np.var(srs, ddof=1))

    if var_trials is None and len(recorded_period_sharpes) >= 2:
        var_trials = float(np.var(np.asarray(recorded_period_sharpes, dtype=float), ddof=1))

    # Count distinct unaligned trials conservatively alongside aligned correlation-adjusted k_eff.
    aligned_digest_count = len(aligned_paths) + (1 if current_digest and current_digest in distinct_digests else 0)
    unaligned_distinct = max(0, len(distinct_digests) - aligned_digest_count)
    k_eff = max(1.0, aligned_k_eff + float(unaligned_distinct))

    return {
        'k_eff': round(float(k_eff), 4),
        'aligned_k_eff': round(float(aligned_k_eff), 4),
        'raw_trials': len(rows),
        'distinct_trials': len(distinct_digests),
        'aligned_paths': aligned_paths,
        'variance_trials': var_trials,
        'method': method,
    }
