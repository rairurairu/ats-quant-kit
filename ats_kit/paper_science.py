"""Append-only, optional confirmatory tests on isolated frozen-recipe Shadow paths."""
from contextlib import closing
import json
import math
import sqlite3

from .core import fingerprint
from ._helpers import instant


METHOD = 'predictable-relative-wealth-weighted-ville-v3'
REGISTRY = 'scientific-validation.db'
ALPHA = 0.05
CAP = 0.10
MAX_BET = 0.99
SYMMETRY_MAX_LAMBDA = 20.0


def open_registry(directory):
    conn = sqlite3.connect(directory / REGISTRY)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.executescript('''
            CREATE TABLE IF NOT EXISTS enrollments (
                ordinal INTEGER PRIMARY KEY AUTOINCREMENT, version TEXT UNIQUE NOT NULL,
                recipe TEXT NOT NULL, protocol TEXT NOT NULL, enrolled TEXT NOT NULL,
                first_slot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS observations (
                version TEXT NOT NULL REFERENCES enrollments(version), slot TEXT NOT NULL,
                event TEXT NOT NULL, PRIMARY KEY (version, slot)
            );
            CREATE TRIGGER IF NOT EXISTS enrollment_no_update BEFORE UPDATE ON enrollments
                BEGIN SELECT RAISE(ABORT, 'append-only enrollment'); END;
            CREATE TRIGGER IF NOT EXISTS enrollment_no_delete BEFORE DELETE ON enrollments
                BEGIN SELECT RAISE(ABORT, 'append-only enrollment'); END;
            CREATE TRIGGER IF NOT EXISTS observation_no_update BEFORE UPDATE ON observations
                BEGIN SELECT RAISE(ABORT, 'append-only observation'); END;
            CREATE TRIGGER IF NOT EXISTS observation_no_delete BEFORE DELETE ON observations
                BEGIN SELECT RAISE(ABORT, 'append-only observation'); END;
        ''')
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def protocol(recipe, scope):
    spec = recipe['specification']
    controls = ('quote_feed', 'max_quote_age_seconds', 'max_spread_bps', 'max_exit_spread_bps',
                'displayed_size_bps', 'screen_controls')
    return {'method': METHOD, 'alpha': ALPHA, 'cap': CAP, 'max_bet': MAX_BET, 'weight': '1/(k*(k+1))',
            'recipe': recipe, 'observation_controls': {key: scope[key] for key in controls if key in scope},
            'price_source': scope['quote_feed'], 'source': 'isolated_shadow',
            'benchmark': spec['benchmark'], 'benchmark_exposure': spec['gross'],
            'benchmark_rule': 'constant exposure at sampled midpoint plus declared cash accrual',
            'execution': 'integer share long-only quote-side simulation with frozen fees and impact',
            'null': 'conditional mean of each relative-wealth increment is nonpositive',
            'missing': 'charge the lower support bound if a staked return is missing, then restart marks with zero stake',
            'diagnostic': 'self-normalized log-relative returns under conditional symmetry; descriptive on observed pairs',
            'implementation': 'verified-quote-side-shadow-v3'}


def enroll(directory, recipe, verification, scope, calendar, now, *, restart=False):
    if not verification.get('development') or instant(verification['verified_at']) >= now:
        raise ValueError('Scientific enrollment requires a prior independent replay')
    day = calendar.date_to_session(now.astimezone(calendar.tz).date(), direction='next')
    if calendar.session_open(day) <= now:
        day = calendar.next_session(day)
    first = calendar.session_open(day).isoformat()
    frozen = protocol(recipe, scope)
    serialized = json.dumps(frozen, sort_keys=True)
    with closing(open_registry(directory)) as conn, conn:
        latest = conn.execute('''
            SELECT version, (SELECT event FROM observations WHERE version=enrollments.version
                             ORDER BY slot DESC LIMIT 1) AS event
            FROM enrollments WHERE recipe=? AND protocol=? ORDER BY ordinal DESC LIMIT 1
        ''', (recipe['allocation_id'], serialized)).fetchone()
        if latest and not (restart and json.loads(latest['event'] or '{}').get('status') == 'stopped'):
            return latest['version']
        if restart and not latest:
            raise ValueError('Restart requires a stopped trial with this protocol')
        # A new trial spends fresh lifetime weight and starts at a new clock.
        version = fingerprint([frozen, latest['version']]) if latest else fingerprint(frozen)
        conn.execute('INSERT INTO enrollments(version,recipe,protocol,enrolled,first_slot) VALUES(?,?,?,?,?)',
                     (version, recipe['allocation_id'], serialized, now.isoformat(), first))
    return version


def relative_score(strategy_growth, control_growth):
    if not (math.isfinite(strategy_growth) and math.isfinite(control_growth)
            and strategy_growth >= 0 and control_growth > 0):
        raise ValueError('Scientific return needs nonnegative strategy wealth and positive comparator wealth')
    return min(strategy_growth / control_growth - 1, CAP)


def _bet_step(stats, score):
    # Empirical Kelly approximation using previous capped scores only. The
    # support lower bound gives a nonnegative factor under any conditional null.
    n, total, squares, log_e = stats
    stake = min(MAX_BET, max(0., total / squares)) if squares else 0.
    return [n + 1, total + score, squares + score ** 2, log_e + math.log1p(stake * score)]


def benchmark_mark(benchmark, tick, screen, prior):
    mark = (float(tick['bid']) + float(tick['ask'])) / 2
    if not math.isfinite(mark) or mark <= 0 or benchmark not in screen['corporate_actions']:
        raise ValueError('Unverified benchmark quote or corporate actions')
    if prior is None:
        return mark, 1.
    if screen['corporate_actions_start'] > prior['action_through']:
        raise ValueError('Incomplete benchmark corporate actions')
    cash = 0.
    split_mult = 1.
    for action in screen['corporate_actions'][benchmark]:
        if prior['action_through'] < action['date'] <= screen['session']:
            if action['kind'] == 'Dividends':
                cash += float(action['value'])
            elif action['kind'] == 'Stock Splits':
                ratio = float(action['value'])
                if not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError('Invalid benchmark split ratio')
                split_mult *= ratio
            else:
                raise ValueError('Unsupported benchmark corporate action')
    return mark, (mark * split_mult + cash) / prior['benchmark_mark']


def _symmetry_step(stats, strategy_growth, control_growth):
    """Exact de la Pena (1999) conditional-symmetry self-normalized e-process diagnostic.

    Under conditional symmetry of relative return X around 0 (no variance bound required),
    E[exp(lam * X - 0.5 * lam^2 * X^2) | F_{t-1}] <= 1 holds identically for any predictable lam.
    Reported as a faster-converging secondary diagnostic; formal Ville certification stays on `log_e`.
    """
    n, s1, s2, log_e = stats
    x = math.log(strategy_growth) - math.log(control_growth)
    if n >= 2:
        mean_prev = s1 / n
        var_prev = max((s2 - n * mean_prev * mean_prev) / max(1, n - 1), 1e-6)
        lam = max(0.0, min(SYMMETRY_MAX_LAMBDA, mean_prev / var_prev))
    else:
        lam = 0.0
    inc = lam * x - 0.5 * (lam * x) ** 2
    return [n + 1, s1 + x, s2 + x * x, log_e + inc]


def observe(conn, identity, recipe, verification, scope, slot, previous_slot, screen, decision, quotes, shadow_step):
    """Record verified pairs and conservative contributions for missing staked observations."""
    for row in conn.execute('SELECT * FROM enrollments WHERE recipe=?', (identity,)).fetchall():
        stamp = slot.isoformat()
        if stamp < row['first_slot'] or slot <= instant(row['enrolled']):
            continue
        last = conn.execute('SELECT slot,event FROM observations WHERE version=? ORDER BY slot DESC LIMIT 1',
                            (row['version'],)).fetchone()
        prior = json.loads(last['event']) if last else {}
        if last and (last['slot'] >= stamp or prior['status'] != 'collecting'):
            continue
        frozen = json.loads(row['protocol'])
        if protocol(recipe, scope) != frozen:
            event = {'status': 'stopped', 'reason': 'protocol_changed'}
        else:
            event = _observe_slot(prior, last, slot, previous_slot, screen, decision, quotes, shadow_step,
                                  recipe['specification'], verification, row['ordinal'])
        with conn:
            conn.execute('INSERT INTO observations VALUES (?,?,?)',
                         (row['version'], stamp, json.dumps(event, allow_nan=False)))


def _observe_slot(prior, last, slot, previous_slot, screen, decision, quotes, shadow_step, spec, verification, ordinal):
    zeros = [[0, 0., 0., 0.], [0, 0., 0., 0.]]
    stats = prior.get('bet_stats', zeros)
    symmetry = prior.get('symmetry_stats', zeros)
    count = prior.get('observation_count', 0)
    missing = prior.get('missing_observations', 0)
    baseline = bool(prior.get('fresh_baseline'))
    consecutive = bool(last and last['slot'] == previous_slot.isoformat())
    if baseline and not consecutive:
        stats = [_bet_step(st, -1.) for st in stats]
        missing += 1
    baseline = baseline and consecutive
    event = {'status': 'collecting', 'fresh_baseline': False, 'observation_count': count,
             'missing_observations': missing, 'symmetry_stats': symmetry,
             'symmetry_log_e': [st[3] for st in symmetry]}
    if prior.get('shadow'):
        event['shadow'] = prior['shadow']
    try:
        costs = spec['execution_costs']
        rate = costs['cash_rate_annual_bps'] / (10000 * verification['development']['periods_per_year'])
        prior_shadow = prior['shadow'] | {'returns': []} if prior.get('shadow') else {}
        shadow = shadow_step(prior_shadow, decision, quotes, screen, slot.date().isoformat(),
                             (costs['fee_bps'] + costs['impact_bps']) / 10000, spec['holding_periods'],
                             slot=slot, previous_slot=previous_slot, cash_rate=rate)
        mark, underlying = benchmark_mark(spec['benchmark'], quotes[spec['benchmark']], screen,
                                          prior if baseline else None)
        if not shadow or shadow['nav'] <= 0:
            raise ValueError('Invalid Shadow wealth')
        for field in ('returns', 'observation_dates', 'sequential'):
            shadow.pop(field, None)
        event.update(shadow=shadow, benchmark_mark=mark, action_through=screen['session'],
                     fresh_baseline=True, decision_digest=fingerprint(decision), screen_digest=fingerprint(screen),
                     quotes=quotes)
        if baseline:
            growth = shadow['nav'] / prior['shadow']['nav']
            cash_growth = 1 + rate
            controls = cash_growth, spec['gross'] * underlying + (1 - spec['gross']) * cash_growth
            scores = [relative_score(growth, control) for control in controls]
            stats = [_bet_step(st, score) for st, score in zip(stats, scores, strict=True)]
            symmetry = [_symmetry_step(st, growth, control) for st, control in zip(symmetry, controls, strict=True)]
            event.update(observation_count=count + 1, symmetry_stats=symmetry,
                         symmetry_log_e=[st[3] for st in symmetry])
    except (ValueError, KeyError, ArithmeticError):
        if baseline:
            stats = [_bet_step(st, -1.) for st in stats]
        event.update(fresh_baseline=False, missing_observations=missing + 1, reason='observation_input_unverified')
    event.update(bet_stats=stats, log_e=[st[3] for st in stats])
    if min(event['log_e']) >= math.log(ordinal * (ordinal + 1) / ALPHA):
        event['status'] = 'conditional_nulls_rejected'
    return event


def _latest(directory, *, limit=-1):
    path = directory / REGISTRY
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        return conn.execute('''
                   SELECT ordinal, version, recipe, enrolled, first_slot,
                     (SELECT event FROM observations WHERE version=enrollments.version ORDER BY slot DESC LIMIT 1)
                   FROM enrollments ORDER BY ordinal DESC LIMIT ?''', (limit,)).fetchall()


def active_recipes(directory):
    return {row[2] for row in _latest(directory) if row[-1] is None or json.loads(row[-1])['status'] == 'collecting'}


def summary(directory):
    return [{'version': version, 'recipe': recipe, 'enrolled_at': enrolled, 'first_slot': first,
                 'ordinal': ordinal, **{key: value for key, value in
                 json.loads(event or '{"status":"enrolled"}').items()
                 if key in ('status', 'reason', 'observation_count', 'missing_observations', 'log_e', 'symmetry_log_e')}}
            for ordinal, version, recipe, enrolled, first, event in _latest(directory, limit=100)]
