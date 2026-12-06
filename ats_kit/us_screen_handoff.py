"""Bounded data exchanged between the US screen, Research and Paper."""
import json
import math
import os
import re
import stat
import tempfile
from datetime import date
from pathlib import Path


SYMBOL = re.compile(r'[A-Z][A-Z0-9.-]{0,14}')
MAX_SYMBOLS = 100
LEGACY_SCREEN_WINDOW = ('2026-11-16', '2026-12-17')
SCREEN_CONTROLS = ('benchmark', 'max_positions', 'rank_lookback', 'liquidity_days',
                   'min_dollar_volume', 'max_sector')


def screen_controls(screen):
    return {key: screen['plan'].get(key) for key in SCREEN_CONTROLS}


def read(path, limit):
    # The Research outbox is untrusted, including its file types. Never follow
    # a symlink, wait on a FIFO or consume an unbounded document.
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError('invalid handoff file')
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('handoff exceeds size limit')
    return json.loads(raw, parse_constant=lambda value: None)


def publish(path, data, mode=0o640):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            if os.name == 'posix':
                os.fchmod(stream.fileno(), mode)
            stream.write(json.dumps(data, allow_nan=False, separators=(',', ':')).encode() + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def suggestions(directory, session, phase, symbols=None):
    if date.fromisoformat(session).isoformat() != session or phase not in ('daily', 'intraday', 'held'):
        raise ValueError('invalid suggestions address')
    path = directory / f'{session}-{phase}.json'
    if symbols is not None:
        valid = sorted({s for s in symbols if isinstance(s, str) and SYMBOL.fullmatch(s)})
        publish(path, {'session': session, 'symbols': valid[:MAX_SYMBOLS]})
        return
    try:
        data = read(path, 4096)
        if (not isinstance(data, dict) or set(data) != {'session', 'symbols'} or data['session'] != session
                or not isinstance(data['symbols'], list) or len(data['symbols']) > MAX_SYMBOLS
                or any(not isinstance(s, str) or not SYMBOL.fullmatch(s) for s in data['symbols'])):
            raise ValueError('invalid suggestions')
        return set(data['symbols'])
    except (OSError, ValueError, RecursionError):
        return set()


def shortlist(report):
    session = report['session']
    symbols = report['selected']
    capacity = report['plan']['max_positions']
    if (date.fromisoformat(session).isoformat() != session or not isinstance(symbols, list)
            or type(capacity) is not int or not 1 <= capacity <= MAX_SYMBOLS or len(symbols) > capacity
            or any(not isinstance(s, str) or not SYMBOL.fullmatch(s) for s in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError('invalid screened shortlist')
    prices = {symbol: report['metrics'][symbol]['close'] for symbol in symbols}
    if any(type(price) not in (float, int) or not math.isfinite(price) or price <= 0 for price in prices.values()):
        raise ValueError('invalid screened prices')
    if not isinstance(report['created_at'], str) or len(report['created_at']) > 40:
        raise ValueError('invalid screen timestamp')
    return {'session': session, 'created_at': report['created_at'], 'selected': symbols,
            'plan': {'max_positions': capacity}, 'metrics': {s: {'close': prices[s]} for s in symbols}}


def lifecycle_screen(report):
    """Publish the deterministic Screen's bounded policy inputs for held as well as ranked names."""
    entry = shortlist(report)
    if report.get('price_history_reconstructed'):
        raise ValueError('Paper lifecycle needs a contemporaneous Screen')
    metrics = {}
    if len(report['metrics']) > 5000:
        raise ValueError('Paper policy inputs exceed the Screen projection budget')
    for symbol, row in report['metrics'].items():
        if not SYMBOL.fullmatch(symbol):
            raise ValueError('invalid lifecycle Screen symbol')
        values = {key: row[key] for key in ('close', 'return', 'daily_return', 'mean_dollar_volume')
                  if type(row.get(key)) in (int, float) and math.isfinite(row[key])}
        if values.get('close', 0) > 0:
            metrics[symbol] = values
    return entry | {'plan': screen_controls(report), 'metrics': metrics}


def lifecycle_evidence(report):
    """Carry Screen-owned corporate-action coverage into the Paper shadow replay."""
    screen = lifecycle_screen(report)
    return screen | {'corporate_actions_start': report['corporate_actions_start'],
                     'corporate_actions': {s: report['corporate_actions'][s] for s in screen['metrics']
                                           if s in report['corporate_actions']}}


PAPER_ACCOUNT_FIELDS = ('cash', 'equity', 'last_equity', 'long_market_value')
PAPER_ORDER_FIELDS = ('ledger_status', 'status', 'side', 'qty', 'filled_qty', 'filled_avg_price', 'filled_at', 'limit_price')
PAPER_STATUSES = frozenset(('completed', 'no_signal', 'reconciliation_required', 'order_failed', 'broker_unavailable'))


def paper_review(report, session):
    """Project broker provenance and performance fields without IDs or provider errors."""
    if (not isinstance(report, dict) or report.get('mode') != 'alpaca_paper'
            or report.get('session') != session or report.get('phase') != 'review'
            or report.get('status') not in PAPER_STATUSES or not isinstance(report.get('decisions'), list)
            or len(report['decisions']) > MAX_SYMBOLS):
        raise ValueError('invalid Paper review')

    def project(data, fields):
        if not isinstance(data, dict):
            raise ValueError('invalid Paper review fields')
        return {k: data[k] for k in fields if k in data and (
            data[k] is None or isinstance(data[k], str) and len(data[k]) <= 64)}

    decisions = []
    for row in report['decisions']:
        if not isinstance(row, dict) or not isinstance(row.get('symbol'), str) or not SYMBOL.fullmatch(row['symbol']):
            raise ValueError('invalid Paper review symbol')
        decision = project(row, ('symbol', 'status'))
        if 'order' in row:
            decision['order'] = project(row['order'], PAPER_ORDER_FIELDS)
        decisions.append(decision)
    return {'mode': 'alpaca_paper', 'phase': 'review', 'session': session, 'status': report['status'],
            'decisions': decisions, 'account': project(report.get('account', {}), PAPER_ACCOUNT_FIELDS)}
