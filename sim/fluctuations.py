"""Sealed, immutable round events; observations never expose the current draw."""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

KINDS = {
    'cost': '成本波动', 'salary': '平均工资波动', 'loan': '最高贷款波动',
    'market_size': '市场大小波动', 'average_price': '市场均价波动',
}


_SUPER_BOT_ROUND = ContextVar("super_bot_fluctuation_round", default=None)


@contextmanager
def super_bot_foresight(round_no):
    """Read this round's locked event in an isolated calculation scope only.

    Never reveal it in SQLite: player/ordinary-Bot requests and concurrent
    threads retain their normal information boundary, including after errors.
    """
    token = _SUPER_BOT_ROUND.set(int(round_no))
    try:
        yield
    finally:
        _SUPER_BOT_ROUND.reset(token)


def knows_current_event(round_no):
    return int(round_no) > 1 and _SUPER_BOT_ROUND.get() == int(round_no)


def with_super_bot_foresight(function):
    @wraps(function)
    def calculate(conn, round_no, *args, **kwargs):
        with super_bot_foresight(round_no):
            return function(conn, round_no, *args, **kwargs)
    return calculate


def create_tables(conn):
    conn.execute('CREATE TABLE IF NOT EXISTS fluctuation_plans(round_no INTEGER PRIMARY KEY CHECK(round_no>=2), kind TEXT NOT NULL, direction INTEGER NOT NULL CHECK(direction IN (-1,0,1)))')
    conn.execute('CREATE TABLE IF NOT EXISTS round_fluctuations(round_no INTEGER PRIMARY KEY CHECK(round_no>=2), kind TEXT NOT NULL, direction INTEGER NOT NULL CHECK(direction IN (-1,0,1)), revealed INTEGER NOT NULL DEFAULT 0)')


def validate_plan(rows):
    if not isinstance(rows, list):
        raise ValueError('波动计划必须是列表。')
    result, seen = [], set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'round_no', 'kind', 'direction'}:
            raise ValueError('波动计划字段无效。')
        r, kind, direction = row['round_no'], row['kind'], row['direction']
        if type(r) is not int or r < 2 or r in seen or not isinstance(kind, str) or kind not in {*KINDS, 'random', 'none'} or type(direction) is not int or direction not in (-1, 0, 1):
            raise ValueError('测试轮和第一轮不能波动；每轮只能指定一种波动及 ±10% 方向。')
        seen.add(r)
        result.append(dict(row))
    return sorted(result, key=lambda row: row['round_no'])


def plans(conn):
    return [dict(row) for row in conn.execute('SELECT round_no,kind,direction FROM fluctuation_plans ORDER BY round_no')]


def save_plans(conn, rows):
    rows = validate_plan(rows)
    proposed = {row['round_no']: row for row in rows}
    existing = {row['round_no']: row for row in plans(conn)}
    locked = {int(row[0]) for row in conn.execute("SELECT round_no FROM rounds WHERE status<>'waiting' OR starts_at IS NOT NULL")}
    locked.update(int(row[0]) for row in conn.execute('SELECT round_no FROM round_fluctuations'))
    if any(proposed.get(r) != existing.get(r) for r in locked):
        raise ValueError('已开始回合的波动已锁定，只能提前修改未来回合。')
    conn.execute('DELETE FROM fluctuation_plans')
    conn.executemany('INSERT INTO fluctuation_plans(round_no,kind,direction) VALUES(:round_no,:kind,:direction)', rows)


def prepare_round(conn, round_no):
    """Draw once in the same transaction that opens the round, never on preview."""
    if round_no <= 1:
        return None
    existing = conn.execute('SELECT * FROM round_fluctuations WHERE round_no=?', (round_no,)).fetchone()
    if existing:
        return dict(existing)
    enabled = conn.execute("SELECT value FROM settings WHERE key='national_fluctuations_enabled'").fetchone()
    plan = conn.execute('SELECT kind,direction FROM fluctuation_plans WHERE round_no=?', (round_no,)).fetchone()
    kind, direction = (plan['kind'], plan['direction']) if plan else ('random' if round_no % 2 == 0 else 'none', 0)
    if not enabled or not int(float(enabled[0])):
        kind = 'none'
    rng = random.SystemRandom()
    if kind == 'random':
        kind = rng.choice(tuple(KINDS))
    direction = (direction or rng.choice((-1, 1))) if kind != 'none' else 0
    conn.execute('INSERT INTO round_fluctuations(round_no,kind,direction) VALUES(?,?,?)', (round_no, kind, direction))
    return dict(conn.execute('SELECT * FROM round_fluctuations WHERE round_no=?', (round_no,)).fetchone())


def factor(conn, kind, round_no, *, actual=False):
    """Past draws carry forward. Only the loan ceiling is observable now."""
    if round_no <= 1 or not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='round_fluctuations'"
    ).fetchone():
        return 1.0
    actual = actual or knows_current_event(round_no)
    rows = conn.execute('SELECT round_no,kind,direction,revealed FROM round_fluctuations WHERE round_no<=? AND kind=? ORDER BY round_no', (round_no, kind))
    return math.prod(1.0 + .1 * int(row['direction']) for row in rows
                     if (row['round_no'] < round_no and row['revealed'])
                     or (row['round_no'] == round_no and (actual or kind == 'loan' or row['revealed'])))


def markets_for_round(conn, round_no, *, actual=False):
    cost = factor(conn, 'cost', round_no, actual=actual)
    size = factor(conn, 'market_size', round_no, actual=actual)
    rows = [dict(row) for row in conn.execute('SELECT * FROM market_config ORDER BY city')]
    for row in rows:
        if cost != 1.0:
            for key in ('component_material', 'product_material', 'component_storage', 'product_storage'):
                row[key] *= cost
        if size != 1.0:
            row['penetration'] *= size
    return rows


def event_report(conn, round_no):
    row = conn.execute('SELECT * FROM round_fluctuations WHERE round_no=?', (round_no,)).fetchone()
    if not row or row['kind'] == 'none':
        return None
    return {'kind': row['kind'], 'label': KINDS[row['kind']], 'direction': row['direction'],
            'multiplier': 1.0 + .1 * row['direction'],
            'cumulative_multiplier': factor(conn, row['kind'], round_no, actual=True)}
