import json
from pathlib import Path

import pytest

from sim import db
from sim.engine import ma_threshold_for_round, preview_round_operations, settle_round


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', tmp_path / 'ma.db')
    db.init_db()
    with db.connect() as conn:
        yield conn


def test_extremes_are_not_city_population_or_city_count_weighted():
    rows = [dict(city=str(i), worker_initial_salary=w, engineer_initial_salary=e)
            for i, (w, e) in enumerate(((2000, 6000), (3000, 6000), (4000, 8001)))]
    assert db.salary_ma_large_threshold(rows) == pytest.approx(1000.05)
    assert db.salary_ma_large_threshold(rows[:1]) == 800
    assert db.salary_ma_large_threshold(rows, {'0': 1000}, {'2': 9001}) == pytest.approx(1000.05)


def test_bundled_defaults_and_manual_legacy_import(database):
    for path in Path(db.__file__).with_name('kds_presets').glob('*.json'):
        payload = db._validate_kds_snapshot(json.loads(path.read_text()))
        assert payload['settings']['cpi_ma_threshold_auto'] == 1
        assert payload['settings']['cpi_ma_large_threshold'] == db.salary_ma_large_threshold(payload['markets'])
    legacy = db.kds_snapshot(database)
    legacy['settings'].pop('cpi_ma_threshold_auto')
    legacy['settings']['cpi_ma_large_threshold'] = 1777.25
    checked = db._validate_kds_snapshot(legacy)
    assert checked['settings']['cpi_ma_threshold_auto'] == 0
    assert checked['settings']['cpi_ma_large_threshold'] == 1777.25
    assert 'cpi_ma_threshold_auto' not in legacy['settings']


def test_city_edits_and_fixed_manual_override(database):
    database.execute('UPDATE market_config SET worker_initial_salary=2000,engineer_initial_salary=6000')
    db.sync_auto_ma_threshold(database)
    assert db.get_setting(database, 'cpi_ma_large_threshold') == 800
    db.set_setting(database, 'cpi_ma_threshold_auto', 0)
    db.set_setting(database, 'cpi_ma_large_threshold', 1555.25)
    database.execute('UPDATE market_config SET worker_initial_salary=5000')
    db.sync_auto_ma_threshold(database)
    assert ma_threshold_for_round(database, 2) == 1555.25


def test_current_report_avg_drives_actual_settlement_and_exact_forecast(database):
    from sim.bots import _forecast_submitted_market
    conn = database
    conn.execute('DELETE FROM companies')
    conn.execute("DELETE FROM market_config WHERE city NOT IN ('广州','深圳')")
    for city, worker, engineer in [('广州', 2000, 6000), ('深圳', 4000, 8000)]:
        conn.execute('UPDATE market_config SET worker_initial_salary=?,engineer_initial_salary=? WHERE city=?', (worker, engineer, city))
        cid = conn.execute('INSERT INTO companies(code,name,password_hash,home_city,cash,product_inventory,created_at) VALUES(?,?,?,?,100000000,1000,?)',
                           (city, city, 'unused', city, db.now_iso())).lastrowid
        for role in ('worker', 'engineer'):
            conn.execute('INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(?,?,20,0)', (cid, role))
        conn.execute('INSERT INTO agents(company_id,city,count) VALUES(?,?,1)', (cid, city))
        conn.execute('INSERT INTO decisions(company_id,round_no,worker_salary,engineer_salary,management_investment,quality_investment,submitted_at) VALUES(?,1,?,?,1000000,10000,?)',
                     (cid, worker + 600, engineer + 600, db.now_iso()))
        conn.execute('INSERT INTO city_decisions(company_id,round_no,city,price) VALUES(?,1,?,7000)', (cid, city))
    db.sync_auto_ma_threshold(conn)
    assert db.get_setting(conn, 'cpi_ma_large_threshold') == 1000
    operations = preview_round_operations(conn, 1)
    assert all(state['ma_large_threshold'] == pytest.approx(1040) for state in operations.values())
    markets = [dict(row) for row in db.all_rows(conn, 'SELECT * FROM market_config')]
    forecast = _forecast_submitted_market(conn, 1, markets)
    settle_round(conn, 1)
    for row in db.all_rows(conn, 'SELECT * FROM city_results WHERE round_no=1'):
        assert row['cpi'] == pytest.approx(forecast['companies'][row['company_id']]['breakdown'][row['city']]['total_cpi'])
    # Next-round planning uses the public AVG rather than the initial KDS wages.
    assert ma_threshold_for_round(conn, 2) == pytest.approx(1040)
    conn.execute("INSERT INTO round_fluctuations(round_no,kind,direction,revealed) VALUES(2,'salary',1,1)")
    assert ma_threshold_for_round(conn, 2) == pytest.approx(1144)
    assert ma_threshold_for_round(conn, 3) == pytest.approx(1144)


def test_salary_wave_carries_compounds_and_is_not_applied_twice(database):
    conn = database
    base = ma_threshold_for_round(conn, 1)
    for number, direction, revealed in [(2, 1, 1), (4, 1, 0)]:
        conn.execute('INSERT INTO round_fluctuations(round_no,kind,direction,revealed) VALUES(?,?,?,?)',
                     (number, 'salary', direction, revealed))
    assert ma_threshold_for_round(conn, 3) == pytest.approx(base * 1.1)
    assert ma_threshold_for_round(conn, 4) == pytest.approx(base * 1.1)
    assert ma_threshold_for_round(conn, 4, actual=True) == pytest.approx(base * 1.21)
    actual = {row['city']: row['worker_initial_salary'] * 1.21 for row in db.all_rows(conn, 'SELECT * FROM market_config')}
    engineers = {row['city']: row['engineer_initial_salary'] * 1.21 for row in db.all_rows(conn, 'SELECT * FROM market_config')}
    assert ma_threshold_for_round(conn, 4, worker_averages=actual, engineer_averages=engineers, actual=True) == pytest.approx(base * 1.21)
