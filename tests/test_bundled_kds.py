import json
from pathlib import Path
from unittest.mock import patch

import pytest

from sim import db


SHEETS = [
    ('east_nanjing_thomas.json', 4_000_000, 2, (4, 2, 1, 4, 2), (320, 2000)),
    ('south_shenzhen_meisha.json', 4_000_000, 6, (4, 2, 1, 4, 2), (320, 2000)),
    ('jrf_0728_trial.json', 10_000_000, 13, (4, 5, 3, 8, 5), (1800, 15000)),
    ('sr_0117_trial.json', 10_000_000, 13, (4, 5, 3, 8, 5), (1800, 15000)),
    ('ningbo_hanvos_club.json', 5_000_000, 4, (2, 3, 1, 4, 2), (300, 3000)),
    ('east_litai_sisu.json', 3_000_000, 4, (2, 1, 1, 2, 2), (72, 720)),
    ('chongqing_bachuan.json', 3_500_000, 2, (5, 3, 2, 5, 4), (320, 2000)),
    ('online_20251002.json', 15_000_000, 5, (3, 7, 4, 14, 7), (3500, 25000)),
    ('sr_online_1228.json', 3_000_000, 7, (2, 1, 1, 2, 2), (72, 720)),
    ('allstar_2024.json', 15_000_000, 10, (8, 4, 1, 1, 2), (10000, 40000)),
    ('east_hangzhou_entel.json', 6_500_000, 3, (4, 3, 2, 4, 6), (1500, 10000)),
]


@pytest.mark.parametrize('file,cash,count,formula,price', SHEETS)
def test_sheet_can_be_applied_and_survives_upgrade(tmp_path, file, cash, count, formula, price):
    payload = json.loads((Path(db.__file__).with_name('kds_presets') / file).read_text())
    with patch.object(db, 'DB_PATH', tmp_path / 'match.db'):
        db.init_db()
        with db.connect() as conn:
            db.set_setting(conn, 'total_rounds', 9)
        with db.connect() as conn:
            db.apply_kds_preset(conn, payload['name'])
            saved = db.kds_snapshot(conn)
            assert saved == db._validate_kds_snapshot(payload)
            settings = saved['settings']
            assert settings['initial_cash'] == cash
            assert len(saved['markets']) == count
            assert tuple(settings[k] for k in ('component_workers','component_hours','product_engineers','product_hours','components_per_product')) == formula
            assert (settings['price_min'], settings['price_max']) == price
            assert all(r['max_price'] == price[1] for r in saved['markets'])
            assert all(r[k] == 0 for r in [settings, *saved['markets']] for k in ('transport_cost','worker_training_cost','engineer_training_cost'))
            db.save_kds_preset(conn, '自存版本')
            conn.execute("UPDATE rounds SET status='open'")
        db.init_db()
        with db.connect() as conn:
            assert db.kds_snapshot(conn) == saved
            assert db.get_setting(conn, 'total_rounds') == 9
            assert db.one(conn, "SELECT status FROM rounds")[0] == 'open'
            assert db.one(conn, "SELECT COUNT(*) FROM kds_presets")[0] == len(list(Path(db.__file__).with_name('kds_presets').glob('*.json'))) + 1
            assert json.loads(db.one(conn, "SELECT payload_json FROM kds_presets WHERE name='自存版本'")[0]) == saved


def test_upgrade_adds_missing_sheets_without_replacing_saved_presets(tmp_path):
    with patch.object(db, 'DB_PATH', tmp_path / 'old.db'):
        db.init_db()
        with db.connect() as conn:
            payload = db.kds_snapshot(conn)
            payload['settings']['initial_cash'] = 12345678
            conn.execute('DELETE FROM kds_presets')
            db.save_kds_preset(conn, '25人OBOS', payload)
            original = db.kds_snapshot(conn)
        db.init_db()
        db.init_db()
        with db.connect() as conn:
            assert db.kds_snapshot(conn) == original
            assert db.one(conn, 'SELECT COUNT(*) FROM kds_presets')[0] == len(list(Path(db.__file__).with_name('kds_presets').glob('*.json')))
            assert json.loads(db.one(conn, "SELECT payload_json FROM kds_presets WHERE name='25人OBOS'")[0]) == payload


def test_trial_variants_share_parameters_but_keep_distinct_names():
    folder = Path(db.__file__).with_name('kds_presets')
    jrf = json.loads((folder / 'jrf_0728_trial.json').read_text())
    sr = json.loads((folder / 'sr_0117_trial.json').read_text())
    assert jrf.pop('name') != sr.pop('name')
    assert jrf == sr


def test_allstar_nationals_is_separate_and_applies_original_fees(tmp_path):
    folder = Path(db.__file__).with_name('kds_presets')
    original = json.loads((folder / 'allstar_2024.json').read_text())
    national = json.loads((folder / 'allstar_2024_nationals.json').read_text())
    fees = dict(transport_cost=4000, worker_training_cost=2500, engineer_training_cost=3000)
    assert national['name'] != original['name']
    assert national['fluctuation_plan'] == []
    assert national['settings']['national_fluctuations_enabled'] == 1
    assert all(row[k] == v for row in [national['settings'], *national['markets']] for k, v in fees.items())
    assert all(row[k] == 0 for row in [original['settings'], *original['markets']] for k in fees)
    with patch.object(db, 'DB_PATH', tmp_path / 'nationals.db'):
        db.init_db()
        with db.connect() as conn:
            db.apply_kds_preset(conn, national['name'])
            assert db.kds_snapshot(conn) == db._validate_kds_snapshot(national)
        db.init_db()
        with db.connect() as conn:
            assert db.kds_snapshot(conn) == db._validate_kds_snapshot(national)
            db.apply_kds_preset(conn, original['name'])
            assert db.get_setting(conn, 'national_fluctuations_enabled') == 0
            assert all(db.get_setting(conn, k) == 0 for k in fees)
