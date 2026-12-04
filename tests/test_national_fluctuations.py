import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sim import db, engine
from sim import fluctuations as wave
from sim.finance import asset_reconciliation


class NationalFluctuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path_patch = patch.object(db, 'DB_PATH', Path(self.temp.name) / 'match.db')
        self.path_patch.start(); self.addCleanup(self.path_patch.stop)
        with patch.object(db, 'LOCAL_BOT_ONLY', True): db.init_db()
        self.context = db.connect(); self.conn = self.context.__enter__()
        self.addCleanup(lambda: self.context.__exit__(None, None, None))
        c = self.conn
        c.execute('DELETE FROM companies'); c.execute('DELETE FROM rounds')
        c.execute("DELETE FROM market_config WHERE city NOT IN ('广州','深圳')")
        columns = [row[1] for row in c.execute('PRAGMA table_info(market_config)')]
        home = dict(c.execute('SELECT * FROM market_config LIMIT 1').fetchone())
        for city in ('广州','深圳'):
            c.execute('INSERT OR REPLACE INTO market_config('+','.join(columns)+') VALUES('+','.join('?' for _ in columns)+')', tuple(city if key=='city' else home[key] for key in columns))
        for key, value in dict(national_fluctuations_enabled=1, market_growth=1, component_workers=1,
                component_hours=1, product_engineers=1, product_hours=1, components_per_product=1,
                price_min=1, price_max=1000, salary_min=1000, salary_max=10000,
                loan_asset_threshold=15_000_000, global_max_loan=10_000_000, tax_rate=0).items():
            db.set_setting(c, key, value)
        c.execute('UPDATE market_config SET component_material=10,product_material=20,component_storage=1,product_storage=2,worker_initial_salary=1000,engineer_initial_salary=2000,population=10000,penetration=.1,initial_avg_price=200,max_price=1000,interest_rate=0,min_loan=0')
        c.execute("INSERT INTO companies(id,code,name,password_hash,home_city,cash,setup_submitted_at,created_at) VALUES(1,'C1','Test','x','广州',50000000,?,?)",(db.now_iso(),db.now_iso()))
        c.executemany('INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(1,?,1,0)', [('worker',),('engineer',)])
        c.executemany('INSERT INTO agents(company_id,city,count) VALUES(1,?,1)', [('广州',),('深圳',)])

    def begin(self, r, kind=None, direction=0, **changes):
        c = self.conn
        if kind is not None:
            wave.save_plans(c, [*wave.plans(c), dict(round_no=r,kind=kind,direction=direction)])
        c.execute("INSERT INTO rounds(round_no,status,starts_at) VALUES(?,'open',?)",(r,db.now_iso()))
        event = wave.prepare_round(c,r)
        values = dict(loan_change=0, worker_delta=0, engineer_delta=0, worker_salary=1200,
            engineer_salary=2100, production_volume=100, research_investment=0)
        values.update(changes)
        columns=','.join(values); marks=','.join('?' for _ in values)
        c.execute(f'INSERT INTO decisions(company_id,round_no,{columns},submitted_at) VALUES(1,?,{marks},?)',(r,*values.values(),db.now_iso()))
        c.executemany('INSERT INTO city_decisions(company_id,round_no,city,price) VALUES(1,?,?,200)',[(r,'广州'),(r,'深圳')])
        return event

    def settle(self, r):
        engine.settle_round(self.conn,r)
        result = json.loads(db.one(self.conn,'SELECT report_json FROM results WHERE company_id=1 AND round_no=?',(r,))['report_json'])
        for key,value in asset_reconciliation(result).items():
            if key.endswith('difference'): self.assertAlmostEqual(value,0,places=5)
        return result

    def test_each_kind_and_direction_reaches_settlement_without_changing_player_salary(self):
        # Each subcase starts from identical state, so price effects are measurable.
        baseline = bytearray(self.conn.serialize())
        baseline[18:20] = b"\x01\x01"
        for kind in wave.KINDS:
            for direction in (-1,1):
                with self.subTest(kind=kind,direction=direction):
                    self.conn.deserialize(bytes(baseline))
                    self.begin(2,kind,direction,loan_change=100_000_000)
                    report=self.settle(2); m=1+.1*direction
                    self.assertEqual(report['fluctuation']['kind'],kind)
                    self.assertEqual(report['human_resources']['worker_salary'],1200)
                    self.assertEqual(report['human_resources']['engineer_salary'],2100)
                    if kind=='cost':
                        self.assertAlmostEqual(report['production']['component_material_unit_price'],10*m)
                        self.assertAlmostEqual(report['production']['product_material_unit_price'],20*m)
                        self.assertAlmostEqual(report['production']['component_storage_unit_price'],1*m)
                        self.assertAlmostEqual(report['production']['product_storage_unit_price'],2*m)
                    if kind=='salary':
                        self.assertAlmostEqual(report['human_resources']['average_worker_salary'],(1200+2000)/3*m)
                        self.assertAlmostEqual(report['human_resources']['average_engineer_salary'],(2100+4000)/3*m)
                    if kind=='loan': self.assertAlmostEqual(report['finance']['loan_limit'],10_000_000*m)
                    if kind=='market_size':
                        self.assertTrue(all(abs(row['market_size']-1000*m)<1e-6 for row in report['market_observations']))
                    if kind=='average_price':
                        self.assertTrue(all(abs(row['average_price']-200*m)<1e-6 for row in report['market_observations']))

    def test_hidden_until_settlement_except_final_loan_ceiling(self):
        self.begin(2,'cost',1)
        before=self.conn.serialize()
        self.assertEqual(wave.markets_for_round(self.conn,2)[0]['component_material'],10)
        preview=engine.preview_round_operations(self.conn,2)
        self.assertEqual(before,self.conn.serialize())
        self.assertAlmostEqual(preview[1]['cash_pre_sales'],50_000_000-3600-6300-3300)
        from sim.bots import _bot_trial_database
        with _bot_trial_database(self.conn) as trial:
            report=json.loads((engine.settle_round(trial,2),db.one(trial,'SELECT report_json FROM results WHERE company_id=1 AND round_no=2')['report_json'])[1])
            self.assertEqual(report['production']['component_material_unit_price'],10)
        report=self.settle(2)
        self.assertAlmostEqual(report['production']['component_material_unit_price'],11)
        self.assertAlmostEqual(wave.markets_for_round(self.conn,3)[0]['component_material'],11)

    def test_carries_forward_and_compounds_instead_of_restoring_or_rerolling(self):
        self.begin(2,'cost',1);self.settle(2)
        self.begin(3);self.settle(3)
        self.assertAlmostEqual(wave.factor(self.conn,'cost',3,actual=True),1.1)
        self.begin(4,'cost',-1);self.conn.execute("UPDATE decisions SET submitted_at=? WHERE round_no=4",(db.now_iso(),))
        self.settle(4)
        self.assertAlmostEqual(wave.factor(self.conn,'cost',4,actual=True),.99)
        self.assertAlmostEqual(wave.markets_for_round(self.conn,5)[0]['product_storage'],1.98)
        self.assertEqual(db.one(self.conn,'SELECT component_material FROM market_config LIMIT 1')[0],10)
        r= db.rollback_latest_settled_round(self.conn)
        self.assertEqual(r,4)
        event=dict(db.one(self.conn,'SELECT * FROM round_fluctuations WHERE round_no=4'))
        self.assertEqual(event['direction'],-1);self.assertEqual(event['revealed'],0)
        self.assertEqual(wave.prepare_round(self.conn,4),event)
        self.conn.execute("UPDATE decisions SET submitted_at=? WHERE round_no=4",(db.now_iso(),))
        self.settle(4)
        self.assertAlmostEqual(wave.factor(self.conn,'cost',4,actual=True),.99)

    def test_schedule_single_event_odd_override_opening_lock_and_kds_roundtrip(self):
        self.assertIsNone(wave.prepare_round(self.conn,-1));self.assertIsNone(wave.prepare_round(self.conn,1))
        for r in (2,4,6):
            e=wave.prepare_round(self.conn,r)
            self.assertIn(e['kind'],wave.KINDS);self.assertIn(e['direction'],(-1,1))
            self.assertEqual(e,wave.prepare_round(self.conn,r))
        wave.save_plans(self.conn,[dict(round_no=3,kind='market_size',direction=-1),dict(round_no=5,kind='salary',direction=1)])
        self.assertEqual(wave.prepare_round(self.conn,3)['kind'],'market_size')
        with self.assertRaises(ValueError): wave.save_plans(self.conn,[])
        snapshot=db.kds_snapshot(self.conn)
        self.assertEqual(db._validate_kds_snapshot(snapshot),snapshot)
        legacy={**snapshot,'settings':{k:v for k,v in snapshot['settings'].items() if k!='national_fluctuations_enabled'}}
        legacy.pop('fluctuation_plan')
        checked=db._validate_kds_snapshot(legacy)
        self.assertEqual(checked['settings']['national_fluctuations_enabled'],0)
        self.assertEqual(checked['fluctuation_plan'],[])
        for invalid in ([dict(round_no=1,kind='cost',direction=1)], [dict(round_no=3,kind='cost',direction=1)]*2):
            with self.assertRaises(ValueError):wave.validate_plan(invalid)

    def test_disabled_has_no_wave_and_defaults_do_not_affect_test_or_round_one(self):
        db.set_setting(self.conn,'national_fluctuations_enabled',0)
        self.assertEqual(wave.prepare_round(self.conn,2)['kind'],'none')
        for r in (-1,0,1):
            for kind in wave.KINDS:self.assertEqual(wave.factor(self.conn,kind,r,actual=True),1)

    def test_training_is_per_hire_including_rehire_not_per_month_or_capacity(self):
        c=self.conn
        db.set_setting(c,'worker_training_cost',11);db.set_setting(c,'engineer_training_cost',17)
        self.begin(1,worker_delta=2,engineer_delta=3)
        self.assertEqual(self.settle(1)['finance']['training'],2*11+3*17)
        self.begin(2,'none',worker_delta=-2,engineer_delta=-3)
        self.assertEqual(self.settle(2)['finance']['training'],0)
        self.begin(3,worker_delta=2,engineer_delta=3)
        self.assertEqual(self.settle(3)['finance']['training'],2*11+3*17)
        self.begin(4,'none')
        self.assertEqual(self.settle(4)['finance']['training'],0)

    def test_transport_only_nonhome_sold_units_after_revenue_and_not_clipped(self):
        db.set_setting(self.conn,'transport_cost',1_000_000)
        self.conn.execute("UPDATE agents SET count=0 WHERE city='广州'")
        self.begin(1,production_volume=500,research_investment=100_000_000,management_investment=10000,quality_investment=10000)
        self.conn.execute("UPDATE city_decisions SET marketing_investment=10000 WHERE city='深圳'")
        report=self.settle(1);finance=report['finance']
        sold_away=sum(row['sold'] for row in report['sales'] if row['city']!='广州')
        self.assertGreater(sold_away,0)
        self.assertEqual(finance['transport'],sold_away*1_000_000)
        self.assertGreater(finance['transport_debt'],0)
        from sim.finance import build_finance_ledger
        keys=[row['key'] for row in build_finance_ledger(report)]
        self.assertLess(keys.index('sales_revenue'),keys.index('transport'))
        self.assertLess(keys.index('transport'),keys.index('research'))

    def test_remote_snapshot_does_not_publish_sealed_event_or_admin_plan(self):
        self.begin(2,'salary',-1)
        from sim.remote_worker import _state
        data=_state(self.conn)
        self.assertNotIn('fluctuation_plans',data)
        row=dict(zip(data['round_fluctuations']['columns'],data['round_fluctuations']['rows'][0]))
        self.assertEqual(row['kind'],'none');self.assertEqual(row['direction'],0)
        self.assertEqual(db.one(self.conn,'SELECT kind FROM round_fluctuations')[0],'salary')

    def test_super_foresight_updates_cost_forecasts_without_public_reveal(self):
        from concurrent.futures import ThreadPoolExecutor
        from sim.bots import _bot_trial_database
        self.begin(2, 'cost', 1)
        # Even a pre-drawn future round must stay outside this round's scope.
        wave.prepare_round(self.conn, 4)
        self.conn.execute("UPDATE round_fluctuations SET kind='loan',direction=1 WHERE round_no=4")
        public = engine.preview_round_operations(self.conn, 2)[1]
        before = self.conn.serialize()
        with wave.super_bot_foresight(2):
            self.assertAlmostEqual(wave.markets_for_round(self.conn, 2)[0]['component_material'], 11)
            self.assertFalse(wave.knows_current_event(4))
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertFalse(pool.submit(wave.knows_current_event, 2).result())
            forecast = engine.preview_round_operations(self.conn, 2)[1]
            self.assertLess(forecast['cash_pre_sales'], public['cash_pre_sales'])
            with _bot_trial_database(self.conn) as trial:
                engine.settle_round(trial, 2)
                report = json.loads(db.one(trial, 'SELECT report_json FROM results WHERE company_id=1 AND round_no=2')[0])
                self.assertAlmostEqual(report['production']['component_material_unit_price'], 11)
                self.assertAlmostEqual(forecast['cash_pre_sales'], report['finance']['cash_before_sales'])
                self.assertEqual(db.one(trial, 'SELECT kind FROM round_fluctuations WHERE round_no=4')[0], 'none')
        self.assertEqual(before, self.conn.serialize())
        self.assertEqual(wave.markets_for_round(self.conn, 2)[0]['component_material'], 10)
        self.assertEqual(db.one(self.conn, 'SELECT revealed FROM round_fluctuations WHERE round_no=2')[0], 0)
        with self.assertRaises(RuntimeError):
            with wave.super_bot_foresight(2):
                raise RuntimeError('analysis failed')
        self.assertFalse(wave.knows_current_event(2))

    def test_super_entry_points_scope_foresight_and_restore_public_access(self):
        from sim import bots
        self.begin(2, 'cost', 1)
        def inspect(*args, **kwargs):
            self.assertAlmostEqual(wave.factor(self.conn, 'cost', 2), 1.1)
            return 1
        with patch.object(bots, '_submit_super_bot_decisions_locked', inspect):
            self.assertEqual(bots.submit_super_bot_decisions(self.conn, 2), 1)
        with patch.object(bots, '_rebalance_super_bot_production', inspect):
            self.assertEqual(bots.rebalance_super_bot_decisions(self.conn, 2), 0)
        self.assertEqual(wave.factor(self.conn, 'cost', 2), 1)

    def test_super_remote_snapshot_contains_current_draw_only_and_hashes_it(self):
        from sim import remote_worker as remote
        self.begin(2, 'cost', 1)
        wave.prepare_round(self.conn, 4)
        self.conn.execute("UPDATE round_fluctuations SET kind='loan',direction=1 WHERE round_no=4")
        self.conn.commit()
        request = remote.create_remote_request(self.conn, 2, company_id=1)
        state = remote.decode_snapshot(request)
        self.assertNotIn('fluctuation_plans', state)
        data = state['round_fluctuations']
        rows = {r['round_no']: r for r in (dict(zip(data['columns'], row)) for row in data['rows'])}
        self.assertEqual(rows[2]['kind'], 'cost')
        self.assertEqual(rows[2]['direction'], 1)
        self.assertEqual(rows[2]['revealed'], 0)
        self.assertEqual(rows[4]['kind'], 'none')
        old_hash = remote._job_fingerprints(self.conn, 2)
        self.conn.execute('UPDATE round_fluctuations SET direction=-1 WHERE round_no=2')
        self.assertNotEqual(old_hash, remote._job_fingerprints(self.conn, 2))
        self.assertNotEqual(request['snapshot_hash'], remote._snapshot(self.conn, super_bot_round=2)[1])
