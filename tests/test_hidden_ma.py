from __future__ import annotations

import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from sim.cpi import (allocate_city_cpi, allocate_city_cpi_for_company,
                     investment_average_prices, prepare_city_cpi_for_company,
                     prepare_investment_average_prices, salary_ma_multiplier)


class HiddenMATest(unittest.TestCase):
    def test_trial_ratio_is_headcount_weighted_and_separate_from_production_cap(self):
        self.assertAlmostEqual(salary_ma_multiplier(21, 8, 110, 120, 100, 100), (21 * 1.1 + 8 * 1.2) / 29)
        self.assertEqual(salary_ma_multiplier(1, 0, 200, 100, 100, 100), 2)
        self.assertEqual(salary_ma_multiplier(0, 0, 200, 100, 100, 100), 1)
        self.assertEqual(salary_ma_multiplier(21, 8, 200, 100, 100, 100, exponent=0), 1)
        with self.assertRaises(ValueError):
            salary_ma_multiplier(21, 8, 200, 100, 100, 100, exponent=-1)

    def test_salary_affects_only_ma_and_does_not_create_zero_investment_cpi(self):
        players = [dict(company_id=i, ma_index=1300, ma_multiplier=1., qi_index=200,
                        mi_investment=1_000_000, agents=2, price=8000) for i in (1, 2)]
        kwargs = dict(market_size=80000, max_price=25000, ma_large_threshold=1300,
                      average_price=10000, market_average_price=10000)
        before = allocate_city_cpi(players, **kwargs)
        players[0]['ma_multiplier'] = 1.2
        after = allocate_city_cpi(players, **kwargs)
        self.assertGreater(after[0]['ma_cpi'], before[0]['ma_cpi'])
        for key in ('qi_cpi', 'mi_cpi', 'price_cpi'):
            self.assertEqual(after[0][key], before[0][key])
        players[0]['ma_index'] = 0
        self.assertEqual(allocate_city_cpi(players, **kwargs)[0]['ma_cpi'], 0)
        self.assertEqual(players[1]['ma_index'], 1300)

    def test_prepared_average_and_cpi_match_canonical_with_hidden_multipliers(self):
        rng = random.Random(20261201)
        for target in (0, 6):
            entries = [dict(company_id=i, ma_index=rng.uniform(0, 8000),
                       ma_multiplier=rng.uniform(.7, 1.5), qi_index=rng.uniform(0, 1500),
                       mi_investment=rng.uniform(0, 8_000_000), price=rng.uniform(3500, 25000),
                       agents=rng.randrange(1, 8)) for i in range(7)]
            quantities = [rng.uniform(0, 10000) for _ in entries]
            params = dict(market_size=80000, max_price=25000, ma_large_threshold=1300)
            evaluator = prepare_city_cpi_for_company(entries, target_company_id=target,
                        market_average_price=10000, **params)
            averages = prepare_investment_average_prices(entries, quantities, target_index=target,
                                                         fallback=10000, **params)
            for _ in range(20):
                candidate = dict(ma_index=rng.uniform(0, 8000), qi_index=rng.uniform(0, 1500),
                                 mi_investment=rng.uniform(0, 8_000_000), price=rng.uniform(3500, 25000), agents=3)
                changed = [dict(e) for e in entries]
                changed[target].update(candidate)
                qty = list(quantities);qty[target] = 3000
                avg = investment_average_prices(changed, qty, fallback=10000, **params)
                self.assertEqual(averages.resolve(quantity=3000, **candidate), avg)
                canonical = allocate_city_cpi(changed, average_price=avg, market_average_price=10000, **params)[target]['total_cpi']
                self.assertEqual(evaluator.evaluate(average_price=avg, **candidate),
                    allocate_city_cpi_for_company(changed, target_company_id=target,
                          average_price=avg, market_average_price=10000, **params))
                self.assertAlmostEqual(evaluator.evaluate(average_price=avg, **candidate), canonical, places=12)

    def test_funded_forecast_matches_settlement_and_report_retains_raw_ma(self):
        from sim import db
        from sim.bots import _forecast_submitted_market
        from sim.engine import settle_round
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ma-trial.db'
            with patch.dict(os.environ, {'SIM_DB_PATH': str(path)}), patch.object(db, 'DB_PATH', path):
                db.init_db()
                with db.connect() as conn:
                    conn.execute('DELETE FROM companies')
                    conn.execute("DELETE FROM market_config WHERE city<>'广州'")
                    ids=[]
                    for i, salary in enumerate((4000, 3300), 1):
                        cursor=conn.execute("INSERT INTO companies(code,name,password_hash,home_city,cash,product_inventory,setup_submitted_at,created_at) VALUES(?,?,?,'广州',100000000,100000,?,?)", (str(i),str(i),'unused',db.now_iso(),db.now_iso()))
                        cid=int(cursor.lastrowid);ids.append(cid)
                        for role, count in [('worker',21),('engineer',8)]:
                            conn.execute('INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(?,?,?,0)',(cid,role,count))
                        conn.execute('INSERT INTO decisions(company_id,round_no,worker_salary,engineer_salary,management_investment,submitted_at) VALUES(?,1,?,6400,37700,?)',(cid,salary,db.now_iso()))
                        conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,'广州',1)",(cid,))
                        conn.execute("INSERT INTO city_decisions(company_id,round_no,city,price) VALUES(?,1,'广州',10000)",(cid,))
                    markets=[dict(r) for r in db.all_rows(conn,'SELECT * FROM market_config')]
                    forecast=_forecast_submitted_market(conn,1,markets,include_inputs=True)
                    self.assertGreater(forecast['operations'][ids[0]]['ma_multiplier'],1)
                    settle_round(conn,1)
                    for cid in ids:
                        actual=db.one(conn,"SELECT cpi FROM city_results WHERE round_no=1 AND company_id=?",(cid,))['cpi']
                        self.assertAlmostEqual(actual,forecast['companies'][cid]['breakdown']['广州']['total_cpi'],places=10)
                        report=json.loads(db.one(conn,'SELECT report_json FROM results WHERE round_no=1 AND company_id=?',(cid,))['report_json'])
                        hr=report['human_resources']
                        raw=report['finance']['management']/max(1,hr['workers']+hr['engineers'])
                        self.assertEqual(report['production']['ma_index'],raw)
                        self.assertNotIn('ma_multiplier',report['production'])

    def test_old_kds_presets_accept_missing_trial_setting_without_mutation(self):
        from sim import db
        with tempfile.TemporaryDirectory() as directory, patch.object(db, 'DB_PATH', Path(directory)/'preset.db'):
            db.init_db()
            with db.connect() as conn:
                snapshot = db.kds_snapshot(conn)
        snapshot['settings'].pop('cpi_ma_salary_exponent')
        upgraded = db._validate_kds_snapshot(snapshot)
        self.assertEqual(upgraded['settings']['cpi_ma_salary_exponent'], 1.0)
        self.assertNotIn('cpi_ma_salary_exponent', snapshot['settings'])
        upgraded['settings']['cpi_ma_salary_exponent'] = 0.0
        self.assertEqual(db._validate_kds_snapshot(upgraded)['settings']['cpi_ma_salary_exponent'], 0.0)
