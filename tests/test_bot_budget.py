from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch


class SuperBotActualBudgetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "actual-budget.db"
        environment = patch.dict(os.environ, {"SIM_DB_PATH": str(path)})
        environment.start()
        self.addCleanup(environment.stop)
        from sim import bots, db, engine

        database_path = patch.object(db, "DB_PATH", path)
        database_path.start()
        self.addCleanup(database_path.stop)
        db.init_db()
        self.db, self.bots, self.engine = db, bots, engine
        context = db.connect()
        self.conn = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.conn.execute("DELETE FROM companies")
        self.conn.execute("DELETE FROM market_config WHERE city<>'广州'")
        db.set_setting(self.conn, "global_max_loan", 0)
        self.conn.execute("INSERT INTO rounds(round_no,status) VALUES(5,'open')")

    def plan_and_settle(self, cash, *, staff=(1000, 500)):
        cursor = self.conn.execute(
            "INSERT INTO companies(code,name,password_hash,home_city,cash,"
            "product_inventory,is_bot,is_super_bot,setup_submitted_at,created_at) "
            "VALUES('SUPER','SUPER','unused','广州',?,100,1,1,?,?)",
            (cash, self.db.now_iso(), self.db.now_iso()),
        )
        company_id = int(cursor.lastrowid)
        for role, count in zip(("worker", "engineer"), staff):
            self.conn.execute(
                "INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(?,?,?,1)",
                (company_id, role, count),
            )
        self.conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,'广州',1)", (company_id,))
        self.bots.submit_super_bot_decisions(self.conn, 5, defer_rebalance=True)
        self.bots.finalize_super_bot_decisions(self.conn, 5)
        decision = dict(self.db.one(self.conn, "SELECT * FROM decisions WHERE company_id=? AND round_no=5", (company_id,)))
        city = dict(self.db.one(self.conn, "SELECT * FROM city_decisions WHERE company_id=? AND round_no=5", (company_id,)))
        self.engine.settle_round(self.conn, 5)
        result = dict(self.db.one(self.conn, "SELECT * FROM results WHERE company_id=? AND round_no=5", (company_id,)))
        return decision, city, result, json.loads(result["report_json"])

    def test_cohort_layoffs_reduce_groups_and_keep_selected_indices_affordable(self):
        decision, city, result, report = self.plan_and_settle(12_000_000)
        self.assertGreater(decision["production_volume"], 0)
        self.assertLess(decision["production_volume"], 20 * 72)
        self.assertEqual(decision["production_volume"] % 72, 0)
        self.assertEqual(result["produced"], decision["production_volume"])
        self.assertGreater(report["finance"]["layoff"], 0)
        hr = report["human_resources"]
        self.assertAlmostEqual(report["production"]["ma_index"],
                               decision["management_investment"] / max(1, hr["workers"] + hr["engineers"]))
        self.assertAlmostEqual(report["production"]["qi_index"], decision["quality_investment"] /
                               max(1, report["production"]["old_products"] * 1.2 + result["produced"]))
        for requested, paid in (("management_investment", "management"), ("quality_investment", "quality")):
            self.assertAlmostEqual(decision[requested], report["finance"][paid])
        self.assertAlmostEqual(city["marketing_investment"], report["finance"]["marketing"])
        pre_sales_cost = sum(report["finance"][name] for name in (
            "wages", "layoff_cash", "quit_penalty_cash", "training", "materials",
            "storage", "agents", "marketing", "quality", "management",
        ))
        self.assertLessEqual(pre_sales_cost, 12_000_000 + 1e-6)

    def test_insufficient_severance_cash_requests_no_optional_spending(self):
        decision, city, result, report = self.plan_and_settle(1000)
        self.assertEqual(decision["production_volume"], 0)
        self.assertEqual(decision["management_investment"], 0)
        self.assertEqual(decision["quality_investment"], 0)
        self.assertEqual(decision["research_investment"], 0)
        self.assertEqual(city["marketing_investment"], 0)
        self.assertEqual(city["agent_delta"], 0)
        self.assertGreater(report["finance"]["layoff_debt"], 0)
        self.assertGreaterEqual(result["cash"], 0)

    def test_split_and_full_reanalysis_match_across_selected_and_unselected_cities(self):
        from sim.defaults import DEFAULT_MARKETS

        self.conn.executemany(
            "INSERT OR IGNORE INTO market_config(city,home_enabled,max_loan,min_loan,"
            "interest_rate,worker_initial_salary,engineer_initial_salary,component_material,"
            "product_material,component_storage,product_storage,population,penetration,"
            "initial_avg_price,max_price,transport_cost,worker_training_cost,engineer_training_cost) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            DEFAULT_MARKETS,
        )
        company_ids = []
        for number in range(4):
            cursor = self.conn.execute(
                "INSERT INTO companies(code,name,password_hash,home_city,cash,is_bot,"
                "is_super_bot,bot_profile,setup_submitted_at,created_at) "
                "VALUES(?,?,?,'广州',200000000,1,1,?,?,?)",
                (str(number), str(number), "unused", number, self.db.now_iso(), self.db.now_iso()),
            )
            company_ids.append(int(cursor.lastrowid))
        self.bots.submit_super_bot_decisions(self.conn, 1, defer_rebalance=True)
        self.conn.commit()
        outputs = []
        for split in (False, True):
            with sqlite3.connect(":memory:") as copy:
                copy.row_factory = sqlite3.Row
                self.conn.backup(copy)
                for target in company_ids if split else (None,):
                    self.bots.submit_super_bot_decisions(
                        copy, 1, replace_existing=True, defer_rebalance=True,
                        target_ids={target} if target is not None else None,
                    )
                outputs.append({
                    table: [
                        {key: row[key] for key in row.keys() if key != "submitted_at"}
                        for row in self.db.all_rows(copy, f"SELECT * FROM {table} ORDER BY company_id")
                    ]
                    for table in ("decisions", "city_decisions")
                })
        self.assertEqual(outputs[0], outputs[1])

    def test_exact_city_quote_is_saved_even_when_coarse_ratio_differs(self):
        cursor = self.conn.execute(
            "INSERT INTO companies(code,name,password_hash,home_city,cash,is_bot,"
            "is_super_bot,setup_submitted_at,created_at) "
            "VALUES('UNDERCUT','UNDERCUT','unused','广州',15000000,1,1,?,?)",
            (self.db.now_iso(), self.db.now_iso()),
        )
        company_id = int(cursor.lastrowid)
        original_selector = self.bots.select_balanced_candidate
        chosen_quotes = []

        def undercut(*args, **kwargs):
            forecasts = [row for row in args[0] if "广州" in row.get("resolved_city_prices", {})]
            if not forecasts:
                return original_selector(*args, **kwargs)
            candidate = min(forecasts, key=lambda row: row["resolved_city_prices"]["广州"])
            chosen_quotes.append(candidate["resolved_city_prices"]["广州"])
            # A coarse search label must not override the exact city quote.
            candidate["price_ratio"] = 1.
            return candidate

        with patch.object(self.bots, "select_balanced_candidate", side_effect=undercut):
            self.bots.submit_super_bot_decisions(self.conn, 1, defer_rebalance=True)
        decision = self.db.one(self.conn, "SELECT * FROM decisions WHERE company_id=? AND round_no=1", (company_id,))
        city = self.db.one(self.conn, "SELECT * FROM city_decisions WHERE company_id=? AND round_no=1", (company_id,))
        direct_cost = (
            7 * 300 + 650
            + 7 * 3 * 7 / 504 * float(decision["worker_salary"]) * 3
            + 4 * 14 / 504 * float(decision["engineer_salary"]) * 3
        )
        self.assertAlmostEqual(float(city["price"]), chosen_quotes[-1])
        self.assertGreaterEqual(float(city["price"]) + .005, max(3500, direct_cost * 1.03))
        self.assertLess(float(city["price"]), 25000 * 0.75)

    def test_super_bot_settles_pure_and_city_split_price_pool_probes(self):
        self.conn.execute(
            "INSERT INTO market_config SELECT '深圳',home_enabled,max_loan,min_loan,interest_rate,"
            "worker_initial_salary,engineer_initial_salary,component_material,product_material,"
            "component_storage,product_storage,population,penetration,initial_avg_price,max_price,"
            "transport_cost,worker_training_cost,engineer_training_cost FROM market_config WHERE city='广州'"
        )
        self.conn.execute("UPDATE market_config SET initial_avg_price=20000")
        company_id = self.conn.execute(
            "INSERT INTO companies(code,name,password_hash,home_city,cash,is_bot,is_super_bot,"
            "setup_submitted_at,created_at) VALUES('S','S','unused','广州',200000000,1,1,?,?)",
            (self.db.now_iso(), self.db.now_iso()),
        ).lastrowid
        for city in ("广州", "深圳"):
            self.conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,?,3)", (company_id, city))
        forecast = self.bots._forecast_candidates
        evaluated = []

        def inspect(payloads):
            evaluated.extend(player for payload in payloads for player in payload["players"]
                             if player["company_id"] == company_id)
            return forecast(payloads)

        with patch.object(self.bots, "_forecast_candidates", side_effect=inspect):
            self.bots.submit_super_bot_decisions(self.conn, 5, defer_rebalance=True)
        pure = [row for row in evaluated if row['available'] > 0
                and row['ma_index'] == row['qi_index'] == 0
                and all(route['marketing'] == 0 for route in row['cities'].values())]
        self.assertTrue(pure, 'No pure price-pool proposal was actually forecast')
        self.assertTrue(any(min(route['price'] for route in row['cities'].values()) < 20000
                            for row in pure))
        self.assertTrue(any(min(route['price'] for route in row['cities'].values()) < 20000
                            < max(route['price'] for route in row['cities'].values()) for row in evaluated),
                        'No mixed cheap/premium city proposal was actually forecast')


    def test_current_cost_wave_is_budgeted_before_super_production(self):
        from sim import fluctuations
        self.db.set_setting(self.conn, 'national_fluctuations_enabled', 1)
        self.conn.execute("UPDATE rounds SET status='waiting' WHERE round_no=5")
        fluctuations.save_plans(self.conn, [dict(round_no=5, kind='cost', direction=1)])
        self.conn.execute("UPDATE rounds SET status='open' WHERE round_no=5")
        fluctuations.prepare_round(self.conn, 5)
        base = dict(self.db.one(self.conn, "SELECT * FROM market_config WHERE city='广州'"))
        decision, city, result, report = self.plan_and_settle(12_000_000)
        self.assertGreater(decision['production_volume'], 0)
        self.assertEqual(result['produced'], decision['production_volume'])
        for requested, paid in (('management_investment', 'management'), ('quality_investment', 'quality')):
            self.assertAlmostEqual(decision[requested], report['finance'][paid])
        self.assertAlmostEqual(city['marketing_investment'], report['finance']['marketing'])
        self.assertAlmostEqual(report['production']['component_material_unit_price'], base['component_material'] * 1.1)
        self.assertAlmostEqual(report['production']['product_storage_unit_price'], base['product_storage'] * 1.1)

    def add_away_market(self):
        self.conn.execute(
            "INSERT INTO market_config SELECT '深圳',home_enabled,max_loan,min_loan,interest_rate,"
            "worker_initial_salary,engineer_initial_salary,component_material,product_material,"
            "component_storage,product_storage,population,penetration,initial_avg_price,max_price,"
            "transport_cost,worker_training_cost,engineer_training_cost FROM market_config WHERE city='广州'"
        )

    def test_freight_can_make_home_focus_beat_opening_away_branches(self):
        self.add_away_market()
        self.db.set_setting(self.conn, 'transport_cost', 30000)
        proposals = []
        original = self.bots._super_home_market_candidates

        def inspect(**kwargs):
            rows = original(**kwargs)
            proposals.extend(rows)
            return rows

        with patch.object(self.bots, '_super_home_market_candidates', side_effect=inspect):
            decision, _, result, report = self.plan_and_settle(12_000_000, staff=(0, 0))
        self.assertTrue(proposals)
        self.assertTrue(any(p[0]['marketing_total'] >= 3_600_000 for p in proposals),
                        'Large home MI must reach the exact forecast, not die in a coarse shortlist')
        away = self.db.one(self.conn, "SELECT * FROM city_decisions WHERE city='深圳' AND round_no=5")
        self.assertEqual(away['agent_delta'], 0)
        self.assertEqual(away['marketing_investment'], 0)
        self.assertEqual(report['finance']['transport'], 0)
        self.assertGreater(result['sold'], 0)
        self.assertEqual(result['produced'], decision['production_volume'])

    def test_full_home_still_allows_profitable_away_expansion_after_freight(self):
        self.add_away_market()
        self.db.set_setting(self.conn, 'transport_cost', 4000)
        self.conn.execute("UPDATE market_config SET population=1000,penetration=.02 WHERE city='广州'")
        decision, _, result, report = self.plan_and_settle(12_000_000, staff=(0, 0))
        away = self.db.one(self.conn, "SELECT * FROM city_decisions WHERE city='深圳' AND round_no=5")
        self.assertGreater(away['agent_delta'], 0)
        away_sold = sum(row['sold'] for row in report['sales'] if row['city'] == '深圳')
        self.assertGreater(away_sold, 0)
        self.assertAlmostEqual(report['finance']['transport'], away_sold * 4000)
        self.assertGreater(result['net_profit'], 0)
        self.assertEqual(result['produced'], decision['production_volume'])

    def test_large_home_mi_can_win_against_a_funded_investment_rival(self):
        self.add_away_market()
        self.db.set_setting(self.conn, 'transport_cost', 30000)
        rival = self.conn.execute(
            "INSERT INTO companies(code,name,password_hash,home_city,cash,product_inventory,"
            "setup_submitted_at,created_at) VALUES('H','H','unused','广州',2000000000,150000,?,?)",
            (self.db.now_iso(), self.db.now_iso()),
        ).lastrowid
        self.conn.execute("INSERT INTO employee_cohorts(company_id,role,count,hire_round) VALUES(?,'worker',1,1)", (rival,))
        self.conn.execute("INSERT INTO agents(company_id,city,count) VALUES(?,'广州',3)", (rival,))
        self.conn.execute(
            "INSERT INTO decisions(company_id,round_no,worker_salary,engineer_salary,"
            "management_investment,quality_investment,submitted_at,is_draft) "
            "VALUES(?,5,3300,6400,10000000,1000000000,?,0)", (rival, self.db.now_iso()))
        self.conn.execute("INSERT INTO city_decisions(company_id,round_no,city,price) VALUES(?,5,'广州',25000)", (rival,))
        decision, city, result, report = self.plan_and_settle(50_000_000, staff=(0, 0))
        self.assertGreater(city['marketing_investment'], 1_000_000)
        self.assertAlmostEqual(report['finance']['marketing'], city['marketing_investment'])
        self.assertEqual(report['finance']['transport'], 0)
        self.assertGreater(result['net_profit'], 0)
        self.assertEqual(result['produced'], decision['production_volume'])
        away = self.db.one(self.conn, "SELECT * FROM city_decisions WHERE company_id=? AND city='深圳' AND round_no=5", (result['company_id'],))
        self.assertEqual(away['agent_delta'], 0)


if __name__ == "__main__":
    unittest.main()
