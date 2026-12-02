import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sim import db, engine


class OpeningLoanTests(unittest.TestCase):
    def test_home_choice_compares_full_opening_loan_and_factory_cost(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(db,'DB_PATH',Path(directory)/'homes.db'),patch.object(db,'LOCAL_BOT_ONLY',True):
            db.init_db()
            with db.connect() as conn:
                db.set_setting(conn,'initial_cash',1_000_000)
                for key in ('component_workers','component_hours','product_engineers','product_hours','components_per_product'):
                    db.set_setting(conn,key,1)
                conn.execute('UPDATE market_config SET home_enabled=0')
                for city,material,loan in (('广州',100,0),('成都',150,5_000_000),('无锡',200,0)):
                    conn.execute('UPDATE market_config SET home_enabled=1,max_loan=?,worker_initial_salary=1000,engineer_initial_salary=1000,component_material=?,product_material=?,component_storage=10,product_storage=10 WHERE city=?',
                                 (loan,material,material,city))
                self.assertEqual(db.ranked_bot_home_cities(conn),['成都','广州'])
                conn.execute("UPDATE market_config SET max_loan=0 WHERE city='成都'")
                self.assertEqual(db.ranked_bot_home_cities(conn),['广州'])
                from sim.ai_training import configure_ai_training_roster
                configure_ai_training_roster(conn,0,0,6)
                self.assertEqual([row['home_city'] for row in db.all_rows(conn,'SELECT DISTINCT home_city FROM companies')],['广州'])
    def test_test_and_first_round_ignore_assets_and_threshold(self):
        for round_no in (-1,0,1):
            for assets in (-1_000_000,0,500_000,100_000_000):
                with self.subTest(round=round_no,assets=assets):
                    cap=engine.loan_ceiling_for_round(round_no,{'max_loan':2_400_000},99_000_000)
                    self.assertEqual(engine.available_loan_limit(assets,150_000_000,0,cap,round_no=round_no),2_400_000)

    def test_second_round_retains_assets_formula_floor_and_global_cap(self):
        for round_no in (2,3,7):
            cap=engine.loan_ceiling_for_round(round_no,{'max_loan':2_400_000},10_000_000)
            self.assertEqual(cap,10_000_000)
            self.assertEqual(engine.available_loan_limit(3_000_000,15_000_000,0,cap,round_no=round_no),2_000_000)
            self.assertEqual(engine.available_loan_limit(-1,15_000_000,100_000,cap,round_no=round_no),100_000)
            self.assertEqual(engine.available_loan_limit(30_000_000,15_000_000,0,cap,round_no=round_no),10_000_000)

    def test_preview_and_actual_settlement_use_home_cap_before_round_two(self):
        for round_no in (-1,1,2):
            with self.subTest(round=round_no),tempfile.TemporaryDirectory() as directory:
                with patch.object(db,'DB_PATH',Path(directory)/'test.db'),patch.object(db,'LOCAL_BOT_ONLY',True):
                    db.init_db()
                    with db.connect() as conn:
                        db.set_setting(conn,'loan_asset_threshold',100_000_000)
                        db.set_setting(conn,'global_max_loan',9_000_000)
                        conn.execute('DELETE FROM rounds')
                        conn.execute("INSERT INTO rounds(round_no,status) VALUES(?,'open')",(round_no,))
                        ids={}
                        for city,cap in (('广州',2_400_000),('成都',1_000_000)):
                            conn.execute('UPDATE market_config SET max_loan=? WHERE city=?',(cap,city))
                            cursor=conn.execute('INSERT INTO companies(code,name,password_hash,home_city,cash,setup_submitted_at,created_at) VALUES(?,?,?, ?,1000000,?,?)',
                                (city,city,'unused',city,db.now_iso(),db.now_iso()))
                            cid=int(cursor.lastrowid);ids[cid]=cap if round_no<=1 else 90_000
                            conn.execute('INSERT INTO decisions(company_id,round_no,loan_change,worker_salary,engineer_salary,submitted_at) VALUES(?,?,99000000,3300,6400,?)',
                                         (cid,round_no,db.now_iso()))
                        preview=engine.preview_round_operations(conn,round_no)
                        for cid,cap in ids.items():
                            self.assertEqual(preview[cid]['cash_pre_sales'],1_000_000+cap)
                        engine.settle_round(conn,round_no)
                        for cid,cap in ids.items():
                            report=json.loads(db.one(conn,'SELECT report_json FROM results WHERE company_id=? AND round_no=?',(cid,round_no))['report_json'])
                            self.assertEqual(report['finance']['loan_limit'],cap)
                            self.assertEqual(report['finance']['loan_change'],cap)
