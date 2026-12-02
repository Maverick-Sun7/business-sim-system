import sqlite3
import unittest
from unittest.mock import patch

from sim import bots


class GrowthRecheckTests(unittest.TestCase):
    def connection(self):
        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        conn.executescript('''
            CREATE TABLE companies(id INTEGER PRIMARY KEY,is_bot INT,is_super_bot INT,
                                   is_disruptor_bot INT,cash REAL);
            CREATE TABLE decisions(company_id INT,round_no INT,is_draft INT,
                                   submitted_at TEXT,loan_change REAL,version INT);
            CREATE TABLE city_decisions(company_id INT,round_no INT,price REAL);
            CREATE TABLE results(company_id INT,round_no INT);
            INSERT INTO companies VALUES(1,1,1,0,1000),(2,1,1,0,1000),(3,0,0,0,1000);
            INSERT INTO decisions VALUES(1,4,1,'saved',0,0),(2,4,1,'saved',0,0),
                                        (3,4,0,'saved',0,0);
            INSERT INTO city_decisions VALUES(1,4,200),(2,4,200),(3,4,200);
        ''')
        self.addCleanup(conn.close)
        return conn

    @staticmethod
    def versions(conn):
        return {r['company_id']: r['version'] for r in conn.execute('SELECT * FROM decisions')}

    def operations(self, conn, round_no):
        versions = self.versions(conn)
        return {cid: dict(available=10, cash_pre_sales=50 if version else 800)
                for cid, version in versions.items()}

    def settle(self, conn, round_no):
        versions = self.versions(conn)
        return [dict(company_id=cid, sold=10, net_profit=100 if v else 20)
                for cid, v in versions.items()]

    @staticmethod
    def reply(conn, round_no, super_mode, *, target_ids, **kwargs):
        for cid in target_ids:
            conn.execute('UPDATE decisions SET version=1 WHERE company_id=?', (cid,))
            conn.execute('UPDATE city_decisions SET price=150 WHERE company_id=?', (cid,))

    def run_recheck(self, conn, reply=None, settle=None):
        with patch.object(bots, 'preview_round_operations', self.operations), \
                patch.object(bots, '_counter_production_offer', return_value=(1,)), \
                patch.object(bots, '_settle_bot_trial_results', settle or self.settle), \
                patch.object(bots, '_submit_bots', reply or self.reply):
            return bots._recheck_super_growth_opportunities(conn, 4)

    def test_profitable_cash_rich_sellouts_reply_without_changing_humans_or_assets(self):
        conn = self.connection()
        self.assertEqual(self.run_recheck(conn), 2)
        self.assertEqual(self.versions(conn), {1: 1, 2: 1, 3: 0})
        self.assertEqual([r[0] for r in conn.execute('SELECT cash FROM companies')], [1000]*3)
        self.assertEqual(conn.execute('SELECT price FROM city_decisions WHERE company_id=3').fetchone()[0], 200)

    def test_rejects_higher_sales_with_lower_profit(self):
        conn = self.connection()
        def adverse(trial, round_no):
            return [dict(company_id=cid, sold=100 if v else 10, net_profit=5 if v else 20)
                    for cid, v in self.versions(trial).items()]
        self.assertEqual(self.run_recheck(conn, settle=adverse), 0)
        self.assertEqual(self.versions(conn), {1: 0, 2: 0, 3: 0})

    def test_interruption_keeps_completed_draft_and_rejects_partial_next(self):
        conn = self.connection()
        def interrupted(trial, round_no, super_mode, *, target_ids, **kwargs):
            self.reply(trial, round_no, super_mode, target_ids=target_ids)
            if 1 in target_ids:
                raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_recheck(conn, reply=interrupted)
        self.assertEqual(self.versions(conn), {1: 0, 2: 1, 3: 0})

    def test_saturated_market_does_not_require_global_free_capacity(self):
        conn = self.connection()
        with patch.object(bots, '_all_markets_near_capacity', return_value=True):
            self.assertEqual(self.run_recheck(conn), 2)

    def test_existing_surplus_or_fully_deployed_cash_does_not_force_expansion(self):
        conn = self.connection()
        def stocked(trial, round_no):
            return [dict(company_id=cid, sold=1, net_profit=20) for cid in (1, 2, 3)]
        self.assertEqual(self.run_recheck(conn, settle=stocked), 0)
        self.assertEqual(self.versions(conn), {1: 0, 2: 0, 3: 0})

    def test_earlier_profitable_responder_can_reply_to_later_competition(self):
        conn = self.connection()
        def operations(trial, round_no):
            versions = self.versions(trial)
            return {cid: dict(available=10, cash_pre_sales=800 if v < 2 else 50)
                    for cid, v in versions.items()}
        def settle(trial, round_no):
            versions = self.versions(trial)
            return [dict(company_id=cid, sold=10, net_profit=20 + v*80
                         - (30 if cid == 2 and versions[1] > v else 0))
                    for cid, v in versions.items()]
        def reply(trial, round_no, super_mode, *, target_ids, **kwargs):
            for cid in target_ids:
                trial.execute('UPDATE decisions SET version=version+1 WHERE company_id=?', (cid,))
        with patch.object(bots, 'preview_round_operations', operations), \
                patch.object(bots, '_counter_production_offer', return_value=(1,)), \
                patch.object(bots, '_settle_bot_trial_results', settle), \
                patch.object(bots, '_submit_bots', reply):
            self.assertEqual(bots._recheck_super_growth_opportunities(conn, 4), 4)
        self.assertEqual(self.versions(conn), {1: 2, 2: 2, 3: 0})


if __name__ == '__main__':
    unittest.main()
