import sqlite3
import unittest
from unittest.mock import patch

from sim import bots


class CompletedFieldRecheckTests(unittest.TestCase):
    def connection(self):
        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        conn.executescript('''
            CREATE TABLE companies(id INTEGER PRIMARY KEY,is_bot INT,is_super_bot INT,cash REAL);
            CREATE TABLE decisions(company_id INT,round_no INT,version INT);
            CREATE TABLE city_decisions(company_id INT,round_no INT,price REAL);
            INSERT INTO companies VALUES(1,1,1,1000),(2,1,1,1000),(3,0,0,1000);
            INSERT INTO decisions VALUES(1,2,0),(2,2,0),(3,2,0);
            INSERT INTO city_decisions VALUES(1,2,200),(2,2,200),(3,2,200);
        ''')
        self.addCleanup(conn.close)
        return conn

    @staticmethod
    def versions(conn):
        return {row['company_id']: row['version'] for row in conn.execute('SELECT * FROM decisions')}

    def settlements(self, conn, round_no):
        version = self.versions(conn)
        # The first repair takes sales from a previously profitable peer.
        profits = {1: 100 if version[1] else -100,
                   2: 50 if version[2] else (-20 if version[1] else 20), 3: -500}
        return [dict(company_id=i, net_profit=p) for i, p in profits.items()]

    @staticmethod
    def reply(conn, round_no, super_mode, *, target_ids, **kwargs):
        for cid in target_ids:
            conn.execute('UPDATE decisions SET version=1 WHERE company_id=?', (cid,))
            conn.execute('UPDATE city_decisions SET price=100 WHERE company_id=?', (cid,))
        conn.commit()

    def test_rechecks_new_losses_after_each_reply_without_changing_humans_or_assets(self):
        conn = self.connection()
        with patch.object(bots, '_settle_bot_trial_results', self.settlements), \
                patch.object(bots, '_submit_bots', self.reply):
            self.assertEqual(bots._repair_super_draft_losses(conn, 2), 2)
        self.assertEqual(self.versions(conn), {1: 1, 2: 1, 3: 0})
        self.assertEqual([r[0] for r in conn.execute('SELECT cash FROM companies')], [1000]*3)
        self.assertEqual(conn.execute('SELECT price FROM city_decisions WHERE company_id=3').fetchone()[0], 200)

    def test_interruption_keeps_finished_reply_and_does_not_publish_partial_next_reply(self):
        conn = self.connection()
        def interrupted(trial, round_no, super_mode, *, target_ids, **kwargs):
            self.reply(trial, round_no, super_mode, target_ids=target_ids)
            if 2 in target_ids:
                raise RuntimeError('interrupted')
        with patch.object(bots, '_settle_bot_trial_results', self.settlements), \
                patch.object(bots, '_submit_bots', interrupted):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                bots._repair_super_draft_losses(conn, 2)
        self.assertEqual(self.versions(conn), {1: 1, 2: 0, 3: 0})
        self.assertEqual(conn.execute('SELECT price FROM city_decisions WHERE company_id=2').fetchone()[0], 200)

    def test_worse_reply_is_not_published(self):
        conn = self.connection()
        def adverse(trial, round_no):
            return [dict(company_id=i, net_profit=(-200 if self.versions(trial)[i] else -100))
                    for i in (1, 2, 3)]
        with patch.object(bots, '_settle_bot_trial_results', adverse), \
                patch.object(bots, '_submit_bots', self.reply):
            self.assertEqual(bots._repair_super_draft_losses(conn, 2), 0)
        self.assertEqual(self.versions(conn), {1: 0, 2: 0, 3: 0})

    def test_one_initial_loss_can_trigger_a_long_chain_of_peer_replies(self):
        conn = self.connection()
        for cid in range(4, 16):
            conn.execute('INSERT INTO companies VALUES(?,1,1,1000)', (cid,))
            conn.execute('INSERT INTO decisions VALUES(?,2,0)', (cid,))
            conn.execute('INSERT INTO city_decisions VALUES(?,2,200)', (cid,))
        conn.commit()
        ids = [1, 2, *range(4, 16)]
        def cascading(trial, round_no):
            versions = self.versions(trial)
            next_id = next((cid for cid in ids if versions[cid] == 0), None)
            return [dict(company_id=cid, net_profit=-100 if cid == next_id else 50)
                    for cid in [*ids, 3]]
        with patch.object(bots, '_settle_bot_trial_results', cascading), \
                patch.object(bots, '_submit_bots', self.reply):
            self.assertEqual(bots._repair_super_draft_losses(conn, 2), len(ids))
        self.assertTrue(all(self.versions(conn)[cid] == 1 for cid in ids))

    def test_explicit_sacrificial_attacker_is_excluded(self):
        conn = self.connection()
        with patch.object(bots, '_settle_bot_trial_results', self.settlements), \
                patch.object(bots, '_submit_bots', self.reply) as reply:
            self.assertEqual(bots._repair_super_draft_losses(conn, 2, {1}), 0)
        self.assertEqual(self.versions(conn), {1: 0, 2: 0, 3: 0})


if __name__ == '__main__':
    unittest.main()
