import math
import sqlite3
import unittest
from unittest.mock import patch
from sim import bots


class RelativeCompetitionTests(unittest.TestCase):
    def select(self, candidates):
        return bots._select_empirical_super_candidate(
            candidates, 0, tactical_price_allowed=True, relative_competition=True,
            race_for_first=True, contest_market=True, peer_field=True)

    def test_profitable_plan_beats_deliberate_loss_even_if_relative_gap_improves(self):
        passive = dict(predicted_profit=10e6, relative_profit=-10e6, predicted_sold=100)
        attack = dict(predicted_profit=-1e6, relative_profit=3e6, predicted_sold=80)
        self.assertIs(self.select([passive, attack]), passive)

    def test_no_own_profit_floor_and_tie_prefers_own_profit(self):
        loss = dict(predicted_profit=-1e6, relative_profit=2e6)
        less_loss = dict(predicted_profit=-.5e6, relative_profit=2e6)
        self.assertIs(self.select([loss, less_loss]), less_loss)

    def connection(self):
        conn=sqlite3.connect(':memory:');conn.row_factory=sqlite3.Row
        conn.executescript('''
          CREATE TABLE companies(id INTEGER PRIMARY KEY,is_bot INT,is_super_bot INT,is_disruptor_bot INT);
          CREATE TABLE decisions(company_id INT,round_no INT,is_draft INT,submitted_at TEXT,version INT);
          CREATE TABLE city_decisions(company_id INT,round_no INT,price REAL);
          CREATE TABLE results(company_id INT,round_no INT);
          INSERT INTO companies VALUES(1,1,1,0),(2,1,1,0),(3,0,0,0);
          INSERT INTO decisions VALUES(1,4,1,'saved',0),(2,4,0,'saved',0),(3,4,0,'saved',0);
          INSERT INTO city_decisions VALUES(1,4,200),(2,4,200),(3,4,200);
        ''')
        self.addCleanup(conn.close);return conn

    @staticmethod
    def reply(conn, round_no, super_mode, *, target_ids, **kwargs):
        for cid in target_ids:
            conn.execute('UPDATE decisions SET version=1 WHERE company_id=?',(cid,))
            conn.execute('UPDATE city_decisions SET price=150 WHERE company_id=?',(cid,))

    def run_case(self, after):
        conn=self.connection()
        def settle(db, round_no):
            changed=db.execute('SELECT version FROM decisions WHERE company_id=1').fetchone()[0]
            profits=after if changed else (10e6,20e6,0)
            return [dict(company_id=i+1,net_profit=p,net_assets=100e6+p) for i,p in enumerate(profits)]
        with patch.object(bots,'_settle_bot_trial_results',settle), patch.object(bots,'_submit_bots',self.reply):
            accepted=bots._recheck_super_relative_competition(conn,4)
        return accepted,conn

    def test_exact_check_accepts_lower_own_profit_when_relative_result_improves(self):
        count,conn=self.run_case((9e6,-2e6,-3e6))
        self.assertEqual(count,1)
        self.assertEqual(list(conn.execute('SELECT version FROM decisions WHERE company_id=1').fetchone()),[1])
        self.assertEqual([r[0] for r in conn.execute('SELECT version FROM decisions WHERE company_id>1')],[0,0])

    def test_checks_strongest_remaining_rival_not_target_damage(self):
        count,conn=self.run_case((1e6,-20e6,15e6))
        self.assertEqual(count,0)
        self.assertEqual(conn.execute('SELECT version FROM decisions WHERE company_id=1').fetchone()[0],0)

    def test_higher_own_profit_can_still_worsen_relative_position(self):
        count,_=self.run_case((11e6,30e6,0))
        self.assertEqual(count,0)

    def test_phase_switch_includes_this_round_visible_demand_not_only_last_round(self):
        for sold,accepted in ((20,0),(98,0),(100,1)):
            with self.subTest(current_sold=sold):
                conn=self.connection()
                conn.executescript("CREATE TABLE market_config(city TEXT); INSERT INTO market_config VALUES('A');"
                    "CREATE TABLE market_round_stats(city TEXT,round_no INT,market_size REAL,player_total_volume REAL);"
                    "INSERT INTO market_round_stats VALUES('A',3,100,20);")
                def settle(database,round_no):
                    changed=database.execute('SELECT version FROM decisions WHERE company_id=1').fetchone()[0]
                    return [dict(company_id=i,net_profit=p,net_assets=100e6) for i,p in enumerate(
                        (9e6,5e6,0) if changed else (10e6,20e6,0),1)]
                forecast=dict(inputs=dict(markets=[dict(city='A',market_size=100)]),
                              companies={1:dict(sold_units={'A':sold})})
                with patch.object(bots,'_settle_bot_trial_results',settle),patch.object(bots,'_submit_bots',self.reply), \
                     patch.object(bots,'_forecast_submitted_market',return_value=forecast):
                    self.assertEqual(bots._recheck_super_relative_competition(conn,4),accepted)

    def test_completed_round_is_untouched(self):
        conn=self.connection();conn.execute('INSERT INTO results VALUES(1,4)')
        with patch.object(bots,'_settle_bot_trial_results',side_effect=AssertionError('settled history')):
            self.assertEqual(bots._recheck_super_relative_competition(conn,4),0)

    def test_loss_review_does_not_silently_skip_the_fifth_and_sixth_affected_bot(self):
        conn=self.connection()
        conn.execute('DELETE FROM companies');conn.execute('DELETE FROM decisions')
        conn.execute('DELETE FROM city_decisions')
        for cid in range(1,7):
            conn.execute('INSERT INTO companies VALUES(?,1,1,0)',(cid,))
            conn.execute("INSERT INTO decisions VALUES(?,4,1,'saved',0)",(cid,))
            conn.execute('INSERT INTO city_decisions VALUES(?,4,200)',(cid,))
        calls=[]
        def respond(trial,round_no,super_mode,*,target_ids,**kwargs):
            calls.append(next(iter(target_ids)))
            # The first pass leaves these exposed; all six must be eligible
            # for a later profitable repair, rather than only four of them.
            if len(calls)>6:
                self.reply(trial,round_no,super_mode,target_ids=target_ids)
        def settle(database,round_no):
            return [dict(company_id=r['company_id'],net_profit=1e6 if r['version'] else -1e6,
                         net_assets=10e6) for r in database.execute('SELECT * FROM decisions')]
        with patch.object(bots,'_settle_bot_trial_results',settle),patch.object(bots,'_submit_bots',respond):
            self.assertEqual(bots._recheck_super_relative_competition(conn,4),6)
        self.assertTrue(all(row['version']==1 for row in conn.execute('SELECT version FROM decisions')))

    def test_interrupted_search_cannot_publish_partial_trial(self):
        conn=self.connection()
        def interrupt(trial,*args,**kwargs):
            self.reply(trial,*args,**kwargs)
            raise RuntimeError('interrupted')
        with patch.object(bots,'_settle_bot_trial_results',return_value=[dict(company_id=1,net_profit=10),dict(company_id=2,net_profit=20)]),patch.object(bots,'_submit_bots',interrupt):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                bots._recheck_super_relative_competition(conn,4)
        self.assertEqual(conn.execute('SELECT version FROM decisions WHERE company_id=1').fetchone()[0],0)

if __name__=='__main__': unittest.main()

class RelativePipelineTests(unittest.TestCase):
    connection = RelativeCompetitionTests.connection
    def test_complete_field_uses_relative_replies_even_in_early_mixed_game(self):
        conn=self.connection()
        with patch.object(bots,'get_setting',side_effect=lambda conn,key,default:default), \
             patch.object(bots,'_recheck_super_relative_competition',return_value=1) as relative, \
             patch.object(bots,'_repair_super_draft_losses',side_effect=AssertionError('own-profit repair')), \
             patch.object(bots,'_forecast_submitted_market',side_effect=AssertionError('quota forecast')):
            bots._rebalance_super_bot_production(conn,1,[])
        relative.assert_called_once_with(conn,1)
