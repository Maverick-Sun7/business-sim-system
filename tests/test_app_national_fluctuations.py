import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from sim import db
from sim.fluctuations import save_plans, prepare_round


class NationalFluctuationAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / 'ui.db'
        for guard in (patch.dict(os.environ, {'SIM_DB_PATH': str(path)}), patch.object(db, 'DB_PATH', path)):
            guard.start(); self.addCleanup(guard.stop)
        db.init_db()
        with db.connect() as conn:
            self.cid = db.one(conn, 'SELECT id FROM companies ORDER BY id LIMIT 1')[0]
            conn.execute("UPDATE companies SET home_city='广州',cash=50000000,setup_submitted_at=? WHERE id=?", (db.now_iso(), self.cid))
            db.set_setting(conn,'national_fluctuations_enabled',1)
            db.set_setting(conn,'global_max_loan',10000000)
            save_plans(conn,[dict(round_no=2,kind='loan',direction=-1),dict(round_no=3,kind='salary',direction=1)])
        self.app_path = str(Path(__file__).resolve().parents[1]/'app.py')

    def app(self, role):
        app=AppTest.from_file(self.app_path,default_timeout=30)
        app.session_state['auth']={'role':role, **({'company_id':self.cid} if role=='player' else {})}
        return app

    def test_kds_switch_and_private_schedule_render(self):
        admin=self.app('admin').run()
        admin.sidebar.radio[0].set_value('KDS 设置').run()
        self.assertFalse(admin.exception, [e.message for e in admin.exception])
        self.assertTrue(any('启用国赛波动' in item.label and item.value for item in admin.toggle))
        self.assertTrue(any(item.label=='国赛波动计划（仅管理员可见）' for item in admin.expander))
        self.assertTrue(any('工资只波动 avg' in item.value for item in admin.caption))
        player=self.app('player')
        player.session_state['player_navigation']='规则'
        player.run()
        self.assertFalse(player.exception)
        self.assertFalse(any('仅管理员可见' in item.label for item in player.expander))
        self.assertFalse(any('national_fluctuation_plan_editor' in (item.key or '') for item in player.get('data_editor')))

    def test_actual_current_loan_is_visible_and_admin_draw_is_locked(self):
        with db.connect() as conn:
            conn.execute('DELETE FROM rounds')
            conn.execute("INSERT INTO rounds(round_no,status,starts_at) VALUES(2,'open',?)",(db.now_iso(),))
            prepare_round(conn,2)
        player=self.app('player')
        player.session_state['player_navigation']='决策'
        player.run()
        self.assertFalse(player.exception,[e.message for e in player.exception])
        loan=player.number_input(key=f'player_decision_draft:{self.cid}:2:loan_change')
        self.assertEqual(loan.max,9_000_000)
        loan.set_value(9_000_000.).run()
        self.assertFalse(player.exception)
        admin=self.app('admin').run()
        admin.sidebar.radio[0].set_value('回合控制').run()
        self.assertFalse(admin.exception,[e.message for e in admin.exception])
        draw=next(item.value for item in admin.dataframe if '实际波动' in item.value.columns)
        self.assertEqual(draw.iloc[0]['实际波动'],'最高贷款波动')
        self.assertEqual(draw.iloc[0]['涨跌'],'-10%')

    def test_switching_preset_discards_stale_wave_editor_patches(self):
        admin = self.app('admin').run()
        admin.sidebar.radio[0].set_value('KDS 设置').run()
        old_key = next(k for k in admin.session_state._state.filtered_state if k.startswith('national_fluctuation_plan_editor'))
        admin.session_state[old_key] = {'edited_rows': {1: {'波动类型': '成本波动'}}, 'added_rows': [], 'deleted_rows': []}
        with db.connect() as conn:
            conn.execute('UPDATE companies SET home_city=NULL')
            conn.execute('DELETE FROM agents')
        with db.connect() as conn:
            db.apply_kds_preset(conn, '2024 Allstar（国赛版：培训、运输与波动）')
        admin.run()
        self.assertFalse(admin.exception, [e.message for e in admin.exception])
        editor = next(item.value for item in admin.dataframe if '波动类型' in item.value.columns)
        self.assertTrue(all(value == '默认安排' for value in editor['波动类型']))
        admin.button(key='FormSubmitter:national_fluctuation_plan-保存未来回合波动计划').click().run()
        self.assertFalse(admin.exception, [e.message for e in admin.exception])
        with db.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM fluctuation_plans').fetchone()[0], 0)
