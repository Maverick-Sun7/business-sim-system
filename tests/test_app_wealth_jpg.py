from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from sim import db
from sim.engine import settle_round
from sim.wealth_jpg import build_wealth_jpg


def test_download_uses_visible_curve_data_and_editable_title(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', tmp_path / 'wealth.db')
    db.init_db()
    with db.connect() as conn:
        conn.execute("UPDATE companies SET home_city='广州',setup_submitted_at=?", (db.now_iso(),))
        conn.execute("UPDATE rounds SET status='open'")
        own = db.one(conn, 'SELECT id,code,name FROM companies ORDER BY id LIMIT 1')
        for round_no in (1,2):
            conn.execute('INSERT INTO decisions(company_id,round_no,worker_salary,engineer_salary,submitted_at) SELECT id,?,3300,6400,? FROM companies', (round_no,db.now_iso()))
            settle_round(conn, round_no)
            if round_no == 1:
                db.open_next_round(conn,1,30)
    captured = []

    def capture(*args):
        if len(args) == 4:  # The poster also invokes the shared chart renderer.
            captured.append(args)
        return build_wealth_jpg(*args)

    path = str(Path(__file__).resolve().parents[1] / 'app.py')
    with patch('sim.wealth_jpg.build_wealth_jpg', side_effect=capture):
        admin = AppTest.from_file(path,default_timeout=30)
        admin.session_state['auth'] = {'role':'admin'}
        admin.run()
        admin.sidebar.radio[0].set_value('财富曲线').run()
        assert not admin.exception
        download = next(b for b in admin.get('download_button') if b.proto.label == '下载财富曲线 JPG')
        assert download.proto.url and not download.proto.disabled
        assert max(r['轮次'] for r in captured[-1][0]) == 2
        assert len({r['队伍'] for r in captured[-1][0]}) == 4
        admin.text_input(key='wealth_jpg_title').set_value('中文测试赛').run()
        assert not admin.exception
        assert captured[-1][2] == '中文测试赛'

        # Exercise the existing player-filtered renderer without adding a new
        # player navigation entry (the current wealth page is admin-only).
        player = AppTest.from_string(f'''
from app import render_wealth
from sim import db
with db.connect() as conn:
    company = db.one(conn, 'SELECT * FROM companies WHERE id=?', ({own['id']},))
render_wealth(company)
''',default_timeout=30)
        player.run()
        assert not player.exception
        assert any(b.proto.label == '下载财富曲线 JPG' for b in player.get('download_button'))
        visible = captured[-1][0]
        assert max(r['轮次'] for r in visible) == 1
        assert {r['队伍'] for r in visible} == {f"{own['code']} · {own['name']}"}


def test_personal_download_uses_only_own_released_history_and_matching_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DB_PATH', tmp_path / 'poster.db')
    db.init_db()
    with db.connect() as conn:
        conn.execute("UPDATE companies SET home_city='广州',setup_submitted_at=?", (db.now_iso(),))
        conn.execute("UPDATE rounds SET status='open'")
        own = db.one(conn, 'SELECT id,code,name FROM companies ORDER BY id LIMIT 1')
        for round_no in (1,2):
            conn.execute('INSERT INTO decisions(company_id,round_no,worker_salary,engineer_salary,submitted_at) SELECT id,?,3300,6400,? FROM companies', (round_no,db.now_iso()))
            settle_round(conn, round_no)
            if round_no == 1:
                db.open_next_round(conn,1,30)
    captured = []
    def capture(*args):
        captured.append(args)
        return b'poster-test-bytes'
    with patch('sim.fortune_jpg.build_fortune_jpg', side_effect=capture):
        player = AppTest.from_string(f'''
from app import render_personal_fortune
from sim import db
with db.connect() as conn:
    company = db.one(conn, 'SELECT * FROM companies WHERE id=?', ({own['id']},))
render_personal_fortune(company)
''', default_timeout=30).run()
        assert not player.exception
        download = next(b for b in player.get('download_button') if b.proto.label == '下载个人财富海报 JPG')
        assert download.proto.url
        records, team, name, rank, title = captured[-1]
        assert {r['队伍'] for r in records} == {f"{own['code']} · {own['name']}"}
        assert {r['轮次'] for r in records} == {0,1}
        with db.connect() as conn:
            from app import rank_rows
            expected = next(r['rank'] for r in rank_rows(conn,1) if r['id'] == own['id'])
        assert rank == expected
