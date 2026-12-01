from io import BytesIO

from PIL import Image
import pytest

from sim.fortune_jpg import build_fortune_jpg


@pytest.mark.parametrize('value,name', [(498787917, 'LUMOSPHERE'), (-420863, '中文队名' * 18)])
def test_personal_poster_is_high_resolution_jpeg_and_filters_other_teams(value, name, monkeypatch):
    captured = []
    from sim.wealth_jpg import build_wealth_jpg
    def capture(records, *args):
        captured.extend(records)
        return build_wealth_jpg(records, *args)
    monkeypatch.setattr('sim.fortune_jpg.build_wealth_jpg', capture)
    rows = [{'队伍': 'own', '轮次': 0, '净资产': 3000000},
            {'队伍': 'other', '轮次': 1, '净资产': 9999999999999},
            {'队伍': 'own', '轮次': 1, '净资产': value}]
    result = build_fortune_jpg(rows, 'own', name, 5, '中文比赛')
    assert {r['队伍'] for r in captured} == {'own'}
    with Image.open(BytesIO(result)) as image:
        assert image.format == 'JPEG'
        assert image.mode == 'RGB'
        assert image.width == 2560 and image.height > 3500
        assert image.info['dpi'] == (300, 300)
        r,g,b = image.getpixel((10,10))
        assert r > 170 and g < 40 and b < 40
        image.verify()


def test_missing_team_and_invalid_rank_fail_clearly():
    with pytest.raises(ValueError):
        build_fortune_jpg([], 'missing', 'Name', 1)
    with pytest.raises(ValueError):
        build_fortune_jpg([{'队伍':'own', '轮次':1, '净资产':0}], 'own', 'Name', 0)
