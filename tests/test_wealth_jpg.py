from io import BytesIO
import math

from PIL import Image
import pytest

from sim.wealth_jpg import REFERENCE_COLORS, build_wealth_jpg, wealth_series


def test_latest_result_orders_legend_using_reference_palette():
    records = [{'队伍':'C01 · 中文','轮次':2,'净资产':-100},
               {'队伍':'C02 · Leader','轮次':1,'净资产':20},
               {'队伍':'C01 · 中文','轮次':1,'净资产':99}]
    ordered = wealth_series(records, ['C01 · 中文','C02 · Leader'])
    assert [r[0] for r in ordered] == ['C02 · Leader','C01 · 中文']
    assert ordered[1][1] == [(1,99),(2,-100)]
    assert [r[2] for r in ordered] == list(REFERENCE_COLORS[:2])


@pytest.mark.parametrize('teams,value', [(1,0),(2,-10_000_000),(25,1_040_537_545),(300,1_000_000)])
def test_portable_jpeg_covers_zero_negative_large_and_many_teams(teams,value):
    names = [f'C{i:03} · 中文队名' for i in range(teams)]
    records = [{'队伍':name,'轮次':r,'净资产':15_000_000 if r == 0 else value+i} for i,name in enumerate(names) for r in range(3)]
    jpg = build_wealth_jpg(records,names,'测试赛 · Allstar',6)
    with Image.open(BytesIO(jpg)) as image:
        assert image.format == 'JPEG'
        assert image.mode == 'RGB'
        assert image.size == (3200, 1800)
        assert image.info['dpi'] == (300,300)
        assert image.getpixel((0,0)) == (255,255,255)
        image.verify()


def test_empty_and_nonfinite_values_are_not_exported():
    with pytest.raises(ValueError):
        build_wealth_jpg([],[])
    with pytest.raises(ValueError):
        build_wealth_jpg([{'队伍':'A','轮次':1,'净资产':math.nan}],['A'])


def test_all_teams_use_latest_values_and_include_their_full_history():
    names = [f'C{i}' for i in range(25)]
    records = [{'队伍':name,'轮次':r,'净资产':100-i if r == 0 else i} for i,name in enumerate(names) for r in range(3)]
    selected = wealth_series(records,names)
    assert len(selected) == 25
    assert [r[0] for r in selected] == names[::-1]
    assert len({r[2] for r in selected}) == 25
    assert all(len(r[1]) == 3 for r in selected)


def test_every_curve_is_drawn_but_only_twenty_rank_labels_are_printed(monkeypatch):
    from PIL import ImageDraw
    labels, line_colors = [], set()
    text_method, line_method = ImageDraw.ImageDraw.text, ImageDraw.ImageDraw.line
    def text_spy(self, xy, text, *args, **kwargs):
        labels.append(str(text))
        return text_method(self, xy, text, *args, **kwargs)
    def line_spy(self, xy, *args, **kwargs):
        if kwargs.get('joint') == 'curve':
            line_colors.add(kwargs.get('fill'))
        return line_method(self, xy, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, 'text', text_spy)
    monkeypatch.setattr(ImageDraw.ImageDraw, 'line', line_spy)
    names = [f'T{i:02}' for i in range(25)]
    records = [{'队伍':team,'轮次':r,'净资产':1000 if r == 0 else i * 100}
               for i,team in enumerate(names) for r in range(2)]
    series = wealth_series(records, names)
    build_wealth_jpg(records, names)
    assert {team for team in names if team in labels} == set(names[5:])
    assert {color for _,_,color in series} <= line_colors
