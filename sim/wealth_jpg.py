"""Portable, offline wealth-chart export using the same data and colors as the UI."""

from collections import defaultdict
from io import BytesIO
import math
import colorsys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).with_name('assets') / 'NotoSansCJKsc-Regular.otf'
REFERENCE_COLORS = (
    '#4bb1c3', '#efa527', '#beb680', '#559a7b', '#879b59',
    '#96951e', '#97337a', '#4d59db', '#d0bd42', '#ff591c',
    '#0094c8', '#bd50ad', '#c8da5d', '#ffd16c', '#25afc7',
    '#b666c1', '#48b4bf', '#efae32', '#a2ae63', '#509c78',
)


def wealth_series(records, team_order):
    """Rank every visible team while retaining every complete history."""
    grouped = defaultdict(list)
    for row in records:
        round_no, value = int(row['轮次']), float(row['净资产'])
        if round_no < 0 or not math.isfinite(value):
            raise ValueError('财富曲线数据无效。')
        grouped[str(row['队伍'])].append((round_no, value))
    if not grouped:
        raise ValueError('暂无可导出的财富曲线。')
    for points in grouped.values():
        points.sort()
    order = list(dict.fromkeys([*team_order, *grouped]))
    rank = sorted(grouped, key=lambda team: (-grouped[team][-1][1], order.index(team)))
    colors = list(REFERENCE_COLORS)
    for index in range(len(colors), len(rank)):
        rgb = colorsys.hls_to_rgb((index * .61803398875) % 1, .44 + .10 * (index % 2), .62)
        colors.append('#' + ''.join(f'{round(channel * 255):02x}' for channel in rgb))
    return [(team, grouped[team], colors[index]) for index, team in enumerate(rank)]


def wealth_axis_range(values):
    """Fit one linear scale to all histories, with readable ticks and padding.

    A wealth curve need not start at zero: forcing it hides changes when every
    team starts with substantial capital. Never discard a low-ranked outlier
    or reset the baseline per team. Constant histories get a symmetric range.
    """
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError('财富曲线数据无效。')
    lo, hi = min(values), max(values)
    span = hi - lo
    padding = span * .06 if span else max(1., abs(lo) * .04)
    lower, upper = lo - padding, hi + padding
    rough = (upper - lower) / 7
    magnitude = 10 ** math.floor(math.log10(rough))
    step = next(x * magnitude for x in (1, 2, 2.5, 5, 10) if x * magnitude >= rough)
    # Round the frame more finely than its grid. Rounding both bounds to a
    # full tick can add almost two empty intervals around a narrow history.
    quantum = step / 5
    return math.floor(lower / quantum) * quantum, math.ceil(upper / quantum) * quantum, step


def build_wealth_jpg(records, team_order, title='Business Simulation', total_rounds=0):
    """Render authorized records only; this function never reads the database."""
    series = wealth_series(records, team_order)
    width, height = 3200, 1800
    top, bottom = 145, 1595
    left = 280
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    small = ImageFont.truetype(str(FONT), 28)
    axis = ImageFont.truetype(str(FONT), 34)
    green, ink, grid = '#087a20', '#555555', '#d5d5cf'

    def fitted(text, maximum, size=25):
        face = ImageFont.truetype(str(FONT), size)
        if draw.textlength(text, font=face) <= maximum:
            return text, face
        while text and draw.textlength(text + '…', font=face) > maximum:
            text = text[:-1]
        return text + '…', face

    legend_entries = []
    for team, points, color in series[:20]:
        label, face = fitted(team, 360, 28)
        legend_entries.append((label, face, f'¥ {points[-1][1]:,.0f}', color))
    name_width = max(draw.textlength(label, font=face) for label, face, _, _ in legend_entries)
    amount_width = max(draw.textlength(amount, font=small) for _, _, amount, _ in legend_entries)
    # Fit the two columns to their actual text, with only a small gutter.
    legend_width = math.ceil(42 + name_width + 24 + amount_width)
    legend_x, legend_y, row_height = width - 50 - legend_width, 175, 46
    right = legend_x - 40

    title = ' '.join(str(title).split())[:120] or 'Business Simulation'
    prefix = 'Chart for Simulation:  '
    title_size = 45
    heading = ImageFont.truetype(str(FONT), title_size)
    while draw.textlength(prefix + title, font=heading) > width - 120 and title_size > 18:
        title_size -= 1
        heading = ImageFont.truetype(str(FONT), title_size)
    start = (width - draw.textlength(prefix + title, font=heading)) / 2
    draw.text((start, 45), prefix, font=heading, fill=ink)
    draw.text((start + draw.textlength(prefix, font=heading), 45), title, font=heading, fill=green)

    values = [v for _, points, _ in series for _, v in points]
    ymin, ymax, step = wealth_axis_range(values)
    first_tick = math.ceil(ymin / step) * step
    y_ticks = [first_tick + i * step for i in range(math.floor((ymax - first_tick) / step + 1e-9) + 1)]
    tick_labels = [f'{value:,.0f}' if step >= 1 else f'{value:,.2f}' for value in y_ticks]
    left = max(left, math.ceil(max(draw.textlength(label, font=small) for label in tick_labels)) + 150)
    last_round = max(r for _, points, _ in series for r, _ in points)
    # Keep the final points close to the ranking panel. Future empty rounds
    # are not part of the exported history.
    xmax = max(1, last_round) + .08

    def xy(round_no, value):
        return (left + round_no / xmax * (right - left), bottom - (value - ymin) / (ymax - ymin) * (bottom - top))

    draw.rectangle((left, top, right, bottom), fill='#fffef8')
    for value in y_ticks:
        y = xy(0, value)[1]
        draw.line((left, y, right, y), fill=grid, width=2)
        label = f'{value:,.0f}' if step >= 1 else f'{value:,.2f}'
        draw.text((left - 18, y), label, font=small, fill=ink, anchor='rm')
    ticks = sorted({0, last_round, *range(0, last_round + 1, max(1, math.ceil(last_round / 12)))})
    for r in ticks:
        x = xy(r, 0)[0]
        draw.line((x, top, x, bottom), fill=grid, width=2)
        draw.text((x, bottom + 19), str(r), font=small, fill=ink, anchor='mt')
    draw.rectangle((left, top, right, bottom), outline='#999b97', width=3)
    draw.text(((left + right) / 2, bottom + 77), 'Round', font=axis, fill=ink, anchor='mt')
    ylabel = Image.new('RGBA', (500, 80), (255, 255, 255, 0))
    ImageDraw.Draw(ylabel).text((250, 0), 'Net Assets (RMB)', font=axis, fill=ink, anchor='mt')
    ylabel = ylabel.rotate(90, expand=True)
    img.paste(ylabel, (40, (top + bottom - ylabel.height) // 2), ylabel)

    # Draw lower ranks first so the leading lines remain easy to follow.
    for _, points, color in reversed(series):
        coords = [xy(r, v) for r, v in points]
        if len(coords) > 1:
            draw.line(coords, fill=color, width=7, joint='curve')
        for x, y in coords:
            draw.ellipse((x-9, y-9, x+9, y+9), fill=color)

    draw.rectangle((legend_x-15, legend_y-12, legend_x+legend_width+12, legend_y+len(legend_entries)*row_height+4),
                   fill='#fffefb', outline='#cececa', width=2)
    for index, (label, face, amount, color) in enumerate(legend_entries):
        x, y = legend_x, legend_y + index * row_height
        draw.rectangle((x-1, y+8, x+27, y+36), fill='white', outline='#c5c8c3', width=2)
        draw.rectangle((x+3, y+12, x+23, y+32), fill=color)
        code, separator, name = label.partition(' · ')
        draw.text((x+42, y), code, font=face, fill=green)
        draw.text((x+42+draw.textlength(code,font=face), y), separator+name, font=face, fill=ink)
        draw.text((x+legend_width, y), amount, font=small, fill='#202020', anchor='rt')

    stream = BytesIO()
    img.save(stream, format='JPEG', quality=98, subsampling=0, dpi=(300, 300), optimize=True)
    return stream.getvalue()
