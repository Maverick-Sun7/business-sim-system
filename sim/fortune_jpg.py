"""Offline personalized fortune posters, composed from authorized chart records."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sim.wealth_jpg import FONT, build_wealth_jpg, wealth_series

TEMPLATE = Path(__file__).with_name('assets') / 'fortune-template.png'


def build_fortune_jpg(records, team, company_name, rank, title='Business Simulation'):
    """Render only the selected team's history; never query other players here."""
    own_records = [row for row in records if str(row['队伍']) == str(team)]
    series = wealth_series(own_records, [team])
    if int(rank) < 1:
        raise ValueError('名次必须为正整数。')
    performance = series[0][1][-1][1]
    with Image.open(TEMPLATE) as source:
        width = 2560
        height = round(source.height * width / source.width)
        poster = source.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(poster)

    def write(text, x, y, available, size):
        text = ' '.join(str(text).split())
        face = ImageFont.truetype(str(FONT), size)
        while draw.textlength(text, font=face) > available and size > 30:
            size -= 1
            face = ImageFont.truetype(str(FONT), size)
        if draw.textlength(text, font=face) > available:
            while text and draw.textlength(text + '…', font=face) > available:
                text = text[:-1]
            text += '…'
        draw.text((round(x * width), round(y * height)), text, font=face, fill='#111111')

    for label, value, x, available in (
        ('COMPANY NAME:', company_name, .115, .24),
        ('PERFORMANCE:', f'¥{performance:,.0f}', .425, .215),
        ('RANKING:', str(int(rank)), .71, .19),
    ):
        write(label, x, .071, available * width, 43)
        write(value, x, .099, available * width, 52)

    chart = Image.open(BytesIO(build_wealth_jpg(own_records, [team], title))).convert('RGB')
    # The reusable artwork has a clean monitor screen. Center the full chart
    # inside it without cropping axes, legend, or data points.
    box = (round(.180 * width), round(.376 * height), round(.820 * width), round(.639 * height))
    scale = min((box[2] - box[0]) / chart.width, (box[3] - box[1]) / chart.height)
    chart = chart.resize((round(chart.width * scale), round(chart.height * scale)), Image.Resampling.LANCZOS)
    poster.paste(chart, (box[0] + (box[2] - box[0] - chart.width) // 2,
                        box[1] + (box[3] - box[1] - chart.height) // 2))
    result = BytesIO()
    poster.save(result, format='JPEG', quality=98, subsampling=0, dpi=(300, 300), optimize=True)
    return result.getvalue()
