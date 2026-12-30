import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'output/eda/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NUM = ROOT / 'output/numbers'
OUT = ROOT / 'output/eda_deep_dive'
OUT.mkdir(parents=True, exist_ok=True)

RED, DARK, PINK, GREY, INK = '#e50010', '#b71932', '#f6d6d8', '#c9c3bb', '#1a1817'
plt.rcParams.update({
    'font.family': ['Leelawadee UI', 'Tahoma', 'DejaVu Sans'],
    'font.size': 22, 'axes.edgecolor': GREY, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def read(name):
    with (NUM / f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fig():
    return plt.subplots(figsize=(10.5, 6.42), dpi=100)


def save(f, name):
    f.tight_layout(pad=0.6)
    f.savefig(OUT / name)
    plt.close(f)


# 1. Days from first to second purchase day (customers with a 2nd day).
gap = [(int(r['gap_days']), int(r['customers'])) for r in read('gap_histogram')]
bins = {}
for d, n in gap:
    if d <= 182:  # 26 full weeks, so the last bar is not a partial one
        bins[(d - 1) // 7] = bins.get((d - 1) // 7, 0) + n
f, ax = fig()
xs = sorted(bins)
ax.bar([x * 7 + 3.5 for x in xs], [bins[x] / 1000 for x in xs], width=6.4, color=RED)
median = json.loads((NUM / 'numbers.json').read_text(encoding='utf-8'))['gap_first_to_second_day']['median_gap_days']
ax.axvline(median, color=INK, lw=2.5, ls='--')
ax.text(median + 3, max(bins.values()) / 1000 * 0.92, f'มัธยฐาน {median:.0f} วัน', fontsize=24, color=INK, weight='bold')
ax.set_xlim(0, 182)
ax.set_xlabel('วันจากวันซื้อแรกถึงวันซื้อที่ 2')
ax.set_ylabel('ลูกค้า (พันคน)')
save(f, 'p26_1_gap_hist.png')

# 2. Channel share of purchased-item rows.
ch = read('channels')
f, ax = fig()
labels = [f"รหัส {r['sales_channel_id']}" for r in ch][::-1]
vals = [float(r['pct']) for r in ch][::-1]
bars = ax.barh(labels, vals, color=[RED if v > 50 else PINK for v in vals], height=0.55)
for b, v in zip(bars, vals):
    ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f'{v:.1f}%', va='center', fontsize=30, weight='bold')
ax.set_xlim(0, 100)
ax.set_xlabel('% ของรายการซื้อ (31.8 ล้านแถว)')
ax.tick_params(axis='y', labelsize=28)
save(f, 'p26_2_channels.png')

# 3. Mean purchase days per customer by age band.
age = [r for r in read('age_bands') if r['band'] != 'ไม่ระบุ']
f, ax = fig()
vals = [float(r['mean_purchase_days']) for r in age]
top = max(vals)
bars = ax.bar([r['band'] for r in age], vals, color=[RED if v == top else GREY for v in vals], width=0.65)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f'{v:.1f}', ha='center', fontsize=24, weight='bold')
ax.set_ylim(0, top * 1.18)
ax.set_xlabel('ช่วงอายุ (ปี)')
ax.set_ylabel('วันซื้อเฉลี่ยต่อคน')
save(f, 'p26_3_age.png')

# 4. Price by product group: interquartile range bar + median tick.
short = {'Garment Full body': 'Full body', 'Garment Lower body': 'Lower body',
         'Garment Upper body': 'Upper body'}
pg = [r for r in read('price_by_group') if r['product_group_name'] != 'Unknown']
pg.sort(key=lambda r: float(r['median_price']))
f, ax = fig()
for i, r in enumerate(pg):
    q1, md, q3 = (float(r[k]) * 1000 for k in ('q1', 'median_price', 'q3'))
    ax.plot([q1, q3], [i, i], color=PINK, lw=16, solid_capstyle='butt')
    ax.plot([md, md], [i - 0.32, i + 0.32], color=RED, lw=5)
ax.set_yticks(range(len(pg)), [short.get(r['product_group_name'], r['product_group_name']) for r in pg], fontsize=19)
ax.set_xlabel('price × 1,000 (หน่วยในชุดข้อมูล)  แถบ = 25–75%, เส้นแดง = มัธยฐาน', fontsize=17)
save(f, 'p26_4_price.png')
print('saved', sorted(p.name for p in OUT.glob('*.png')))
