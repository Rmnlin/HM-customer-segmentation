"""Chart of the RFM holdout results, built from output/numbers/rfm_numbers.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'output/numbers/rfm_numbers.json').read_text(encoding='utf-8'))
rows = sorted(data['holdout'], key=lambda r: r['return_pct'])
total = data['holdout_overall']['customers']
names = [r['segment'] for r in rows]
returned = [r['return_pct'] for r in rows]
people = [100 * r['customers'] / total for r in rows]
value = [r['value_share_pct'] for r in rows]

plt.rcParams.update({'font.family': ['Leelawadee UI', 'Tahoma', 'DejaVu Sans'], 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})
fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
y = range(len(rows))

bars = left.barh(y, returned, color='#B71937')
left.bar_label(bars, fmt='%.1f%%', padding=4)
left.set_yticks(list(y), names)
left.set_title('% ลูกค้าที่กลับมาซื้อ', fontweight='bold')
left.set_xlim(0, 90)

for offset, series, color, label in ((0.2, people, '#C9C2B8', '% ของลูกค้า'),
                                     (-0.2, value, '#B71937', '% ของยอดซื้อ')):
    bars = right.barh([i + offset for i in y], series, height=0.38, color=color, label=label)
    right.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=10)
right.set_title('สัดส่วนลูกค้า เทียบ สัดส่วนยอดซื้อ', fontweight='bold')
right.set_xlim(0, 78)
right.legend(frameon=False, loc='lower right')

fig.suptitle('ผล RFM ในช่วงทดสอบ 23 มิ.ย. – 22 ก.ย. 2020', fontsize=16, fontweight='bold')
fig.text(0.01, 0.01, f'แบ่งกลุ่มจากข้อมูลถึง 22 มิ.ย. 2020 | ฐานลูกค้าเดิม {total:,} คน (ไม่รวมลูกค้าใหม่) | ยอดซื้อคือผลรวม price ไม่ใช่สกุลเงิน',
         fontsize=10, color='#536173')
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(ROOT / 'output/rfm_charts/rfm_holdout.png', dpi=150)
