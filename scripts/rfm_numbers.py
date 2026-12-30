"""RFM segments (reproducing the group's rules), holdout check, the RFM-dependent
deck numbers, dashboard mini-charts and the customer-level dashboard table.

Rules reproduce the group's full-window counts exactly (Champions 333,802 ...):
R/F/M = ntile(5) (recent / frequent / high spend = 5), then in order
  Champions          R>=4 & F>=4 & M>=4
  At risk high-value R<=2 & F>=4
  Loyal / active     R>=3 & F>=3
  New / promising    R>=4 & F<=2
  Hibernating        R<=2 & F<=2
  Middle             everything else
Run after scripts/fill_numbers.py (reuses data/hm_numbers.duckdb).
"""
import csv
import json
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'output/eda/.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = ROOT / 'output/numbers'
CH = ROOT / 'output/rfm_charts'
DASH = ROOT / 'output/dashboard'
for p in (OUT, CH, DASH):
    p.mkdir(parents=True, exist_ok=True)

db = duckdb.connect(str(ROOT / 'data/hm_numbers.duckdb'))
db.execute("SET memory_limit='4GB'")
db.execute("SET temp_directory='data/duckdb_tmp'")
db.execute('SET preserve_insertion_order=false')

SEG_CASE = """CASE
  WHEN r>=4 AND f>=4 AND m>=4 THEN 'Champions'
  WHEN r<=2 AND f>=4 THEN 'At risk high-value'
  WHEN r>=3 AND f>=3 THEN 'Loyal / active'
  WHEN r>=4 AND f<=2 THEN 'New / promising'
  WHEN r<=2 AND f<=2 THEN 'Hibernating'
  ELSE 'Middle' END"""
ORDER = ['Champions', 'At risk high-value', 'Loyal / active', 'New / promising', 'Middle', 'Hibernating']


def segment_table(name, last_day, ref_day):
    db.execute(f"""
      CREATE OR REPLACE TABLE {name} AS
      WITH base AS (
        SELECT customer_id, DATE '{ref_day}' - max(t_dat) AS rec,
               count(DISTINCT t_dat) AS freq, sum(price) AS mon
        FROM tx WHERE t_dat <= DATE '{last_day}' GROUP BY 1),
      sc AS (
        SELECT *, ntile(5) OVER (ORDER BY rec DESC, customer_id) r,
               ntile(5) OVER (ORDER BY freq, customer_id) f,
               ntile(5) OVER (ORDER BY mon, customer_id) m FROM base)
      SELECT *, {SEG_CASE} AS segment FROM sc""")


def rows(sql):
    cur = db.execute(sql)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def by_seg(data, key='segment'):
    return sorted(data, key=lambda r: ORDER.index(r[key]))


res = {}
segment_table('seg_full', '2020-09-22', '2020-09-23')
segment_table('seg_hold', '2020-06-22', '2020-06-23')
res['full_counts'] = by_seg(rows('SELECT segment, count(*) n FROM seg_full GROUP BY 1'))

# Holdout: return within the 92-day evaluation window and spend in it.
db.execute("""
  CREATE OR REPLACE TABLE fut AS
  SELECT customer_id, count(DISTINCT t_dat) AS fdays, sum(price) AS fval
  FROM tx WHERE t_dat BETWEEN DATE '2020-06-23' AND DATE '2020-09-22' GROUP BY 1""")
hold = by_seg(rows("""
  SELECT s.segment, count(*) AS customers,
         count(f.customer_id) AS returned,
         round(100.0 * count(f.customer_id) / count(*), 1) AS return_pct,
         coalesce(sum(f.fval), 0) AS future_value,
         coalesce(sum(f.fval), 0) / count(*) AS value_per_customer
  FROM seg_hold s LEFT JOIN fut f USING (customer_id) GROUP BY 1"""))
tot = sum(r['future_value'] for r in hold)
for r in hold:
    r['value_share_pct'] = round(100 * r['future_value'] / tot, 1)
res['holdout'] = hold
res['holdout_overall'] = rows("""
  SELECT count(*) customers, count(f.customer_id) returned
  FROM seg_hold s LEFT JOIN fut f USING (customer_id)""")[0]

# Price level by segment (full window, every purchased item of the customer).
res['price_by_segment'] = by_seg(rows("""
  SELECT s.segment, median(t.price) AS median_price, avg(t.price) AS mean_price
  FROM tx t JOIN seg_full s USING (customer_id) GROUP BY 1"""))

# Price tier inside each product type: bottom / middle / top third of item rows.
db.execute("""
  CREATE OR REPLACE TABLE tier_cut AS
  SELECT a.product_type_name, quantile_cont(t.price, 1/3) q1, quantile_cont(t.price, 2/3) q2
  FROM tx t JOIN art a USING (article_id) GROUP BY 1""")
res['low_tier_by_segment'] = by_seg(rows("""
  SELECT s.segment,
         round(100.0 * avg(CASE WHEN t.price <= c.q1 THEN 1 ELSE 0 END), 1) AS low_pct,
         round(100.0 * avg(CASE WHEN t.price > c.q2 THEN 1 ELSE 0 END), 1) AS high_pct
  FROM tx t JOIN art a USING (article_id) JOIN tier_cut c USING (product_type_name)
  JOIN seg_full s USING (customer_id) GROUP BY 1"""))

# Monthly first-purchase cohorts: % of each cohort buying k months later.
cohort = rows("""
  WITH c AS (SELECT customer_id, date_trunc('month', min(t_dat)) cm FROM cday GROUP BY 1),
       a AS (SELECT DISTINCT customer_id, date_trunc('month', t_dat) am FROM cday)
  SELECT strftime(c.cm, '%Y-%m') cohort, datediff('month', c.cm, a.am) k,
         count(*) buyers
  FROM c JOIN a USING (customer_id)
  -- 2018 cohorts are left-censored (data starts 2018-09-20), so start in 2019.
  WHERE c.cm BETWEEN DATE '2019-01-01' AND DATE '2020-08-01'
  GROUP BY 1, 2 ORDER BY 1, 2""")
(OUT / 'rfm_numbers.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
with (OUT / 'cohort_monthly.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['cohort', 'k', 'buyers'])
    w.writeheader()
    w.writerows(cohort)

# Customer-level table for Looker Studio / Power BI (one row per buyer).
db.execute(f"""
  COPY (
    SELECT s.customer_id, s.rec AS recency_days, s.freq AS purchase_days,
           round(s.mon, 6) AS monetary_price, s.r, s.f, s.m, s.segment,
           c.age, f1.d1 AS first_day, f1.d2 AS second_day
    FROM seg_full s LEFT JOIN cust c USING (customer_id)
    LEFT JOIN first2 f1 USING (customer_id)
  ) TO '{(DASH / 'customer_summary.csv').as_posix()}' (HEADER, DELIMITER ',')""")
db.execute(f"""
  COPY (SELECT segment, count(*) customers FROM seg_full GROUP BY 1)
  TO '{(DASH / 'segment_counts.csv').as_posix()}' (HEADER, DELIMITER ',')""")

# ---- Dashboard mini-charts (350x160 slot -> 1050x480 px) ----
RED, PINK, GREY, INK = '#e50010', '#f6d6d8', '#c9c3bb', '#1a1817'
plt.rcParams.update({'font.family': ['Leelawadee UI', 'Tahoma', 'DejaVu Sans'], 'font.size': 20,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GREY})


def fig():
    return plt.subplots(figsize=(10.5, 4.8), dpi=100)


def save(f, name):
    f.tight_layout(pad=0.5)
    f.savefig(CH / name, facecolor='white')
    plt.close(f)


monthly = list(csv.DictReader((ROOT / 'output/eda/monthly.csv').open(encoding='utf-8-sig')))
mkey = [k for k in monthly[0] if 'row' in k or 'purchase' in k or 'tx' in k][0]
f, ax = fig()
ax.plot(range(len(monthly)), [int(r[mkey]) / 1e6 for r in monthly], color=RED, lw=4)
step = max(1, len(monthly) // 5)
ax.set_xticks(range(0, len(monthly), step), [list(r.values())[0] for r in monthly][::step], fontsize=16)
ax.set_ylabel('ล้านชิ้น')
save(f, 'p31_1_monthly.png')

types = list(csv.DictReader((ROOT / 'output/eda/product_types.csv').open(encoding='utf-8-sig')))[:6][::-1]
f, ax = fig()
ax.barh([t['product_type'] for t in types], [int(t['transaction_rows']) / 1e6 for t in types],
        color=[RED if i == len(types) - 1 else GREY for i in range(len(types))])
ax.set_xlabel('ล้านชิ้น')
save(f, 'p31_2_types.png')

f, ax = fig()
x = range(len(ORDER))
cnt = {r['segment']: r['customers'] for r in hold}  # same base as the value bars
total = sum(cnt.values())
ax.bar([i - 0.2 for i in x], [100 * cnt[s] / total for s in ORDER], 0.4, color=GREY, label='% คน')
ax.bar([i + 0.2 for i in x], [r['value_share_pct'] for r in hold], 0.4, color=RED, label='% มูลค่า 92 วัน')
ax.set_xticks(list(x), ['Champ', 'At risk', 'Loyal', 'New', 'Middle', 'Hiber'], fontsize=16)
ax.legend(frameon=False, fontsize=16)
save(f, 'p31_3_people_vs_value.png')

import collections
size = {r['cohort']: r['buyers'] for r in cohort if r['k'] == 0}
grid = collections.defaultdict(dict)
for r in cohort:
    if 1 <= r['k'] <= 12:
        grid[r['cohort']][r['k']] = 100 * r['buyers'] / size[r['cohort']]
cohorts = sorted(grid)[::2]
mat = [[grid[c].get(k, float('nan')) for k in range(1, 13)] for c in cohorts]
f, ax = fig()
im = ax.imshow(mat, aspect='auto', cmap='Reds', vmin=0, vmax=30)
ax.set_xticks(range(0, 12, 2), [str(k) for k in range(1, 13, 2)], fontsize=16)
ax.set_yticks(range(len(cohorts)), cohorts, fontsize=12)
ax.set_xlabel('เดือนหลังซื้อครั้งแรก', fontsize=16)
f.colorbar(im, ax=ax, label='% ที่กลับมาซื้อ')
save(f, 'p31_4_cohort.png')

print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
