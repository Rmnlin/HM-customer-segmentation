import csv
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'output/numbers'
OUT.mkdir(parents=True, exist_ok=True)

# Last date in the data is 2020-09-22, so a first purchase after 2020-08-23
# cannot be followed for a full 30 days. Those customers are excluded from
# the "return within N days" rates (right-censoring).
LAST_DAY = '2020-09-22'

db = duckdb.connect(str(ROOT / 'data/hm_numbers.duckdb'))
db.execute("SET memory_limit='4GB'")
db.execute("SET temp_directory='data/duckdb_tmp'")
db.execute('SET preserve_insertion_order=false')


def rows(sql):
    cur = db.execute(sql)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def export(name, data):
    with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    return data


tables = {r[0] for r in db.execute('SHOW TABLES').fetchall()}
if 'tx' not in tables:
    db.execute(f"""
        CREATE TABLE tx AS SELECT * FROM read_csv('{RAW / 'transactions_train.csv'}',
            header=true, columns={{'t_dat':'DATE','customer_id':'VARCHAR',
            'article_id':'VARCHAR','price':'DOUBLE','sales_channel_id':'INTEGER'}})""")
if 'art' not in tables:
    db.execute(f"""
        CREATE TABLE art AS SELECT article_id, product_type_name, product_group_name
        FROM read_csv('{RAW / 'articles.csv'}', header=true, all_varchar=true)""")
if 'cust' not in tables:
    db.execute(f"""
        CREATE TABLE cust AS SELECT customer_id, TRY_CAST(age AS INTEGER) AS age
        FROM read_csv('{RAW / 'customers.csv'}', header=true, all_varchar=true)""")

# One row per customer per purchase day, ranked in date order.
db.execute("""
    CREATE OR REPLACE TABLE cday AS
    SELECT customer_id, t_dat,
           row_number() OVER (PARTITION BY customer_id ORDER BY t_dat) AS k
    FROM (SELECT DISTINCT customer_id, t_dat FROM tx)""")
db.execute("""
    CREATE OR REPLACE TABLE first2 AS
    SELECT customer_id,
           max(t_dat) FILTER (WHERE k = 1) AS d1,
           max(t_dat) FILTER (WHERE k = 2) AS d2,
           max(k) AS n_days
    FROM cday GROUP BY customer_id""")

res = {}
res['rows'] = db.execute('SELECT count(*) FROM tx').fetchone()[0]
res['purchase_days_total'] = db.execute('SELECT count(*) FROM cday').fetchone()[0]
res['buyers'] = db.execute('SELECT count(*) FROM first2').fetchone()[0]

gap = rows(f"""
    SELECT median(d2 - d1) AS median_gap_days,
           quantile_cont(d2 - d1, 0.25) AS q1_gap_days,
           quantile_cont(d2 - d1, 0.75) AS q3_gap_days,
           count(*) AS customers_with_2nd_day
    FROM first2 WHERE d2 IS NOT NULL""")[0]
res['gap_first_to_second_day'] = gap
for n in (30, 60, 90):
    r = rows(f"""
        SELECT count(*) AS eligible,
               count(*) FILTER (WHERE d2 IS NOT NULL AND d2 - d1 <= {n}) AS returned
        FROM first2 WHERE d1 <= DATE '{LAST_DAY}' - INTERVAL {n} DAY""")[0]
    r['pct'] = round(100 * r['returned'] / r['eligible'], 1)
    res[f'return_within_{n}d'] = r
export('gap_histogram', rows("""
    SELECT least(d2 - d1, 400) AS gap_days, count(*) AS customers
    FROM first2 WHERE d2 IS NOT NULL GROUP BY 1 ORDER BY 1"""))

res['channels'] = export('channels', rows("""
    SELECT sales_channel_id, count(*) AS rows,
           round(100 * count(*) / sum(count(*)) OVER (), 1) AS pct
    FROM tx GROUP BY 1 ORDER BY 1"""))

res['age_bands'] = export('age_bands', rows("""
    WITH b AS (
      SELECT f.customer_id, f.n_days,
        CASE WHEN c.age IS NULL THEN 'ไม่ระบุ'
             WHEN c.age < 25 THEN '16-24' WHEN c.age < 35 THEN '25-34'
             WHEN c.age < 45 THEN '35-44' WHEN c.age < 55 THEN '45-54'
             WHEN c.age < 65 THEN '55-64' ELSE '65+' END AS band
      FROM first2 f LEFT JOIN cust c USING (customer_id))
    SELECT band, count(*) AS buyers,
           round(100 * count(*) / sum(count(*)) OVER (), 1) AS pct_buyers,
           round(avg(n_days), 2) AS mean_purchase_days,
           median(n_days) AS median_purchase_days
    FROM b GROUP BY 1 ORDER BY 1"""))

res['price_by_group'] = export('price_by_group', rows("""
    SELECT a.product_group_name, count(*) AS rows,
           median(t.price) AS median_price,
           quantile_cont(t.price, 0.25) AS q1, quantile_cont(t.price, 0.75) AS q3
    FROM tx t JOIN art a USING (article_id)
    GROUP BY 1 HAVING count(*) >= 10000 ORDER BY median_price DESC"""))

monthly = export('monthly_price', rows("""
    SELECT strftime(t_dat, '%Y-%m') AS month, count(*) AS rows,
           avg(price) AS mean_price, median(price) AS median_price
    FROM tx GROUP BY 1 ORDER BY 1"""))
full = [m for m in monthly if m['month'] not in ('2018-09', '2020-09')]
res['lowest_mean_price_month'] = min(full, key=lambda m: m['mean_price'])
res['highest_rows_month'] = max(full, key=lambda m: m['rows'])

# Product types bought on the first vs the second purchase day; each customer
# counts once per (first type, second type) pair.
db.execute("""
    CREATE OR REPLACE TABLE pairs AS
    WITH t1 AS (SELECT DISTINCT t.customer_id, a.product_type_name AS ty
                FROM tx t JOIN first2 f ON t.customer_id = f.customer_id AND t.t_dat = f.d1
                JOIN art a USING (article_id)),
         t2 AS (SELECT DISTINCT t.customer_id, a.product_type_name AS ty
                FROM tx t JOIN first2 f ON t.customer_id = f.customer_id AND t.t_dat = f.d2
                JOIN art a USING (article_id))
    SELECT t1.ty AS first_type, t2.ty AS second_type, count(*) AS customers
    FROM t1 JOIN t2 USING (customer_id) GROUP BY 1, 2""")
res['pairs_top_all'] = export('pairs_top_all', rows(
    'SELECT * FROM pairs ORDER BY customers DESC LIMIT 15'))
res['pairs_top_cross'] = export('pairs_top_cross', rows(
    'SELECT * FROM pairs WHERE first_type <> second_type ORDER BY customers DESC LIMIT 15'))
res['pairs_from_trousers'] = export('pairs_from_trousers', rows(
    "SELECT * FROM pairs WHERE first_type = 'Trousers' AND second_type <> 'Trousers' "
    'ORDER BY customers DESC LIMIT 10'))

(OUT / 'numbers.json').write_text(
    json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
