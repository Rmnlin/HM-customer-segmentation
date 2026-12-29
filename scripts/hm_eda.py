import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('output/eda/.mplconfig').resolve()))
import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/eda'
SHA = 'ac68fe6c5372c7f0bbfe0b7a6510f9e17addc81f'
SOURCE = 'https://huggingface.co/datasets/microsoft/hnm-search-data'


def verify_sources():
    files = json.loads((ROOT / 'data/source_files.json').read_text())
    manifest = []
    for item in files:
        if item['type'] != 'file' or not item['path'].endswith('.csv'):
            continue
        path = ROOT / 'data/raw' / Path(item['path']).name
        candidate = path if path.exists() else path.with_suffix('.csv.part')
        if candidate.stat().st_size != item['size']:
            raise ValueError(f'Incomplete download: {candidate.name}')
        with candidate.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != item['lfs']['oid']:
            raise ValueError(f'Checksum mismatch: {candidate.name}')
        if candidate != path:
            candidate.rename(path)
        manifest.append({'file': path.name, 'bytes': item['size'], 'sha256': digest})
    assert len(manifest) == 3, 'Need all three base CSVs'
    (OUT / 'source_manifest.json').write_text(json.dumps({
        'source': SOURCE, 'revision': SHA,
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'files': manifest,
        'note': 'Hugging Face mirror referenced as S11; checksum verifies mirror bytes, not equivalence to Kaggle.'
    }, indent=2))


def analyze():
    db = duckdb.connect(str(ROOT / 'data/hm_eda.duckdb'))
    db.execute("SET memory_limit='2GB'")
    db.execute('SET threads=4')
    db.execute("SET temp_directory='data/duckdb_tmp'")
    db.execute('SET preserve_insertion_order=false')

    def query(sql):
        cursor = db.execute(sql)
        names = [c[0] for c in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def export(name, rows):
        if rows:
            with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        return rows

    for table, file in [('articles', 'articles.csv'), ('customers', 'customers.csv'), ('tx', 'transactions_train.csv')]:
        print(f'Loading {file}', flush=True)
        db.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv('data/raw/{file}', all_varchar=true, header=true, nullstr='')")
    counts = {t: query(f'SELECT count(*) AS n FROM {t}')[0]['n'] for t in ['tx', 'customers', 'articles']}
    expected = {'tx': 31788324, 'customers': 1371980, 'articles': 105542}
    assert counts == expected, f'Row counts differ from source card: {counts}'

    print('Checking missing values and dimension keys', flush=True)
    missing = []
    for table in counts:
        columns = [r['column_name'] for r in query(f"DESCRIBE {table}")]
        result = query('SELECT ' + ', '.join(f'count(*) FILTER (WHERE "{c}" IS NULL) AS "{c}"' for c in columns) + f' FROM {table}')[0]
        missing.extend({'table': table, 'column': col, 'missing': n, 'missing_pct': 100*n/counts[table]} for col, n in result.items())
    export('missing_values', missing)
    keys = {}
    for table, key in [('customers', 'customer_id'), ('articles', 'article_id')]:
        keys[table] = query(f'SELECT count(*)-count(DISTINCT {key}) AS duplicate_or_null_keys FROM {table}')[0]['duplicate_or_null_keys']
        assert keys[table] == 0, f'Ambiguous dimension key in {table}'

    overview = query('''SELECT count(*) AS transaction_rows,
        count(DISTINCT customer_id) AS purchasing_customers,
        count(DISTINCT article_id) AS purchased_articles,
        min(try_cast(t_dat AS DATE)) AS first_date, max(try_cast(t_dat AS DATE)) AS last_date,
        count(*) FILTER (WHERE try_cast(t_dat AS DATE) IS NULL) AS invalid_dates,
        count(*) FILTER (WHERE try_cast(price AS DOUBLE) IS NULL) AS invalid_prices,
        count(*) FILTER (WHERE try_cast(price AS DOUBLE)<=0) AS nonpositive_prices,
        min(try_cast(price AS DOUBLE)) AS min_price,
        max(try_cast(price AS DOUBLE)) AS max_price,
        quantile_cont(try_cast(price AS DOUBLE), [0.25,0.5,0.75,0.99]) AS price_quantiles
        FROM tx''')[0]
    ages = query('''SELECT count(*) FILTER (WHERE age IS NULL) AS missing_age,
        count(*) FILTER (WHERE age IS NOT NULL AND try_cast(age AS INTEGER) IS NULL) AS invalid_age,
        min(try_cast(age AS INTEGER)) AS min_age, max(try_cast(age AS INTEGER)) AS max_age,
        count(*) FILTER (WHERE try_cast(age AS INTEGER)<0 OR try_cast(age AS INTEGER)>120) AS age_outside_0_120
        FROM customers''')[0]
    joins = query('''SELECT count(*) AS rows_after_left_join,
        count(*) FILTER (WHERE c.customer_id IS NULL) AS unmatched_customer_rows,
        count(*) FILTER (WHERE a.article_id IS NULL) AS unmatched_article_rows
        FROM tx t LEFT JOIN customers c USING(customer_id) LEFT JOIN articles a USING(article_id)''')[0]
    assert joins['rows_after_left_join'] == counts['tx'], 'Join multiplied rows'
    assert overview['invalid_dates'] == 0, 'Fix invalid dates before time analysis'

    print('Aggregating months, products, customer purchase days', flush=True)
    monthly = export('monthly', query('''SELECT substr(t_dat,1,7) AS month, count(*) AS transaction_rows,
        count(DISTINCT customer_id) AS purchasing_customers, min(t_dat) AS first_observed_date,
        max(t_dat) AS last_observed_date FROM tx GROUP BY 1 ORDER BY 1'''))
    products = export('product_types', query('''SELECT coalesce(a.product_type_name,'Unmatched / missing') AS product_type,
        count(*) AS transaction_rows FROM tx t LEFT JOIN articles a USING(article_id)
        GROUP BY 1 ORDER BY 2 DESC,1'''))
    channels = export('channels', query('SELECT sales_channel_id, count(*) AS transaction_rows FROM tx GROUP BY 1 ORDER BY 1'))
    db.execute('''CREATE OR REPLACE TABLE purchase_days AS SELECT customer_id,
        count(DISTINCT t_dat) AS days FROM tx GROUP BY customer_id''')
    days = export('purchase_days_distribution', query('''SELECT days AS purchase_days, count(*) AS customers
        FROM purchase_days GROUP BY days ORDER BY days'''))
    bands = export('purchase_day_bands', query('''SELECT CASE WHEN days=1 THEN '1' WHEN days=2 THEN '2'
        WHEN days<=5 THEN '3-5' ELSE '6+' END AS purchase_days_band, count(*) AS customers
        FROM purchase_days GROUP BY 1 ORDER BY min(days)'''))
    day_summary = query('''SELECT count(*) FILTER (WHERE days>=2) AS repeat_day_customers,
        median(days) AS median_purchase_days, max(days) AS max_purchase_days FROM purchase_days''')[0]

    print('Counting exact duplicate transaction rows; preserving every row', flush=True)
    duplicates = query('''SELECT coalesce(sum(n-1),0)::BIGINT AS duplicate_excess_rows,
        count(*) AS duplicate_groups FROM (SELECT t_dat,customer_id,article_id,price,sales_channel_id,
        count(*) AS n FROM tx GROUP BY t_dat,customer_id,article_id,price,sales_channel_id HAVING count(*)>1)''')[0]
    assert sum(r['transaction_rows'] for r in monthly) == counts['tx']
    assert sum(r['transaction_rows'] for r in products) == counts['tx']
    assert sum(r['transaction_rows'] for r in channels) == counts['tx']
    assert sum(r['customers'] for r in bands) == overview['purchasing_customers']
    assert sum(r['customers']*r['purchase_days'] for r in days) == query('SELECT count(*) AS n FROM (SELECT DISTINCT customer_id,t_dat FROM tx)')[0]['n']
    result = {'counts': counts, 'overview': overview, 'ages': ages, 'joins': joins,
              'dimension_key_issues': keys, 'duplicates': duplicates, 'purchase_days': day_summary,
              'missing': missing, 'monthly': monthly, 'products': products, 'channels': channels,
              'bands': bands, 'source': SOURCE, 'revision': SHA}
    (OUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    db.close()
    return result


def render(result):
    font = Path('/System/Library/Fonts/Supplemental/Thonburi.ttc')
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams['font.family'] = FontProperties(fname=str(font)).get_name()
    else:
        plt.rcParams['font.family'] = ['Leelawadee UI', 'Tahoma', 'DejaVu Sans']
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'axes.titleweight': 'bold'})
    red, gray = '#B71937', '#536173'
    monthly, products, bands = result['monthly'], result['products'][:10], result['bands']

    def monthly_chart(ax):
        x = range(len(monthly))
        ax.plot(x, [r['transaction_rows']/1e6 for r in monthly], color=red, marker='o', markersize=3, label='รายการซื้อ')
        other = ax.twinx()
        other.plot(x, [r['purchasing_customers']/1e3 for r in monthly], color=gray, linestyle='--', label='ผู้ซื้อไม่ซ้ำ')
        ax.set_ylabel('รายการซื้อ (ล้าน)')
        other.set_ylabel('ผู้ซื้อ (พันคน)')
        ax.set_xticks(list(x)[::3], [r['month'] for r in monthly][::3], rotation=35, ha='right')
        ax.set_ylim(bottom=0)
        other.set_ylim(bottom=0)
        ax.set_title('รายการซื้อและผู้ซื้อรายเดือน', loc='left', fontsize=14)
        ax.grid(axis='y', alpha=.15)
        ax.legend(loc='upper left', frameon=False, fontsize=9)
        other.legend(loc='upper right', frameon=False, fontsize=9)

    def product_chart(ax):
        rows = products[::-1]
        ax.barh([r['product_type'] for r in rows], [r['transaction_rows']/1e6 for r in rows], color=red)
        ax.set_xlabel('รายการซื้อ (ล้าน)')
        ax.set_title('10 ประเภทสินค้าที่มีรายการซื้อสูงสุด', loc='left', fontsize=14)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(axis='x', alpha=.15)

    def days_chart(ax):
        total = result['overview']['purchasing_customers']
        values = [100*r['customers']/total for r in bands]
        bars = ax.bar([r['purchase_days_band'] for r in bands], values, color=red, width=.6)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=5, fontsize=11)
        ax.set_ylim(0, max(values)*1.25)
        ax.set_xlabel('จำนวนวันซื้อไม่ซ้ำต่อคน')
        ax.set_ylabel('สัดส่วนผู้ซื้อ (%)')
        ax.set_title('ลูกค้าซื้อกี่วันในช่วงข้อมูล?', loc='left', fontsize=14)
        ax.grid(axis='y', alpha=.15)

    for name, draw in [('monthly', monthly_chart), ('top_product_types', product_chart), ('purchase_days', days_chart)]:
        fig, ax = plt.subplots(figsize=(10,5.5))
        draw(ax)
        fig.tight_layout(rect=[0,.07,1,1])
        footer = f"H&M | {result['overview']['first_date']} ถึง {result['overview']['last_date']} | ข้อมูลครบ ไม่สุ่ม"
        if name == 'monthly':
            footer += ' | เดือนแรก/สุดท้ายไม่เต็มเดือน'
        elif name == 'purchase_days':
            footer += f" | ฐานผู้ซื้อ {result['overview']['purchasing_customers']:,} คน"
        fig.text(.05,.025,footer,fontsize=9,color=gray)
        fig.savefig(OUT / f'{name}.png', dpi=180)
        plt.close(fig)

    o, a, j, d = (result[k] for k in ['overview','ages','joins','duplicates'])
    repeat_pct = 100*result['purchase_days']['repeat_day_customers']/o['purchasing_customers']
    one_pct = 100*bands[0]['customers']/o['purchasing_customers']
    top_pct = 100*products[0]['transaction_rows']/o['transaction_rows']
    note = 'ข้อมูลซื้อย้อนหลัง H&M | วิเคราะห์ครบทุกแถว ไม่มีการสุ่ม | price ยังไม่แปลงสกุลเงิน'
    fig = plt.figure(figsize=(16,9), facecolor='white')
    fig.text(.05,.93,'16  ภาพรวมและคุณภาพข้อมูล',fontsize=26,color=red,weight='bold')
    fig.text(.05,.875,f"ช่วงข้อมูล {o['first_date']} ถึง {o['last_date']} | ข้อมูลย้อนหลัง; ยังไม่ยืนยันประเทศที่ครอบคลุม",fontsize=15,color=gray)
    for x, number, label in [(.05,o['transaction_rows'],'รายการซื้อสินค้า'),(.37,o['purchasing_customers'],'ลูกค้าที่มีการซื้อ'),(.69,o['purchased_articles'],'สินค้าที่ถูกซื้อ')]:
        fig.text(x,.73,f'{number:,}',fontsize=32,weight='bold',color=red)
        fig.text(x,.68,label,fontsize=16,color=gray)
    ax = fig.add_axes([.05,.24,.90,.36])
    ax.axis('off')
    table_rows = [
        ['ข้อมูลทั้งหมด',f"ลูกค้า {result['counts']['customers']:,} คน / สินค้า {result['counts']['articles']:,} รหัส"],
        ['ข้อมูลธุรกรรมหาย',f"รวม {sum(r['missing'] for r in result['missing'] if r['table']=='tx'):,} ช่องข้อมูล"],
        ['อายุลูกค้าหาย',f"{a['missing_age']:,} คน ({100*a['missing_age']/result['counts']['customers']:.2f}%)"],
        ['รหัสที่เชื่อมไม่ได้',f"ลูกค้า {j['unmatched_customer_rows']:,} / สินค้า {j['unmatched_article_rows']:,} รายการ"],
        ['วันที่ / ราคาไม่ผ่านเกณฑ์',f"วันที่ {o['invalid_dates']:,} / ราคาอ่านไม่ได้ {o['invalid_prices']:,} / ราคา ≤ 0: {o['nonpositive_prices']:,}"],
        ['แถวซ้ำส่วนเกิน',f"{d['duplicate_excess_rows']:,} แถว — เก็บไว้ เพราะอาจซื้อสินค้าหลายชิ้น"],
    ]
    table = ax.table(cellText=table_rows,colLabels=['หัวข้อที่ตรวจ','ผลจากไฟล์จริง'],colWidths=[.28,.72],cellLoc='left',bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#DCE1E8')
        cell.set_facecolor('#EEF1F5' if row==0 else 'white')
    fn_pct = next(r['missing_pct'] for r in result['missing'] if r['table']=='customers' and r['column']=='FN')
    active_pct = next(r['missing_pct'] for r in result['missing'] if r['table']=='customers' and r['column']=='Active')
    fig.text(.05,.17,f'FN / Active ว่าง {fn_pct:.2f}% / {active_pct:.2f}% ต้องตรวจนิยามก่อนตีความเป็นสถานะลูกค้า',fontsize=13)
    fig.text(.05,.09,note,fontsize=11,color=gray)
    fig.savefig(OUT/'slide_16.png',dpi=120)
    plt.close(fig)

    fig = plt.figure(figsize=(16,9), facecolor='white')
    fig.text(.05,.93,'17  รูปแบบการซื้อที่พบเบื้องต้น',fontsize=26,color=red,weight='bold')
    fig.text(.05,.875,f"ช่วง {o['first_date']} ถึง {o['last_date']} | นับรายการซื้อสินค้า ไม่ใช่จำนวนใบสั่งซื้อ",fontsize=14,color=gray)
    monthly_chart(fig.add_axes([.07,.49,.40,.29]))
    product_chart(fig.add_axes([.62,.49,.31,.29]))
    days_chart(fig.add_axes([.08,.13,.32,.22]))
    fig.text(.50,.29,f"• {one_pct:.1f}% ซื้อเพียง 1 วัน; {repeat_pct:.1f}% ซื้ออย่างน้อย 2 วัน",fontsize=15)
    fig.text(.50,.235,f"• {products[0]['product_type']} มีรายการซื้อมากที่สุด ({top_pct:.1f}% ของทั้งหมด)",fontsize=15)
    fig.text(.50,.18,'ตรวจต่อ: ลูกค้าซื้อหลายวันเลือกหมวดสินค้าต่างจากกลุ่มซื้อวันเดียวหรือไม่?',fontsize=12)
    fig.text(.50,.125,'เดือนแรกและสุดท้ายไม่เต็มเดือน; จำนวนวันซื้อไม่ใช่จำนวน order',fontsize=11,color=gray)
    fig.text(.05,.04,note,fontsize=10,color=gray)
    fig.savefig(OUT/'slide_17.png',dpi=120)
    plt.close(fig)

    monthly_peak = max(monthly, key=lambda r:r['transaction_rows'])
    missing_rows = '\n'.join(f"| {r['table']} | {r['column']} | {r['missing']:,} | {r['missing_pct']:.2f}% |" for r in result['missing'] if r['missing'])
    (OUT/'EDA_หน้า16-17.md').write_text(f'''# H&M Preliminary EDA สำหรับหน้า 16–17

## หน้า 16: ภาพรวมและคุณภาพข้อมูล
- ช่วงข้อมูล: **{o['first_date']} ถึง {o['last_date']}**
- วิเคราะห์ครบทุกแถว ไม่สุ่ม ไม่ลบแถวซ้ำ ไม่เติม missing
- รายการซื้อสินค้า: **{o['transaction_rows']:,} แถว**
- ลูกค้าที่มีการซื้อ: **{o['purchasing_customers']:,} คน** จากตารางลูกค้าทั้งหมด {result['counts']['customers']:,} คน
- สินค้าที่ถูกซื้อ: **{o['purchased_articles']:,} รหัส** จากตารางสินค้าทั้งหมด {result['counts']['articles']:,} รหัส
- ลูกค้าในตารางที่ไม่มีการซื้อในช่วง: {result['counts']['customers']-o['purchasing_customers']:,} คน ไม่รวมในฐานผู้ซื้อ
- ธุรกรรมที่เชื่อมลูกค้าไม่ได้: {j['unmatched_customer_rows']:,}; เชื่อมสินค้าไม่ได้: {j['unmatched_article_rows']:,}
- จำนวนแถวหลัง left join: {j['rows_after_left_join']:,} เท่ากับก่อน join; key ตารางมิติไม่ซ้ำและไม่หาย
- วันที่อ่านไม่ได้: {o['invalid_dates']:,}; ราคาอ่านไม่ได้: {o['invalid_prices']:,}; ราคาไม่เป็นบวก: {o['nonpositive_prices']:,}
- อายุ: ต่ำสุด {a['min_age']}, สูงสุด {a['max_age']}; อ่านไม่ได้ {a['invalid_age']:,}; นอก 0–120 ปี {a['age_outside_0_120']:,}
- อายุที่อยู่ในช่วงตรวจไม่ใช่การยืนยันความถูกต้องของอายุจริง
- price: ต่ำสุด {o['min_price']}, สูงสุด {o['max_price']}; Q25/median/Q75/P99 = {o['price_quantiles']}
- ค่าสุดโต่งของ price เป็นรายการให้ตรวจ ไม่ใช่หลักฐานว่าผิด ไม่ตัดออกอัตโนมัติ
- แถวธุรกรรมซ้ำส่วนเกิน: **{d['duplicate_excess_rows']:,}** ใน {d['duplicate_groups']:,} กลุ่มซ้ำ นับ sum(count−1) ของทั้ง 5 คอลัมน์
- เก็บแถวซ้ำทั้งหมดไว้: Kaggle ระบุว่าอาจเป็นการซื้อสินค้าชนิดเดียวกันหลายชิ้น

### ข้อมูลหาย (เฉพาะคอลัมน์ที่พบ)
| ตาราง | คอลัมน์ | จำนวน | สัดส่วน |
|---|---|---:|---:|
{missing_rows}

FN และ Active ที่ว่างยังไม่ถูกตีความเป็น inactive/false; ต้องตรวจนิยามต้นฉบับก่อนใช้

## หน้า 17: กราฟและข้อค้นพบ
1. `monthly.png`: รายการซื้อและผู้ซื้อไม่ซ้ำรายเดือน (แยกแกนและหน่วย)
2. `top_product_types.png`: Top 10 product_type_name ตามจำนวนแถวธุรกรรม ไม่ใช่จำนวน SKU ใน catalog
3. `purchase_days.png`: สัดส่วนลูกค้าตามจำนวนวันที่ซื้อไม่ซ้ำ 1 / 2 / 3–5 / 6+ วัน

### ข้อความบนสไลด์
- **{one_pct:.1f}%** ของผู้ซื้อซื้อเพียงวันเดียว และ **{repeat_pct:.1f}%** ซื้ออย่างน้อย 2 วันต่างกันตลอดช่วงข้อมูล
- **{products[0]['product_type']}** มีรายการซื้อมากที่สุด {products[0]['transaction_rows']:,} แถว หรือ **{top_pct:.1f}%** ของรายการทั้งหมด
- เดือนที่มีรายการซื้อมากที่สุดคือ {monthly_peak['month']} ({monthly_peak['transaction_rows']:,} แถว)
- คำถามต่อ: กลุ่มซื้อหลายวันกับกลุ่มซื้อวันเดียวเลือกหมวดสินค้าต่างกันหรือไม่?

### คำอธิบายตอนพูด
ข้อมูลนี้แสดงพฤติกรรมซื้อย้อนหลังในช่วงที่เผยแพร่ การนับวันซื้อช่วยเห็นความต่างเบื้องต้นเพื่อวางแผน RFM ต่อ
ลูกค้าซื้อวันเดียวไม่ได้แปลว่า churn เพราะลูกค้าแต่ละคนมีระยะติดตามต่างกัน ส่วนหมวดสินค้าที่นิยมเป็นความสัมพันธ์ที่พบ ไม่ได้อธิบายแรงจูงใจ
เดือนแรก ({monthly[0]['first_observed_date']}–{monthly[0]['last_observed_date']}) และเดือนสุดท้าย ({monthly[-1]['first_observed_date']}–{monthly[-1]['last_observed_date']}) ไม่เต็มเดือน
ไม่ใช้ระดับเดือนขอบช่วงเทียบกับเดือนเต็มโดยไม่คำนึงถึงจำนวนวัน; การไม่มีธุรกรรมบางวันไม่ได้พิสูจน์ว่าไม่มีการเก็บข้อมูล

## นิยามและข้อจำกัด
- หนึ่งแถว = รายการซื้อสินค้า; ไม่มี order ID จึงไม่ใช่หนึ่งใบสั่งซื้อ
- ผู้ซื้อไม่ซ้ำรายเดือน = distinct customer_id ภายในเดือน คนเดียวอาจถูกนับในหลายเดือน
- อัตราซื้อหลายวัน = ผู้ซื้อที่มีอย่างน้อย 2 วันซื้อ / ผู้ซื้อทั้งหมดในช่วง; ไม่ใช่ retention 30 วัน
- สัดส่วนหมวดสินค้าใช้รายการทั้งหมดเป็น denominator; mapping ที่หายแสดงเป็น Unmatched / missing
- price คงหน่วยที่เผยแพร่ ไม่แปลงเป็นบาท/SEK ไม่อ้างกำไรหรือ CLV
- sales_channel_id รายงานเป็นรหัส ยังไม่ติดป้าย online/offline
- ประเทศไม่ได้เป็นคอลัมน์ในไฟล์ธุรกรรมนี้ จึงไม่อ้างเป็นตัวแทนลูกค้าไทยหรือปี 2026
- มีข้อมูล snapshot ลูกค้า จึงไม่ใช้ age/Active/FN เป็นเหตุเชิงเวลาในการซื้อ
- ไม่ได้คำนวณ RFM, cohort หรือผลแคมเปญ; EDA ไม่พิสูจน์เหตุและผล

## แหล่งข้อมูลและการทำซ้ำ
- ดาวน์โหลดจาก S11: {SOURCE}/tree/{SHA}/data/raw
- แหล่งต้นฉบับ S10: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
- ใช้เฉพาะ base CSV ไม่ใช้ queries/qrels ที่เป็น synthetic
- รุ่นข้อมูล: `{SHA}`; ขนาดและ SHA-256 ตรวจผ่านตาม metadata ของ mirror ทั้งสามไฟล์
- checksum ไม่ได้พิสูจน์ว่า mirror เท่ากับไฟล์ Kaggle แบบ byte-for-byte เพราะยังไม่ได้ดาวน์โหลดต้นฉบับมาเทียบ
- ผลเต็ม: `summary.json`; ตารางประกอบเป็น CSV; provenance: `source_manifest.json`
- รันซ้ำ: `.venv/bin/python scripts/hm_eda.py`
- ตรวจยอดรวมกราฟเท่ากับจำนวนข้อมูล ตรวจ key/join และจำนวน customer-days อิสระด้วย assertions
''',encoding='utf-8')


if __name__ == '__main__':
    os.chdir(ROOT)
    OUT.mkdir(parents=True,exist_ok=True)
    verify_sources()
    result = analyze()
    render(result)
    print(json.dumps({k:result[k] for k in ['overview','ages','joins','duplicates','purchase_days']},default=str,ensure_ascii=False,indent=2))
