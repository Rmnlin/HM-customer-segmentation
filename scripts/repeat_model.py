"""Predict whether a customer buys again in the next 92 days, and compare with RFM.

Split by time, so the models never see the period they are scored on:
  train: features up to 2020-03-22, label = bought 2020-03-23 .. 2020-06-22
  test:  features up to 2020-06-22, label = bought 2020-06-23 .. 2020-09-22
Hyperparameters are fixed in advance; nothing is tuned on the test period.
Age comes from the customer snapshot, so it is not strictly as of the cutoff.
Run after scripts/fill_numbers.py (reads data/hm_numbers.duckdb, writes nothing to it).
"""
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/model'
TRAIN_CUTOFF, TEST_CUTOFF = '2020-03-22', '2020-06-22'
WINDOW = 92
SEED = 42
GROUPS = ['Garment Upper body', 'Garment Lower body', 'Garment Full body',
          'Underwear', 'Swimwear', 'Accessories']
FEATURES = ['recency_days', 'purchase_days', 'spend', 'tenure_days', 'purchase_days_90d',
            'spend_90d', 'items', 'channel2_share', 'age'] + [
            'share_' + g.lower().replace(' ', '_') for g in GROUPS]

db = duckdb.connect(str(ROOT / 'data/hm_numbers.duckdb'), read_only=True)
db.execute("SET memory_limit='4GB'")
db.execute(f"SET temp_directory='{(ROOT / 'data/duckdb_tmp').as_posix()}'")


def load(cutoff):
    """One row per customer who bought on or before the cutoff."""
    shares = ', '.join(
        f"avg(CASE WHEN a.product_group_name = '{g}' THEN 1.0 ELSE 0 END) AS g{i}"
        for i, g in enumerate(GROUPS))
    group_cols = ', '.join(f'b.g{i}' for i in range(len(GROUPS)))
    cur = db.execute(f"""
      WITH b AS (
        SELECT t.customer_id,
               DATE '{cutoff}' - max(t.t_dat) AS rec,
               count(DISTINCT t.t_dat) AS freq,
               sum(t.price) AS mon,
               DATE '{cutoff}' - min(t.t_dat) AS tenure,
               count(DISTINCT t.t_dat) FILTER (WHERE t.t_dat > DATE '{cutoff}' - 90) AS freq90,
               coalesce(sum(t.price) FILTER (WHERE t.t_dat > DATE '{cutoff}' - 90), 0) AS mon90,
               count(*) AS items,
               avg(CASE WHEN t.sales_channel_id = 2 THEN 1.0 ELSE 0 END) AS ch2,
               {shares}
        FROM tx t JOIN art a USING (article_id)
        WHERE t.t_dat <= DATE '{cutoff}' GROUP BY 1),
      sc AS (
        SELECT *, ntile(5) OVER (ORDER BY rec DESC, customer_id) r,
               ntile(5) OVER (ORDER BY freq, customer_id) f,
               ntile(5) OVER (ORDER BY mon, customer_id) m FROM b),
      later AS (
        SELECT DISTINCT customer_id FROM tx
        WHERE t_dat > DATE '{cutoff}' AND t_dat <= DATE '{cutoff}' + {WINDOW})
      SELECT b.rec, b.freq, b.mon, b.tenure, b.freq90, b.mon90, b.items, b.ch2, c.age,
             {group_cols},
             CASE WHEN r>=4 AND f>=4 AND m>=4 THEN 0
                  WHEN r<=2 AND f>=4 THEN 1
                  WHEN r>=3 AND f>=3 THEN 2
                  WHEN r>=4 AND f<=2 THEN 3
                  WHEN r<=2 AND f<=2 THEN 5
                  ELSE 4 END AS segment,
             (l.customer_id IS NOT NULL)::INTEGER AS y
      FROM sc b LEFT JOIN cust c USING (customer_id) LEFT JOIN later l USING (customer_id)
      ORDER BY b.customer_id""")
    data = cur.fetchnumpy()
    cols = list(data)
    x = np.column_stack([np.ma.filled(data[c].astype('float32'), np.nan) for c in cols[:-2]])
    return x, np.asarray(data['segment']), np.asarray(data['y'])


def evaluate(y, score, top_n):
    top = np.argsort(-score, kind='stable')[:top_n]
    return {'auc': round(float(roc_auc_score(y, score)), 4),
            'brier': round(float(brier_score_loss(y, score)), 4),  # lower is better
            'top_return_pct': round(100 * float(y[top].mean()), 1),
            'top_share_of_returners_pct': round(100 * float(y[top].sum() / y.sum()), 1)}


x_train, seg_train, y_train = load(TRAIN_CUTOFF)
x_test, seg_test, y_test = load(TEST_CUTOFF)
assert x_train.shape[1] == len(FEATURES)
top_n = int((seg_test == 0).sum())  # as many customers as there are Champions

# RFM baseline: each segment's score is its return rate in the training period.
rates = np.array([y_train[seg_train == s].mean() for s in range(6)])
scores = {'rfm_segments': rates[seg_test]}

logit = make_pipeline(
    SimpleImputer(strategy='median'),
    FunctionTransformer(np.log1p),  # all features are non-negative and skewed
    StandardScaler(),
    LogisticRegression(max_iter=1000))
logit.fit(x_train, y_train)
scores['logistic_regression'] = logit.predict_proba(x_test)[:, 1]

gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                         min_child_samples=200, random_state=SEED, deterministic=True,
                         force_row_wise=True, verbose=-1)
gbm.fit(x_train, y_train)
scores['lightgbm'] = gbm.predict_proba(x_test)[:, 1]

# Same settings on R, F, M only, to see what the extra features add beyond
# not squashing R, F, M into six segments.
for name, model in (('logistic_rfm_only', clone(logit)), ('lightgbm_rfm_only', clone(gbm))):
    model.fit(x_train[:, :3], y_train)
    scores[name] = model.predict_proba(x_test[:, :3])[:, 1]

# Importance = drop in test AUC when one feature is shuffled (50k-customer sample).
sample = np.random.default_rng(SEED).choice(len(y_test), 50_000, replace=False)
imp = permutation_importance(gbm, x_test[sample], y_test[sample], scoring='roc_auc',
                             n_repeats=3, random_state=SEED)

res = {
    'train': {'cutoff': TRAIN_CUTOFF, 'customers': len(y_train),
              'return_pct': round(100 * float(y_train.mean()), 1)},
    'test': {'cutoff': TEST_CUTOFF, 'customers': len(y_test),
             'return_pct': round(100 * float(y_test.mean()), 1)},
    'top_n': top_n,
    'models': {name: evaluate(y_test, s, top_n) for name, s in scores.items()},
    'lightgbm_importance_auc_drop': {
        FEATURES[i]: round(float(imp.importances_mean[i]), 4)
        for i in np.argsort(-imp.importances_mean)},
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'repeat_model.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
print(json.dumps(res, indent=2))

# Charts
plt.rcParams.update({'font.family': ['Leelawadee UI', 'Tahoma', 'DejaVu Sans'], 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})

# 1. Return rate among the top x% of customers by score. RFM segments have many
# ties (one score per segment), broken here by customer ID order.
pct = np.arange(10, 101, 10)
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
for name, label, color, style in (
        ('lightgbm', 'LightGBM (ทุกตัวแปร)', '#B71937', '-'),
        ('logistic_rfm_only', 'Logistic (R, F, M)', '#536173', '--'),
        ('rfm_segments', 'RFM 6 กลุ่ม', '#C9A227', '-')):
    ranked = y_test[np.argsort(-scores[name], kind='stable')]
    ax.plot(pct, [100 * ranked[:len(ranked) * p // 100].mean() for p in pct],
            color=color, ls=style, lw=2.5, marker='o', label=label)
ax.axhline(res['test']['return_pct'], color='#999999', lw=1, ls=':',
           label=f"เฉลี่ยทุกคน {res['test']['return_pct']}%")
ax.set_xticks(pct)
ax.set_ylim(0, 100)
ax.set_xlabel('เลือกลูกค้าคะแนนสูงสุดกี่ %')
ax.set_ylabel('% ที่กลับมาซื้อใน 92 วัน')
ax.set_title('โมเดลเลือกคนที่กลับมาซื้อได้ดีแค่ไหน', loc='left', fontweight='bold')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / 'model_compare.png')
plt.close(fig)

# 2. Permutation importance of the full LightGBM model.
names = {'recency_days': 'ซื้อล่าสุดกี่วันก่อน', 'purchase_days': 'จำนวนวันที่ซื้อ',
         'items': 'จำนวนชิ้น', 'age': 'อายุ', 'spend': 'ยอดซื้อรวม',
         'tenure_days': 'เป็นลูกค้ามากี่วัน'}
top = list(res['lightgbm_importance_auc_drop'].items())[:6][::-1]
fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
bars = ax.barh([names.get(k, k) for k, _ in top], [v for _, v in top], color='#B71937')
ax.bar_label(bars, fmt='%.3f', padding=4)
ax.set_xlim(0, max(v for _, v in top) * 1.15)
ax.set_xlabel('AUC ลดลงเท่าไรเมื่อสลับค่าตัวแปรนั้น')
ax.set_title('ตัวแปรที่สำคัญที่สุด 6 อันดับ (LightGBM)', loc='left', fontweight='bold')
fig.tight_layout()
fig.savefig(OUT / 'feature_importance.png')
plt.close(fig)
