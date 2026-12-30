# H&M Customer Segmentation from Purchase Behavior

A Marketing Analytics course project (DSI 313) on how H&M customers in this dataset differ in their purchase behavior.

- Data period: 20 Sep 2018 – 22 Sep 2020
- 31,788,324 purchased-item rows, 1,362,281 purchasing customers, 104,547 purchased article IDs
- All rows are used, with no sampling
- One row is one purchased item, not one order
- Chart labels are in Thai; each chart is explained in English below

## 1. Data Quality

| Check | Result |
|---|---|
| Missing values in transaction data | 0 |
| Unmatched customer / article IDs | 0 / 0 |
| Unreadable dates or prices, or price ≤ 0 | 0 |
| Missing customer age | 15,861 customers (1.16%) |
| Blank `FN` / `Active` | 65.24% / 66.15% (not interpreted as customer status) |
| Excess exact-duplicate rows | 2,974,905 rows (kept, as they may be multiple units) |

## 2. Purchase Overview

### Monthly purchases and buyers
![Monthly purchased items and unique buyers](output/eda/monthly.png)

Purchases peak in June 2019 (1.91 million rows). The first and last months are partial.

### Top product types
![Top 10 product types](output/eda/top_product_types.png)

Trousers rank first, at 13.3% of purchased-item rows.

### Purchase days per customer
![Distinct purchase days per customer](output/eda/purchase_days.png)

32.9% of customers bought on only one day, and 34.4% bought on six or more days.

## 3. Deeper Exploration

### Time from first to second purchase day
![Days from first to second purchase day](output/eda_deep_dive/p26_1_gap_hist.png)

The median is 44 days, among customers who have a second purchase day (the chart shows up to 182 days, or 26 weeks).

| Within | Share who returned |
|---|---:|
| 30 days | 28.1% |
| 60 days | 39.6% |
| 90 days | 47.1% |

The table counts only customers with a complete follow-up window.

### Sales channels
![Share by sales channel](output/eda_deep_dive/p26_2_channels.png)

Channels are reported by code, because nothing confirms which code is online or in-store.

### Age and purchase days
![Average purchase days by age group](output/eda_deep_dive/p26_3_age.png)

Ages 25–34 have the highest average (7.5 purchase days per customer). Customers with no age are excluded.

### Price by product group
![Price by product group](output/eda_deep_dive/p26_4_price.png)

Prices are in the dataset's own units; the currency is unknown.

### Category on first purchase day → second purchase day

| First purchase day | Second purchase day | Customers |
|---|---|---:|
| Trousers | Trousers | 102,670 |
| Sweater | Sweater | 78,026 |
| Sweater | Trousers | 68,634 |
| Trousers | Sweater | 57,594 |
| Dress | Dress | 47,425 |

## 4. RFM and Repeat Purchase

- **R (Recency):** days from the last purchase to the reference date
- **F (Frequency):** number of distinct purchase days
- **M (Monetary):** total price

Customers are scored 1–5 and grouped into six segments. The rules are in [`scripts/rfm_numbers.py`](scripts/rfm_numbers.py).

Two points about these rules:

- Scores are equal-sized fifths, so customers with the same value can get different scores (ties are split by customer ID). For example, customers with two purchase days fall in both F=2 and F=3.
- "At risk high-value" uses only R ≤ 2 and F ≥ 4. It has no M condition, so "high-value" here means frequent in the past.

For the holdout test, segments are built from data up to 22 Jun 2020 and evaluated on 23 Jun – 22 Sep 2020 (92 days). Customers whose first purchase was after 22 Jun 2020 have no segment, so they are not in the table. There are 74,185 of them, with 8.3% of all spend in that period. The spend shares below are shares of spend by existing customers only.

| Segment | Customers | Returned | Share of existing-customer spend |
|---|---:|---:|---:|
| Champions | 295,380 | 75.5% | 64.9% |
| Loyal / active | 297,377 | 45.3% | 21.2% |
| At risk high-value | 65,947 | 31.2% | 3.2% |
| New / promising | 99,364 | 22.7% | 3.2% |
| Middle | 194,889 | 15.8% | 4.2% |
| Hibernating | 335,139 | 7.3% | 3.2% |

![RFM holdout results: return rate, and share of customers vs share of spend](output/rfm_charts/rfm_holdout.png)

Champions are 22.9% of customers but account for 64.9% of existing-customer spend in the holdout period (59.6% of all spend).

### CLV proxy (value over the next 92 days)

| Segment | Share of existing-customer spend | Average per customer (price) |
|---|---:|---:|
| Champions | 64.9% | 0.213 |
| Loyal / active | 21.2% | 0.069 |
| At risk high-value | 3.2% | 0.048 |
| New / promising | 3.2% | 0.031 |
| Middle | 4.2% | 0.021 |
| Hibernating | 3.2% | 0.009 |

Champions and Loyal / active together account for 86.1% of existing-customer spend between 23 Jun and 22 Sep 2020 (79.0% of all spend). Averages include every customer in the segment, including those who did not return.

This value is for ranking segments. It is not lifetime revenue or profit, because the data has no cost or currency.

### Monthly cohorts
![Monthly cohort retention](output/rfm_charts/p31_4_cohort.png)

Every other cohort is shown. September 2020 has data only up to the 22nd. For cohorts from September 2019 onward, the last cell in the chart is that month, so it is lower than a full month would be.

## 5. Repeat Purchase Model

This is a check on RFM: can a model rank customers who will buy again better than the six segments?

- **Target:** whether an existing customer buys again in the next 92 days
- **Train:** data up to 22 Mar 2020, outcome from 23 Mar to 22 Jun 2020
- **Test:** data up to 22 Jun 2020, outcome from 23 Jun to 22 Sep 2020
- **Inputs:** either R, F, M only, or 15 features (R, F, M, recent activity, items, channel code, age and product groups)
- Settings are fixed in advance and nothing is tuned on the test period

"Top group return rate" takes the highest-scored customers, as many as there are Champions, and shows the share who bought again.

| Method | Top group return rate | AUC | Brier score (lower is better) |
|---|---:|---:|---:|
| RFM six segments | 75.5% | 0.812 | 0.163 |
| Logistic regression (R, F, M) | 77.4% | 0.837 | 0.153 |
| Logistic regression (15 features) | 77.5% | 0.835 | 0.153 |
| LightGBM (R, F, M) | 77.8% | 0.839 | 0.152 |
| LightGBM (15 features) | 77.8% | 0.839 | 0.152 |

![Return rate among the highest-scored customers, by method](output/model/model_compare.png)

The chart shows the return rate when the top 10% to 100% of customers are selected. The models' lead is largest when only a few customers are selected (about 89% against 76% at 10%) and almost gone from 50% upward. The extra features add little beyond R, F and M.

![Feature importance in the 15-feature LightGBM model](output/model/feature_importance.png)

The number of purchase days matters most, followed by days since the last purchase.

The model predicts who is likely to buy again. It does not predict how much they will spend or whether a campaign would change their behaviour. It was tested on one period only, and both outcome windows fall in 2020, during the COVID-19 pandemic. The results are in [`output/model/repeat_model.json`](output/model/repeat_model.json).

## Limitations

- The dataset has no country column, so it does not represent Thai customers.
- There is no cost, profit, currency or order ID.
- The results are associations, not causes, and no campaign has been tested.

## How to Run

Raw data is not in this repository. Download `articles.csv`, `customers.csv` and `transactions_train.csv` from the [Microsoft mirror](https://huggingface.co/datasets/microsoft/hnm-search-data/tree/ac68fe6c5372c7f0bbfe0b7a6510f9e17addc81f/data/raw) and place them in `data/raw/`. The original is on [Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data).

Requires Python 3.12 or later.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Mac/Linux: .venv/bin/python
.venv/Scripts/python scripts/hm_eda.py
.venv/Scripts/python scripts/fill_numbers.py
.venv/Scripts/python scripts/rfm_numbers.py
.venv/Scripts/python scripts/eda_charts_p26.py
.venv/Scripts/python scripts/rfm_holdout_chart.py
.venv/Scripts/python scripts/repeat_model.py
```
