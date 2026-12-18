# Straumann USA: churn model

Script: `churn_model.py`. Run it with `python3 churn_model.py "<folder with the six CSVs>"`; it takes about 2 minutes.
Outputs land in `outputs/churn_*`. `churn_scores_test.csv` holds customer IDs: keep it private.

## Question

Which active customers will stop buying in the next six months, and which of them matter most in dollars?

## Setup

- **Unit:** a customer with at least one order in the 365 days before a cutoff date.
- **Label:** churn = 1 if the customer places **no order in the next 180 days**.
- **Features:** 22 behavioral and account features, built only from orders on or before the cutoff,
  looking back at most 365 days. They cover recency, how overdue the customer is against their own usual
  gap between orders, order counts over 30/90/180/365 days, spend, active months, product mix
  (implant and restorative share), eShop share, basket size, customer group, and DSO status.
- **Train:** snapshots at 31 Dec 2022 and 30 Apr 2023 (98,679 customer-snapshots, 39.1% churn).
- **Test, out-of-time:** snapshot at 31 Oct 2023 (50,748 customers, 39.4% churn). Its label window
  ends 28 Apr 2024, the last date in the data, and no test label overlaps a training label window.
- **Tuning:** 5-fold cross-validation grouped by customer, over an 8-setting grid for gradient boosting.

## Results on the held-out period

| Model | ROC AUC | PR AUC | Top-decile churn rate | Top-decile lift | Brier |
|---|---|---|---|---|---|
| Recency only (baseline) | 0.751 | 0.626 | 70.3% | 1.78× | n/a |
| Logistic regression | 0.818 | 0.695 | 75.1% | 1.91× | 0.169 |
| **Gradient boosting** | **0.820** | **0.698** | **75.2%** | **1.91×** | **0.167** |

- Cross-validated AUC on the training periods (0.813) is close to the test AUC (0.820). The model holds up
  on a period it never saw.
- **Calibration:** predicted and actual churn agree within 2 points in every decile (for example, 74% vs. 75%
  in the riskiest decile and 11.5% vs. 11.5% in decile 8). The probabilities can be used as probabilities.
- **High-value customers** (≥ $10K in the prior year, 8,973 accounts) churn far less (8.2%), and the model
  ranks them well: **AUC 0.93**.
- Gradient boosting barely beats logistic regression. The simpler, explainable model is a fair choice
  for production.

## What drives churn (permutation importance, test set)

1. **Overdue vs. their own rhythm:** days since the last order divided by the customer's usual gap. The
   strongest signal by far.
2. **Active months in the last year:** buying consistency.
3. **Recency.**
4. **Customer group:** general dentists churn most (41.5%), surgeons least (16.4%).
5. **Order count in the last year**, then implant share of spend and DSO status.

eShop share, average order value and short-term trend add little once those are known.

## Business use: who should the retention team call?

Ranking by churn probability alone mostly surfaces small accounts: the top 10% by probability hold only 11%
of the prior-year revenue that later churned. Ranking by **expected value at risk** (probability ×
prior-year spend) fixes that:

| Accounts called (ranked by expected value at risk) | Share of customers | Precision (actually churned) | Churned revenue captured |
|---|---|---|---|
| 500 | 1% | 59% | $9.5M (29%) |
| 1,000 | 2% | 50% | $13.1M (40%) |
| 2,500 | 5% | 41% | $18.9M (58%) |
| 5,075 | 10% | 34% | $22.6M (70%) |

In the test period, $32.5M of prior-year revenue sat with customers who then churned. A call list of the
top 1,000 accounts reaches 40% of it. The revenue saved depends on how many calls succeed, which a holdout
test should measure: if 20% of reached churners are retained, that is about $2.6M a year from the
1,000-account list.

## Leakage found and fixed

The first version scored a test AUC of 0.81 with **region** as the top feature, and cross-validated AUC (0.89)
was far above test AUC. Two problems:

1. **Region is blank for every 2022 order** and filled in only from 2023. "Unknown region" therefore meant
   "never ordered after 2022", which is the answer leaking into a feature. Region is now excluded, and
   customer group and DSO status are taken only from orders on or before the cutoff.
2. **Tenure and total orders grew with each later cutoff** because the data starts in January 2022, so they
   partly encoded the snapshot date. All behavioral features now use the same 365-day lookback.

After the fixes, cross-validated and test AUC agree (0.813 vs. 0.820), calibration is tight, and the top
features are behavioral.

## Limits

- Churn is defined as 180 days without an order. Some dental practices order seasonally, so a different
  window changes the base rate.
- Tenure is censored at January 2022, so the model cannot separate new customers from long-standing ones
  that were quiet early in 2022.
- The data has no margin, service or competitor information, so value at risk is revenue, not profit.
- A model ranks risk; only a retention test shows how much revenue a call actually saves.
