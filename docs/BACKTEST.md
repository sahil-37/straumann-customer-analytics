# Backtests

Script: `backtest.py`. Run it with `python3 backtest.py "<folder with the six CSVs>"`; it takes about 2 minutes.
Outputs: `outputs/backtest_churn.csv`, `outputs/backtest_rules_by_quarter.csv`, `outputs/backtest_summary.json`.

## A. Churn model, walk-forward (expanding window)

Snapshots are taken at every month end from Dec 2022 to Oct 2023. For each test month T, the model trains only on
snapshots whose 180-day outcome window had closed by T, so every training label was knowable on that date.
Hyperparameters are fixed to the values chosen in `churn_model.py`; nothing is tuned on the test folds.

| Test month | Trained on | Actual churn | Mean predicted | AUC, gradient boosting | AUC, logistic | AUC, recency baseline | Churned revenue in top 2% |
|---|---|---|---|---|---|---|---|
| Jun 2023 | 1 snapshot | 40.9% | 37.2% | 0.817 | 0.814 | 0.751 | 41% |
| Jul 2023 | 2 | 40.7% | 38.0% | 0.815 | 0.812 | 0.745 | 39% |
| Aug 2023 | 3 | 40.3% | 38.2% | 0.818 | 0.815 | 0.749 | 42% |
| Sep 2023 | 4 | 39.5% | 38.6% | 0.818 | 0.815 | 0.748 | 43% |
| Oct 2023 | 5 | 39.4% | 38.6% | 0.821 | 0.817 | 0.751 | 42% |

- AUC ranges from 0.815 to 0.821 (mean 0.818), about 7 points above the recency baseline in every month.
- The model under-predicts churn slightly. The gap shrinks from 3.7 points with one training snapshot to
  0.8 points with five.
- Accounts ranked by dollars at risk: the top 2% hold 39–43% of the revenue that churns, in every month.

## B. Bundle rules by quarter

| Quarter | Implants → Healing: confidence | Lift | SKU 025.4101 → 025.4201: confidence | Lift |
|---|---|---|---|---|
| 2022 Q1 | 38.9% | 2.38 | 60.1% | 6.4 |
| 2022 Q2 | 38.9% | 2.32 | 60.5% | 6.9 |
| 2022 Q3 | 38.9% | 2.30 | 61.5% | 7.1 |
| 2022 Q4 | 37.5% | 2.17 | 60.4% | 7.9 |
| 2023 Q1 | 38.2% | 2.24 | 61.0% | 7.4 |
| 2023 Q2 | 37.4% | 2.19 | 61.7% | 8.0 |
| 2023 Q3 | 36.2% | 2.12 | 61.5% | 8.5 |
| 2023 Q4 | 35.9% | 2.07 | 60.0% | 9.2 |
| 2024 Q1 | 35.6% | 2.08 | 60.4% | 8.9 |

(2024 Q2 is excluded: it holds only April.)

- **Implants → Healing** lift stays above 2.0 every quarter, so the pair is real and persistent. But the attach
  rate slid by about 3 points over two years, so the bundle gap is widening.
- **The SKU pair** has steady confidence (60–62%). Its lift rises only because the antecedent SKU's volume is falling.

## C. Bundle sizing base, out of time (`sizing_backtest.py`)

Uptake cannot be backtested, because no bundle prompt ever ran. The other two inputs can: how many orders miss
the add-on, and what the add-on is worth. Had we sized in January 2023 from 2022 alone (pairs mined on 2022,
2022 missed orders net of separate purchases within 30 days, 2022 add-on value), how close would we have been?

| Bundle | Forecast base from 2022 | Actual 2023 base | Error |
|---|---|---|---|
| Implants → Healing Components | $13.58M | $15.94M | −14.8% |
| 025.4101 → 025.4201 | $1.89M | $1.83M | +3.5% |
| 025.2101 → 025.2201 | $831K | $806K | +3.1% |
| 025.2201 → 025.4201 | $769K | $804K | −4.3% |
| 025.2101 → 025.4101 | $645K | $656K | −1.7% |
| 025.4202 → 025.4101 | $254K | $244K | +3.9% |

Base = missed orders × average add-on value, before any uptake is applied.

- **The SKU bases are predictable to within ±4% a year ahead.** A prior-year sizing is a fair planning number.
- **The implant base was 15% low:** 2023 had more implant orders and a lower attach rate (section B), so 2023 held
  more missed orders (38,533 vs 32,217). A prior-year sizing understates a gap that is widening.

## D. Healing-parts non-buyers, a year ahead (`wallet_gap.py`)

The final sizing targets named clinics: implant customers with no healing-parts order in the year. Had the list
been drawn from 2022 and sized in January 2023:

| Check | Clinics | Forecast base | Actual base, same clinics | Difference |
|---|---|---|---|---|
| 2022 non-buyers followed into 2023 | 3,622 | $5.69M | $5.54M | −2.6% |
| 2023 non-buyers followed into Jan–Apr 2024 (four months) | 3,994 | $6.51M a year | $2.37M in four months | on pace (36% of the year’s base in 32% of the year) |

Base = implant orders without healing parts × average healing order value, before uptake.

- **The list is stable.** 64% of 2022 non-buyers were still implant customers in 2023, and 57% of those again
  bought no healing parts; 29.5% bought some, with no campaign. The test's holdout arm measures that natural
  drift, so the campaign is credited only with the lift above it.

