# Straumann USA: customer and category analytics

**Who buys, what they buy together, and who stops buying.** I analyzed 3.2 million order lines from a dental implant manufacturer and turned them into three sized recommendations: protect the top customers, win back a missing add-on, and call at-risk accounts before they leave.

📊 **[Full deck (PDF, 13 slides)](slides/straumann-insights-deck.pdf)** · 📄 **[Executive summary (PDF, 1 slide)](slides/executive-summary.pdf)** · 🔬 **[Technical notes](docs/RESULTS.md)**

![Executive summary](slides/executive-summary.png)

---

## In 30 seconds

| Finding | Evidence | Move | Size |
|---|---|---|---|
| Revenue is concentrated | **13% of customers drive 78% of revenue** (RFM segmentation) | Dedicated coverage for the 8,969 "Champions" | Protects the core |
| A missing add-on | **31% of implant clinics buy no healing parts** from Straumann, despite $37.7M of implant spend | Targeted win-back, tested with a holdout | **$0.3–1.6M a year** at 5–25% uptake |
| Churn is predictable | Churn model **AUC 0.82** (vs. 0.75 baseline), stable at 0.815–0.821 across 5 monthly backtests | Weekly call list ranked by dollars at risk | **$13.1M** of at-risk revenue in reach |

I also corrected three problems in the original analysis: a market basket rule read in the wrong direction, a churn feature that leaked the outcome, and a sizing that counted routine restocking as lost sales.

---

## The data

Six order-line files from Straumann USA's sales system, Jan 2022 to Apr 2024 (eShop and rep-assisted sales).

| | |
|---|---|
| Order lines | 3,167,194 |
| Orders | 1,024,189 |
| Customers | 68,805 dental clinics, labs and institutions (19 customer groups) |
| SKUs | 7,429 (7 product lines, 67 product groups) |
| Net order value | $1.33B |
| Fields | Order date, order number, SKU, net value, channel, product hierarchy, customer number, customer group, region |

There are no cost or margin fields, so every ranking is on revenue.

> **The raw data is not in this repo.** It was provided by the sponsor under a confidentiality agreement. This repo holds the code, the write-ups and the slides, with aggregate results only. There are no customer-level records or customer IDs.

---

## Questions and methods

| Business question | Method | Tools |
|---|---|---|
| Where does the money come from? | SKU Pareto; revenue by product line × channel × month | SQL (SQLite) |
| Who are the valuable customers? | RFM scoring into four segments; K-means clustering | pandas, scikit-learn |
| What sells together? | Association rules (support, confidence, lift), rerun quarter by quarter | pandas |
| What is the add-on gap worth? | Customer-level sensitivity model (5–25% uptake), a coincidence test against random dates, and a year-ahead check | pandas, NumPy |
| How should it be tested? | Two-proportion power calculation for a clinic-level holdout | SciPy |
| Who will stop buying? | Gradient boosting vs. logistic regression vs. a recency baseline; out-of-time test; walk-forward backtest | scikit-learn |

---

## Highlights

### 1. The healing-parts gap, and how it was sized properly

Implants and healing parts (the cap placed on an implant while the gum heals) are bought together 2.2× more often than chance. But 63% of implant orders have no healing parts, which first looked like a **$1.8–8.9M** opportunity.

I tested whether that was real. For each implant order without healing parts, I checked whether the clinic bought healing parts within ±N days, and compared that with five random dates for the same clinic:

| Window | Near the implant order | Near a random date |
|---|---|---|
| ±7 days | 29.5% | 30.0% |
| ±30 days | 55.1% | 54.2% |
| ±90 days | 72.5% | 71.3% |

The two are nearly identical. Clinics restock healing parts on their own schedule, so most "missing" add-ons aren't lost sales.

The real gap is at the **customer** level: **3,994 clinics (31%) bought implants all year but no healing parts from Straumann**, so they are very likely buying them elsewhere. That's **$0.3–1.6M a year** at 5–25% uptake (up to $3.3M including light buyers).

The opportunity held steady a year later: the 2022 list came within 3% of what the same clinics showed in 2023. A 12-week holdout with 1,241 clinics per arm can detect a 4.5-point lift.

### 2. A churn model built to be used

- **Churn** means no order in the 180 days after a cutoff. The model uses 22 features, all taken from data before the cutoff.
- **The top signal** is being overdue against a customer's *own* reorder rhythm.
- **A leak, caught:** the first version's top predictor was "region", which is blank for every 2022 order, so "unknown region" really meant "never ordered again". Removing it brought cross-validation and test AUC into line (0.81 vs. 0.82).
- **Rank by dollars, not probability:** the top 10% of customers by churn probability hold only 11% of churned revenue. Ranked by *probability × last year's spend*, they hold 70%.

### 3. Category and channel roles

- **Product lines:** implants are 64% of value, but restorative parts reach 89% of customers.
- **Channel:** Digital Enablers (scanners, software) sell at 5× the order size through reps, while restorative parts suit easy online reordering.
- **eShop growth:** eShop customers grew 21.5% year over year, against 2.3% offline.

---

## The deck

| | |
|---|---|
| ![](slides/deck/02-answer.png) **The answer first** | ![](slides/deck/03-brief.png) **The brief** |
| ![](slides/deck/04-category.png) **Category** | ![](slides/deck/05-customers.png) **Customers** |
| ![](slides/deck/06-channel.png) **Channel** | ![](slides/deck/07-churnmodel.png) **Churn model** |
| ![](slides/deck/08-calllist.png) **Call list** | ![](slides/deck/09-basket.png) **Basket** |
| ![](slides/deck/10-sizing.png) **Sizing the gap** | ![](slides/deck/11-moves.png) **Recommendations** |
| ![](slides/deck/12-bridge.png) **Fit for a category role** | ![](slides/deck/13-next.png) **Next steps** |

---

## Repository structure

```
├── slides/
│   ├── straumann-insights-deck.pdf   13-slide insights deck
│   ├── executive-summary.pdf         one-slide recommendation
│   └── deck/                         slide images
├── analysis/
│   ├── analysis.py          SKU Pareto, channel, RFM segments, association rules, sizing
│   ├── churn_model.py       churn model with an out-of-time test
│   ├── backtest.py          walk-forward churn backtest; basket rules by quarter
│   ├── sizing_backtest.py   order-level sizing, mined on 2022 and sized on 2023
│   ├── window_check.py      coincidence test: separate purchases vs. random dates
│   ├── wallet_gap.py        customer-level win-back sizing, year-ahead check, holdout design
│   ├── churn_features.py    shared snapshot features
│   ├── categories.py        product group → category mapping
│   └── sql/                 SQL queries (SKU performance, category × channel × month, RFM base)
└── docs/
    ├── RESULTS.md           full results, step by step
    ├── CHURN_MODEL.md       churn model design and results
    └── BACKTEST.md          backtests of the churn model and the sizing
```

## Reproducing

The scripts rerun every number from the six raw files (about 10 minutes in total). The data itself is not included.

```bash
pip install -r requirements.txt
cd analysis
python3 analysis.py "/path/to/sponsor/csvs" straumann.sqlite   # builds the SQLite DB + core results
python3 churn_model.py "/path/to/sponsor/csvs"
python3 backtest.py "/path/to/sponsor/csvs"
python3 sizing_backtest.py straumann.sqlite
python3 window_check.py straumann.sqlite
python3 wallet_gap.py straumann.sqlite
```

Outputs land in `analysis/outputs/`, which is ignored by git.

---

## About

This started as a Northeastern University ALY6980 capstone (Group 6, Spring 2024) with Straumann USA as the industry sponsor. I later rebuilt it as a reproducible pipeline and extended it with the churn model, the backtests and the corrected sizing.

This is an independent academic project. It is not affiliated with or endorsed by Straumann, and the figures are revenue, not margin.

**Sahil Sood** · SQL · Python (pandas, scikit-learn) · data storytelling
