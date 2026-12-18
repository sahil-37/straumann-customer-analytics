# Straumann USA capstone: replication results

> **Bundle sizing, current answer (section 4c):** 31% of implant customers (3,994 clinics, $37.7M of implant spend)
> bought no healing parts from Straumann in 2023; winning 5–25% of their implant orders is worth $0.33M–1.63M a year
> ($0.65M–3.26M including light buyers). Sections 4 and 4b show how the order-level figures were refined to get here.

Every figure below is produced by `analysis.py` from the six sponsor order files
(2022–2024, eShop and non-eShop). Rerun with:

```
python3 analysis.py "<folder with the six CSVs>" [path for the SQLite working DB]
```

Requires pandas, numpy and scipy. SQL lives in `sql/`; Tableau-ready extracts land in `outputs/`.
`outputs/rfm_customers.csv` holds the sponsor's customer IDs: keep it private and out of GitHub.

## 1. Data and SKU performance (SQL + Python)

| Measure | Value |
|---|---|
| Order lines | 3,167,194 |
| Orders | 1,024,189 |
| SKUs (material numbers) | 7,429 |
| Customers | 68,805 |
| Period | 1 Jan 2022 – 28 Apr 2024 |
| Net value | $1.327B |
| SKUs that make up 80% of value | 341 |
| Top 400 SKUs ("core assortment") | 82.8% of value, 67.7% of order lines |

The biggest SKUs are BLAT TiZr implants (021.5310 at $35.4M, 021.7310 at $33.0M) and one intraoral scanner ($23.5M).
Source: `sql/01_sku_performance.sql` → `outputs/sku_performance.csv`.

## 2. Four RFM segments (the team's rule)

The team's rule from `Market_BasketAnalysis.ipynb`, using quartile R, F and M scores:

| Segment | Customers | Share of customers | Share of revenue | Avg. days since last order | Avg. orders | Avg. spend |
|---|---|---|---|---|---|---|
| Champions | 8,969 | 13.0% | 78.3% | 10 | 74.5 | $115,800 |
| Low Potential | 36,145 | 52.5% | 11.9% | 316 | 4.3 | $4,386 |
| Potential Revivals | 11,692 | 17.0% | 7.7% | 285 | 6.5 | $8,792 |
| Needs Nurturing | 11,999 | 17.4% | 2.0% | 48 | 10.2 | $2,233 |

Revenue by segment matches the original notebook output (Champions $1.0386B, Low Potential $158.5M,
Potential Revivals $102.8M, Needs Nurturing $26.8M).

## 3. Market basket (association rules)

Category level (team mapping, 1,024,189 orders, min support 1%):

| Rule | Support | Confidence | Lift |
|---|---|---|---|
| Implants → Healing Components | 11.2% | 37.3% | 2.19 |
| Healing Components → Implants | 11.2% | 65.8% | 2.19 |
| Restorative Solutions → Abutments | 1.8% | 41.0% | 1.89 |
| Bone Substitutes → Healing Components | 1.1% | 23.0% | 1.35 |

These match the capstone report. Note the direction: 37.3% of implant orders contain healing parts, not 65.8%.

Core-SKU level (top 400 SKUs, 821,759 orders, min support 0.5%): 126 rules. The strongest are component pairs
within a family (for example SRA abutment parts 115.276/115.279, lift 69.5). See `outputs/rules_core_sku.csv`.

## 4. Cross-sell sensitivity (5–25% uptake)

Method: take the orders that contain the first item but not the second. Assume a share of them (the uptake)
add the second item at its average value per order. `sizing_backtest.py` adds two refinements to the first
pass in `analysis.py`:

1. **Pairs found on one year, sized on the next.** Rules are mined on 2022 orders only (same thresholds: category
   pairs at 1% support; core-SKU pairs among the top 400 SKUs by 2022 sales at 0.5% support, lift > 2,
   confidence ≥ 20%, top five by support). The opportunity is counted on 2023 orders, which the rule search never saw.
2. **Missed orders that were not really missed are dropped.** If the same customer bought the second item in
   another order within 30 days either side, the order is not a lost add-on.

| Bundle (mined on 2022) | 2023 orders without the add-on | …and no separate purchase within 30 days | Avg. add-on value | 5% | 10% | 15% | 20% | 25% |
|---|---|---|---|---|---|---|---|---|
| Implants → Healing Components (category) | 85,786 | 38,533 (45%) | $414 | $797K | $1.59M | $2.39M | $3.19M | $3.99M |
| 025.4101 → 025.4201 (prosthetic parts) | 15,457 | 11,346 (73%) | $161 | $91K | **$183K** | $274K | $365K | $456K |
| 025.2101 → 025.2201 (prosthetic parts) | 7,240 | 5,954 (82%) | $135 | $40K | $81K | $121K | $161K | $201K |
| 025.2201 → 025.4201 (prosthetic parts) | 8,192 | 4,996 (61%) | $161 | $40K | $80K | $121K | $161K | $201K |
| 025.2101 → 025.4101 (prosthetic parts) | 9,731 | 5,579 (57%) | $118 | $33K | $66K | $98K | $131K | $164K |
| 025.4202 → 025.4101 (prosthetic parts) | 2,715 | 2,077 (77%) | $118 | $12K | $24K | $37K | $49K | $61K |

- **The refinement halves the headline.** 55% of implant orders "missing" healing parts belonged to customers who
  bought healing parts in another order within 30 days. The category bundle falls from $1.77–8.87M to
  **$0.80–3.99M a year**. The SKU pair falls from $124–622K to **$91–456K** ($183K at 10% uptake, not $249K).
- **Window sensitivity:** with a 60-day window the implant base is 28,748 orders ($0.59–2.97M); counting only
  purchases in the 30 days *after* the order, it is 48,450 ($1.00–5.01M).
- **Four of the five SKU pairs mined on 2022 match the full-period pairs.** The BLAT TiZr implant pair
  (021.5310 → 021.7310) did not make the 2022 cut and is no longer sized.
- **Out-of-time check of the base (see BACKTEST.md, section C):** sizing from 2022 alone came within 4% of the
  2023 base for every SKU pair, and 15% low for implants, because the gap widened in 2023.

The first-pass figures (rules and base from the same data, no separate-purchase check) stay in
`outputs/cross_sell_sensitivity.csv` for comparison; the refined ones are in `outputs/sizing_refined.csv` and
`outputs/cross_sell_sensitivity_refined.csv`.

Caveats: this is revenue, not margin, because the data has no cost. Uptake cannot be backtested, since no prompt
ever ran; only the A/B test measures it.

### 4b. Window curve and coincidence check (`window_check.py`)

Does a purchase of the add-on near a missed order mean the customer bought it *because of* that order?
For each window, compare the share of missed orders with a separate purchase of the add-on (observed) with the
same share around five random 2023 dates for the same customers (baseline).

| Window (± days) | 1 | 7 | 14 | 30 | 60 | 90 |
|---|---|---|---|---|---|---|
| Implants → Healing: observed | 11.1% | 29.5% | 41.5% | 55.1% | 66.5% | 72.5% |
| Implants → Healing: baseline (random dates) | 9.3% | 30.0% | 41.4% | 54.2% | 65.2% | 71.3% |
| Excess (tied to the order) | 1.8 pts | −0.5 | 0.1 | 0.9 | 1.3 | 1.2 |

- **There is no knee.** The share climbs steadily with the window, the shape of routine purchasing, not of a
  follow-up purchase. Every SKU pair looks the same: excess stays within 0.5–3.5 points at every window.
- **Catch-up purchases are rare.** Only 1–2% of missed implant orders are followed by a healing purchase above
  chance, mostly the same or next day (likely split orders).
- **Healing parts are bought on their own restocking cycle.** These customers buy healing parts in 54% of random
  30-day windows. The 30- and 60-day exclusions were removing routine restockers, who probably had stock, not
  catch-up buyers.
- **The defensible gap is at customer level.** 3,994 of 13,047 implant customers in 2023 (31%) bought no healing
  parts from Straumann all year, on $37.7M of implant spend: a share-of-wallet gap, likely sourced elsewhere. Their
  15,726 missed implant orders are worth **$0.33M–1.63M** a year at 5–25% uptake; adding light buyers (two or fewer
  healing orders in 2023) gives 31,515 orders and **$0.65M–3.26M**.

### 4c. The defensible opportunity: healing-parts share of wallet (`wallet_gap.py`)

Given 4b, the opportunity is sized at customer level: implant customers who buy no healing parts from Straumann.
"They bought it separately" does not apply to them.

| Target group (2023 implant customers) | Clinics | Implant spend | Implant orders without healing | 5% | 10% | 15% | 20% | 25% |
|---|---|---|---|---|---|---|---|---|
| No healing parts all year | 3,994 (31%) | $37.7M | 15,726 | $0.33M | $0.65M | $0.98M | $1.30M | **$1.63M** |
| Two or fewer healing orders | 7,820 (60%) | $84.5M | 31,515 | $0.65M | $1.30M | $1.96M | $2.61M | $3.26M |
| Every implant order without healing (first pass, overstated) | 13,047 | $321.0M | 85,786 | $1.77M | $3.55M | $5.32M | $7.10M | $8.87M |

Uptake = share of the group's implant orders that add healing parts, at the 2023 average healing order value ($414).

- **Year-ahead check:** the 3,622 clinics with no healing order in 2022 carried a forecast base of $5.69M into 2023;
  the same clinics delivered $5.54M (−2.6%). 57% of those still active in 2023 again bought no healing parts.
  The 2023 list is on pace in Jan–Apr 2024 ($2.37M in the first four months).
- **Test design:** randomize the 2023 non-buyers into campaign and holdout (rep outreach plus an eShop prompt).
  Metric: share of clinics placing any healing-parts order in 12 weeks. Baseline, out of time: 17.4% of the 2,482
  non-buyers who ordered in the first 12 weeks of 2024 bought healing parts with no campaign. With 1,241 clinics
  per arm the test detects **+4.5 points** (α = 0.05, power 80%); +5 points needs 999 per arm, +3 points 2,669.

## 5. A/B test design: bundle recommendation on the eShop

- **Hypothesis:** showing a healing-component bundle when an implant is in the eShop cart raises the share of
  implant orders that include healing components.
- **Unit:** customer, not order, so a dentist sees one experience. Analysis is at the order level with
  customer-clustered standard errors.
- **Primary metric:** healing-component attach rate on implant orders. The 2023 eShop baseline is **47.3%**.
- **Guardrails:** average order value, implant units per order, cart abandonment, returns.
- **Secondary:** revenue per implant order, 60-day repeat purchase, and healing parts bought by the customer in any
  order within 30 days, so a prompt that only pulls a later purchase into this order is not counted as a win.
- **Size (α = 0.05, power = 80%, two-sided), about 908 eShop implant orders a week:**

| Minimum detectable lift | Orders per arm | Weeks at a 50/50 split |
|---|---|---|
| +2 pts | 9,800 | 21.6 |
| +3 pts | 4,357 | 9.6 |
| +5 pts | 1,569 | 3.5 |

Randomizing by customer adds a design effect, so plan on about 12 weeks for a 3-point lift.
- **Decision rule:** roll out if the attach lift is significant and no guardrail worsens by more than 2%.

## 6. Tableau-ready extracts (`outputs/`)

| File | Grain | Dashboard use |
|---|---|---|
| `category_channel_month.csv` | month × channel × product line | Sales trend and channel mix |
| `sku_performance.csv` | SKU | Pareto, top SKUs, eShop share |
| `rfm_segments.csv`, `rfm_customers.csv` | segment / customer | Segment sizes, revenue share, drill-down |
| `rules_category.csv`, `rules_core_sku.csv` | rule | Affinity matrix (support × confidence, sized by lift) |
| `cross_sell_sensitivity.csv` | bundle × uptake | First-pass what-if (kept for comparison) |
| `sizing_refined.csv`, `cross_sell_sensitivity_refined.csv` | bundle / bundle × uptake | Refined what-if and its out-of-time check |
| `ab_test_sample_size.csv` | scenario | Test-planning panel |
