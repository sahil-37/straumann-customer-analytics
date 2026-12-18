"""
Straumann USA capstone: reproducible replication of the resume analysis.

Usage:
    python3 analysis.py "<folder with the six sponsor CSVs>" [sqlite_db_path]

Steps
  1. Load the six order files (2022-2024, eShop and non-eShop) into SQLite.
  2. SQL: SKU performance, product line x channel x month, RFM base.
  3. RFM: quartile scores and the team's four-segment rule.
  4. Market basket: category-level and core-SKU-level pair rules (support, confidence, lift).
  5. Cross-sell sensitivity: 5-25% uptake on orders that have the antecedent but not the consequent.
  6. A/B test design for the bundle recommendation (sample size and duration).
  7. Tableau-ready extracts in outputs/.
Every number in RESULTS.md comes from this script's outputs.
"""
import glob
import json
import math
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
SQL = os.path.join(HERE, "sql")
os.makedirs(OUT, exist_ok=True)

DATA_DIR = sys.argv[1]
DB = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "straumann.sqlite")

from categories import CATEGORY_MAPPING  # the team's PRH4 -> category mapping

UPTAKE = [0.05, 0.10, 0.15, 0.20, 0.25]
summary = {}


def run_sql(con, name):
    with open(os.path.join(SQL, name)) as f:
        return pd.read_sql_query(f.read(), con)


# ---------------------------------------------------------------- 1. load
files = sorted(glob.glob(os.path.join(DATA_DIR, "20*_*.csv")))
assert len(files) == 6, f"expected 6 sponsor files, found {files}"
df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
df["net_value"] = df["order_material_net_value"].astype(float)
df = df.drop(columns=["order_material_net_value"])
df["PRH4"] = df["PRH4"].fillna("n/a")
df["category"] = df["PRH4"].str.lower().map(CATEGORY_MAPPING).fillna(df["PRH4"])
summary["order_lines"] = len(df)
summary["orders"] = int(df.order_number.nunique())
summary["skus"] = int(df.material_number.nunique())
summary["customers"] = int(df.customer_number.nunique())
summary["date_min"], summary["date_max"] = df.order_date.min(), df.order_date.max()
summary["net_value"] = round(df.net_value.sum(), 2)

con = sqlite3.connect(DB)
df.to_sql("orders", con, if_exists="replace", index=False, chunksize=200_000)
con.execute("CREATE INDEX IF NOT EXISTS ix_order ON orders(order_number)")
con.execute("CREATE INDEX IF NOT EXISTS ix_cust ON orders(customer_number)")

# ---------------------------------------------------------------- 2. SQL
sku = run_sql(con, "01_sku_performance.sql")
sku["cum_share"] = sku.revenue.cumsum() / sku.revenue.sum()
sku["rank"] = np.arange(1, len(sku) + 1)
sku.to_csv(os.path.join(OUT, "sku_performance.csv"), index=False)
summary["skus_for_80pct_value"] = int((sku.cum_share < 0.80).sum() + 1)
summary["top400_value_share"] = round(float(sku.cum_share.iloc[399]), 4)
summary["top400_order_line_share"] = round(float(sku.order_lines.iloc[:400].sum() / sku.order_lines.sum()), 4)

cat_month = run_sql(con, "02_category_channel_month.sql")
cat_month.to_csv(os.path.join(OUT, "category_channel_month.csv"), index=False)

# ---------------------------------------------------------------- 3. RFM
rfm = run_sql(con, "03_rfm_base.sql")
rfm["R"] = pd.qcut(rfm.recency, 4, labels=[4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm.frequency.rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M"] = pd.qcut(rfm.monetary, 4, labels=[1, 2, 3, 4]).astype(int)


def segment(r):  # the team's rule, Market_BasketAnalysis.ipynb
    if r.R == 4 and r.F == 4 and r.M == 4:
        return "Champions"
    if r.R >= 3 and r.F >= 3 and r.M < 4:
        return "Needs Nurturing"
    if r.M >= 3 and (r.R < 3 or r.F < 3):
        return "Potential Revivals"
    return "Low Potential"


rfm["segment"] = rfm.apply(segment, axis=1)
rfm.to_csv(os.path.join(OUT, "rfm_customers.csv"), index=False)
seg = rfm.groupby("segment").agg(
    customers=("customer_number", "size"), revenue=("monetary", "sum"),
    avg_recency_days=("recency", "mean"), avg_orders=("frequency", "mean"),
    avg_spend=("monetary", "mean")).sort_values("revenue", ascending=False)
seg["customer_share"] = seg.customers / seg.customers.sum()
seg["revenue_share"] = seg.revenue / seg.revenue.sum()
seg.round(4).to_csv(os.path.join(OUT, "rfm_segments.csv"))


# ---------------------------------------------------------------- 4. market basket
def pair_rules(lines, item_col, min_support):
    """Exact two-item association rules over orders (equivalent to Apriori for pairs)."""
    baskets = lines[["order_number", item_col]].drop_duplicates()
    n = baskets.order_number.nunique()
    item_ct = baskets[item_col].value_counts()
    keep = item_ct[item_ct / n >= min_support].index
    b = baskets[baskets[item_col].isin(keep)]
    pairs = b.merge(b, on="order_number")
    pairs = pairs[pairs[f"{item_col}_x"] != pairs[f"{item_col}_y"]]
    pc = pairs.groupby([f"{item_col}_x", f"{item_col}_y"]).size().rename("both").reset_index()
    pc.columns = ["antecedent", "consequent", "both"]
    pc["support"] = pc.both / n
    pc = pc[pc.support >= min_support].copy()
    pc["antecedent_support"] = pc.antecedent.map(item_ct) / n
    pc["consequent_support"] = pc.consequent.map(item_ct) / n
    pc["confidence"] = pc.support / pc.antecedent_support
    pc["lift"] = pc.confidence / pc.consequent_support
    return pc.sort_values("lift", ascending=False), n


cat_rules, n_orders = pair_rules(df, "category", 0.01)
cat_rules.round(4).to_csv(os.path.join(OUT, "rules_category.csv"), index=False)

core = set(sku.material_number.iloc[:400])
core_lines = df[df.material_number.isin(core)]
sku_rules, n_core_orders = pair_rules(core_lines, "material_number", 0.005)
desc = sku.set_index("material_number")["prh4"]
sku_rules["antecedent_prh4"] = sku_rules.antecedent.map(desc)
sku_rules["consequent_prh4"] = sku_rules.consequent.map(desc)
sku_rules.round(4).to_csv(os.path.join(OUT, "rules_core_sku.csv"), index=False)
summary["core_sku_orders"] = int(n_core_orders)


# ---------------------------------------------------------------- 5. sensitivity
def cross_sell(lines, item_col, a, c, year="2023"):
    """Orders in `year` with antecedent a but not consequent c, and the value of c when it is bought."""
    y = lines[lines.order_date.str.startswith(year)]
    has = y.groupby("order_number")[item_col].agg(set)
    with_a = has[has.apply(lambda s: a in s)]
    gap = int((~with_a.apply(lambda s: c in s)).sum())
    c_val = y[y[item_col] == c].groupby("order_number").net_value.sum().mean()
    return len(with_a), gap, float(c_val)


scen = []
cands = [("category", "Implants", "Healing Components")]
top_sku = (sku_rules[(sku_rules.lift > 2) & (sku_rules.confidence >= 0.2)]
           .sort_values("support", ascending=False)
           .drop_duplicates(subset=["both"]).head(5))
cands += [("material_number", r.antecedent, r.consequent) for r in top_sku.itertuples()]
for col, a, c in cands:
    src = df if col == "category" else core_lines
    a_orders, gap, c_val = cross_sell(src, col, a, c)
    for u in UPTAKE:
        scen.append(dict(level=col, antecedent=a, consequent=c, orders_with_antecedent_2023=a_orders,
                         orders_missing_consequent=gap, avg_consequent_value=round(c_val, 2),
                         uptake=u, added_orders=round(gap * u), revenue=round(gap * u * c_val, 0)))
scen = pd.DataFrame(scen)
scen["antecedent_prh4"] = scen.antecedent.map(desc).fillna(scen.antecedent)
scen["consequent_prh4"] = scen.consequent.map(desc).fillna(scen.consequent)
scen.to_csv(os.path.join(OUT, "cross_sell_sensitivity.csv"), index=False)

# ---------------------------------------------------------------- 6. A/B test design
imp = cat_rules[(cat_rules.antecedent == "Implants") & (cat_rules.consequent == "Healing Components")].iloc[0]
eshop23 = df[(df.sales_channel == "eShop") & df.order_date.str.startswith("2023")]
eh = eshop23.groupby("order_number").category.agg(set)
eh_imp = eh[eh.apply(lambda s: "Implants" in s)]
p0 = float(eh_imp.apply(lambda s: "Healing Components" in s).mean())
weekly = len(eh_imp) / 52
ab = []
for mde in (0.02, 0.03, 0.05):
    p1 = p0 + mde
    za, zb = norm.ppf(1 - 0.05 / 2), norm.ppf(0.80)
    pbar = (p0 + p1) / 2
    n = ((za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2) / mde ** 2
    ab.append(dict(baseline_attach=round(p0, 4), mde_pts=mde, n_per_arm=math.ceil(n),
                   eshop_implant_orders_per_week=round(weekly), weeks_needed=round(2 * n / weekly, 1)))
pd.DataFrame(ab).to_csv(os.path.join(OUT, "ab_test_sample_size.csv"), index=False)

# ---------------------------------------------------------------- summary
summary["implant_to_healing"] = dict(confidence=round(float(imp.confidence), 4), lift=round(float(imp.lift), 4),
                                     support=round(float(imp.support), 4))
summary["category_rules_n"] = int(len(cat_rules))
summary["core_sku_rules_n"] = int(len(sku_rules))
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
print(json.dumps(summary, indent=2, default=str))
print("\nRFM segments\n", seg.round(3))
print("\nTop category rules\n", cat_rules.head(12).round(3).to_string(index=False))
print("\nTop core-SKU rules\n", sku_rules.head(12).round(3).to_string(index=False))
print("\nSensitivity\n", scen.to_string(index=False))
print("\nA/B\n", pd.DataFrame(ab).to_string(index=False))
