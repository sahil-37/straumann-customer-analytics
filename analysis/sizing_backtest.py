"""
Bundle opportunity sizing with two refinements, and an out-of-time check of the sizing base.

Usage:
    python3 sizing_backtest.py [sqlite_db_path]

Reads the SQLite table `orders` built by analysis.py.

1. Rules found on one year, sized on the next.
   Pair rules are mined on 2022 orders only, with the same thresholds and selection as analysis.py
   (category pairs at min support 1%; core-SKU pairs among the top 400 SKUs by 2022 sales at min support
   0.5%, then lift > 2, confidence >= 20%, top 5 by support). The opportunity is then counted on 2023 orders,
   which the rule search never saw.

2. Missed orders that were not really missed.
   An order with the first item but not the second is not a lost add-on if the same customer bought the
   second item in a separate order within 30 days either side. Those orders are excluded from the base.
   The 60-day and "after only" versions are reported as sensitivity checks.

3. Out-of-time check of the base.
   Had we sized in January 2023 from 2022 alone (2022 missed orders x 2022 average add-on value), how close
   would the base have been to what 2023 delivered? Uptake itself cannot be backtested: no prompt ever ran,
   so only the A/B test can measure it.
"""
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "straumann.sqlite")
UPTAKE = [0.05, 0.10, 0.15, 0.20, 0.25]
WINDOW = 30

con = sqlite3.connect(DB)
df = pd.read_sql("SELECT order_date, order_number, material_number, customer_number, category, net_value FROM orders", con)
df["d"] = pd.to_datetime(df.order_date)
df["year"] = df.order_date.str[:4]
orders = df.groupby("order_number").agg(d=("d", "min"), customer=("customer_number", "first"), year=("year", "first"))


def pair_rules(lines, item_col, min_support):
    """Exact two-item association rules over orders (same as analysis.py)."""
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
    return pc.sort_values("lift", ascending=False)


# ---------------------------------------------------------------- 1. rules found on 2022 only
d22 = df[df.year == "2022"]
cat22 = pair_rules(d22, "category", 0.01)
sku22_value = d22.groupby("material_number").net_value.sum().sort_values(ascending=False)
core22 = set(sku22_value.index[:400])
sku22 = pair_rules(d22[d22.material_number.isin(core22)], "material_number", 0.005)
top22 = (sku22[(sku22.lift > 2) & (sku22.confidence >= 0.2)].sort_values("support", ascending=False)
         .drop_duplicates(subset=["both"]).head(5))
imp22 = cat22[(cat22.antecedent == "Implants") & (cat22.consequent == "Healing Components")]
assert len(imp22) == 1 and imp22.lift.iloc[0] > 2, "Implants -> Healing must be a 2022 rule to be sized"
cands = [("category", "Implants", "Healing Components", imp22.iloc[0])]
cands += [("material_number", r.antecedent, r.consequent, r) for r in top22.itertuples()]

# the pairs the full-period analysis sized, for comparison
orig = pd.read_csv(os.path.join(OUT, "cross_sell_sensitivity.csv"), dtype=str).drop_duplicates(["level", "antecedent", "consequent"])
orig_pairs = set(zip(orig.level, orig.antecedent, orig.consequent))


# ---------------------------------------------------------------- 2. missed orders, raw and refined
def presence(item_col):
    return df[["order_number", item_col]].drop_duplicates()


PRES = {"category": presence("category"), "material_number": presence("material_number")}


def missed(item_col, a, c, year):
    p = PRES[item_col]
    a_orders = set(p.order_number[p[item_col] == a])
    c_orders = set(p.order_number[p[item_col] == c])
    yr = orders[orders.year == year]
    with_a = yr[yr.index.isin(a_orders)]
    gap = with_a[~with_a.index.isin(c_orders)][["d", "customer"]].reset_index()
    c_dates = orders[orders.index.isin(c_orders)][["d", "customer"]].sort_values("d")
    g = gap.sort_values("d")
    res = {"orders_with_a": len(with_a), "missed_raw": len(gap)}
    for name, days, direction in [("missed_excl_30", 30, "nearest"), ("missed_excl_60", 60, "nearest"),
                                  ("missed_excl_30_after", 30, "forward")]:
        m = pd.merge_asof(g, c_dates.rename(columns={"d": "c_d"}), left_on="d", right_on="c_d", by="customer",
                          direction=direction, tolerance=pd.Timedelta(days=days))
        res[name] = int(m.c_d.isna().sum())
    v = df[(df.year == year) & (df[item_col] == c)].groupby("order_number").net_value.sum()
    res["avg_c_value"] = float(v.mean())
    return res


rows = []
for col, a, c, rule in cands:
    r23 = missed(col, a, c, "2023")
    r22 = missed(col, a, c, "2022")
    rows.append(dict(
        level="Category" if col == "category" else "SKU", antecedent=a, consequent=c,
        lift_2022=round(float(rule.lift), 3), confidence_2022=round(float(rule.confidence), 4),
        support_2022=round(float(rule.support), 4),
        also_in_full_period_sizing=(col, a, c) in orig_pairs,
        orders_with_antecedent_2023=r23["orders_with_a"],
        missed_raw_2023=r23["missed_raw"], missed_refined_2023=r23["missed_excl_30"],
        missed_excl_60_2023=r23["missed_excl_60"], missed_excl_30_after_only_2023=r23["missed_excl_30_after"],
        share_bought_separately_2023=round(1 - r23["missed_excl_30"] / r23["missed_raw"], 4),
        avg_consequent_value_2023=round(r23["avg_c_value"], 2),
        forecast_missed_raw_from_2022=r22["missed_raw"], forecast_missed_refined_from_2022=r22["missed_excl_30"],
        forecast_avg_value_from_2022=round(r22["avg_c_value"], 2),
    ))
siz = pd.DataFrame(rows)
siz["forecast_base_2022"] = siz.forecast_missed_refined_from_2022 * siz.forecast_avg_value_from_2022
siz["actual_base_2023"] = siz.missed_refined_2023 * siz.avg_consequent_value_2023
siz["forecast_error"] = siz.forecast_base_2022 / siz.actual_base_2023 - 1
siz.round(4).to_csv(os.path.join(OUT, "sizing_refined.csv"), index=False)

sens = []
for r in siz.itertuples():
    for u in UPTAKE:
        sens.append(dict(level=r.level, antecedent=r.antecedent, consequent=r.consequent, uptake=u,
                         revenue_raw=round(r.missed_raw_2023 * u * r.avg_consequent_value_2023, 0),
                         revenue_refined=round(r.missed_refined_2023 * u * r.avg_consequent_value_2023, 0),
                         added_orders_refined=round(r.missed_refined_2023 * u)))
sens = pd.DataFrame(sens)
sens.to_csv(os.path.join(OUT, "cross_sell_sensitivity_refined.csv"), index=False)

# ---------------------------------------------------------------- 3. summary
summary = {
    "rules_mined_on": "2022 orders", "sized_on": "2023 orders", "separate_purchase_window_days": WINDOW,
    "sku_pairs_2022_in_full_period_top5": int(siz[siz.level == "SKU"].also_in_full_period_sizing.sum()),
    "pairs": siz.round(4).to_dict("records"),
}
with open(os.path.join(OUT, "sizing_backtest_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(siz.round(3).T.to_string())
print(sens.pivot_table(index=["antecedent", "consequent"], columns="uptake", values="revenue_refined").round(0).to_string())
