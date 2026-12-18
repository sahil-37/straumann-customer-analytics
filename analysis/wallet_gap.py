"""
Healing-parts share-of-wallet gap among implant customers.

Usage:
    python3 wallet_gap.py [sqlite_db_path]

Why customer level: window_check.py showed that separate healing purchases tied to a missed implant order are
rare (1-2 points above chance), and that most implant customers restock healing parts on their own cycle. Order-level
"missed" counts mix restockers (who likely have stock) with customers who never buy healing parts from Straumann.
The second group is the gap a category team can act on, and "they bought it separately" does not apply to them.

Tiers, defined on one calendar year's orders:
  none   implant customers with no healing-component order in the year
  light  implant customers with one or two healing-component orders in the year (reported with none as "two or fewer")

Outputs
  outputs/wallet_gap.csv           tier sizing for 2023 (customers, implant spend, implant orders without healing,
                                   value at 5-25% uptake)
  outputs/wallet_gap_check.csv     year-ahead check: 2022 tiers followed into 2023; 2023 tiers into Jan-Apr 2024
  outputs/wallet_gap_ab.csv        customer-level test design for the 2023 non-buyers
  outputs/wallet_gap_summary.json
"""
import json
import math
import os
import sqlite3
import sys

import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "straumann.sqlite")
UPTAKE = [0.05, 0.10, 0.15, 0.20, 0.25]

con = sqlite3.connect(DB)
df = pd.read_sql("SELECT order_date, order_number, customer_number, category, net_value FROM orders", con)
df["d"] = pd.to_datetime(df.order_date)
df["imp_v"] = df.net_value.where(df.category == "Implants", 0.0)
df["heal_v"] = df.net_value.where(df.category == "Healing Components", 0.0)
orders = df.groupby("order_number").agg(
    d=("d", "min"), customer=("customer_number", "first"),
    imp=("category", lambda s: (s == "Implants").any()), heal=("category", lambda s: (s == "Healing Components").any()),
    imp_v=("imp_v", "sum"), heal_v=("heal_v", "sum"))


def period(start, end):
    return orders[(orders.d >= start) & (orders.d <= end)]


def tiers(o):
    """Per implant customer in period o: implant orders, implant orders without healing, healing orders, spend."""
    imp = o[o.imp]
    c = imp.groupby("customer").agg(implant_orders=("imp", "size"), missed_orders=("heal", lambda s: int((~s).sum())),
                                    implant_spend=("imp_v", "sum"))
    c["healing_orders"] = o[o.heal].groupby("customer").size().reindex(c.index).fillna(0).astype(int)
    c["tier"] = pd.cut(c.healing_orders, [-1, 0, 2, 10**9], labels=["none", "light", "regular"])
    return c


def heal_value(o):
    return float(o[o.heal].heal_v.mean())


y22, y23 = period("2022-01-01", "2022-12-31"), period("2023-01-01", "2023-12-31")
y24 = period("2024-01-01", "2024-04-28")
t22, t23 = tiers(y22), tiers(y23)
v22, v23 = heal_value(y22), heal_value(y23)

# ---------------------------------------------------------------- 1. sizing on 2023
rows = []
for label, mask in [("No healing parts all year", t23.tier == "none"),
                    ("Two or fewer healing orders", t23.tier.isin(["none", "light"])),
                    ("All implant customers", t23.tier.notna())]:
    g = t23[mask]
    r = dict(tier=label, customers=len(g), share_of_implant_customers=len(g) / len(t23),
             implant_spend=g.implant_spend.sum(), implant_orders=int(g.implant_orders.sum()),
             missed_orders=int(g.missed_orders.sum()), avg_healing_value=v23)
    for u in UPTAKE:
        r[f"value_{int(u * 100)}pct"] = r["missed_orders"] * u * v23
    rows.append(r)
size = pd.DataFrame(rows)
size.round(4).to_csv(os.path.join(OUT, "wallet_gap.csv"), index=False)


# ---------------------------------------------------------------- 2. year-ahead checks
def follow(t_from, o_next, v_from, v_next, label):
    """Customers in tier 'none' in one period, followed into the next period."""
    base = t_from[t_from.tier == "none"]
    nxt = tiers(o_next)
    active = nxt.index.intersection(base.index)
    still = nxt.loc[active]
    any_heal = o_next[o_next.heal].customer.unique()
    return dict(
        check=label, customers=len(base), active_next=len(active),
        share_active_still_no_healing=float((still.healing_orders == 0).mean()),
        share_bought_any_healing_next=float(pd.Index(base.index).isin(any_heal).mean()),
        forecast_base=float(base.missed_orders.sum() * v_from),
        actual_base_same_customers=float(still.missed_orders.sum() * v_next),
    )


chk = pd.DataFrame([
    follow(t22, y23, v22, v23, "2022 non-buyers followed into 2023"),
    follow(t23, y24, v23, heal_value(y24), "2023 non-buyers followed into Jan-Apr 2024"),
])
chk["actual_vs_forecast"] = chk.actual_base_same_customers / chk.forecast_base - 1
chk.round(4).to_csv(os.path.join(OUT, "wallet_gap_check.csv"), index=False)

# ---------------------------------------------------------------- 3. customer-level test for 2023 non-buyers
# Metric: share of target customers who place any healing-parts order in a 12-week window.
# Baseline: 2023 non-buyers in the first 12 weeks of 2024 (no campaign ran), out of time.
target = t23[t23.tier == "none"].index
w = period("2024-01-01", "2024-03-24")
active12 = w[w.customer.isin(target)].customer.unique()
p0 = float(pd.Index(active12).isin(w[w.heal].customer.unique()).mean())
n_arm = len(active12) // 2
za, zb = norm.ppf(0.975), norm.ppf(0.80)


def n_needed(p0, d):
    p1, pb = p0 + d, p0 + d / 2
    return ((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2) / d ** 2


mde = next(d / 1000 for d in range(1, 500) if n_needed(p0, d / 1000) <= n_arm)
ab = pd.DataFrame([dict(target_customers=len(target), active_in_12_weeks=len(active12), customers_per_arm=n_arm,
                        baseline_healing_buyers_12wk=p0, mde_pts=mde,
                        n_per_arm_for_5pts=math.ceil(n_needed(p0, 0.05)),
                        n_per_arm_for_3pts=math.ceil(n_needed(p0, 0.03)))])
ab.round(4).to_csv(os.path.join(OUT, "wallet_gap_ab.csv"), index=False)

summary = {"sizing_2023": size.round(4).to_dict("records"), "checks": chk.round(4).to_dict("records"),
           "ab_test": ab.round(4).to_dict("records")[0], "avg_healing_value_2023": round(v23, 2)}
with open(os.path.join(OUT, "wallet_gap_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(size.round(3).T.to_string())
print(chk.round(3).T.to_string())
print(ab.round(4).T.to_string())
