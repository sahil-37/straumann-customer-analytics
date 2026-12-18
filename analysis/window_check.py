"""
Which window should decide that a "missed" add-on was really bought separately?

Usage:
    python3 window_check.py [sqlite_db_path]

For each bundle pair sized in sizing_backtest.py, take the 2023 orders that had the first item but not the second
("missed" orders). For windows of 1 to 90 days:

  observed(N)  share of missed orders whose customer bought the second item in another order within N days
               (either side; also reported after-only and before-only)
  baseline(N)  share of random dates, for the same customers, with a purchase of the second item within N days
               (5 random 2023 dates per missed order): how often the purchase shows up by coincidence,
               because the customer restocks it anyway
  excess(N)    observed - baseline: purchases tied to the missed order itself

Where excess stops growing, purchases linked to the order have run out; a wider window only adds coincidence.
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
WINDOWS = [1, 3, 7, 14, 21, 30, 45, 60, 90]
K = 5
rng = np.random.default_rng(42)

con = sqlite3.connect(DB)
df = pd.read_sql("SELECT order_date, order_number, material_number, customer_number, category FROM orders", con)
df["d"] = pd.to_datetime(df.order_date)
orders = df.groupby("order_number").agg(d=("d", "min"), customer=("customer_number", "first"))
pairs = pd.read_csv(os.path.join(OUT, "sizing_refined.csv"), dtype=str)


def nearest_days(ref, c_dates, direction):
    """Days from each reference row to the customer's nearest purchase of the add-on (NaN if none)."""
    r = ref.sort_values("d").reset_index(drop=True)
    m = pd.merge_asof(r, c_dates, left_on="d", right_on="c_d", by="customer", direction=direction)
    return (m.c_d - m.d).dt.days.abs().to_numpy(dtype=float)


rows, summary = [], {}
for p in pairs.itertuples():
    col = "category" if p.level == "Category" else "material_number"
    a_orders = set(df.order_number[df[col] == p.antecedent])
    c_orders = set(df.order_number[df[col] == p.consequent])
    o23 = orders[orders.d.dt.year == 2023]
    missed = o23[o23.index.isin(a_orders) & ~o23.index.isin(c_orders)].reset_index()[["d", "customer"]]
    c_dates = orders[orders.index.isin(c_orders)][["d", "customer"]].rename(columns={"d": "c_d"}).sort_values("c_d")

    rand = missed.loc[missed.index.repeat(K), ["customer"]].reset_index(drop=True)
    rand["d"] = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, len(rand)), unit="D")

    obs = {k: nearest_days(missed, c_dates, k) for k in ("nearest", "forward", "backward")}
    base = nearest_days(rand, c_dates, "nearest")
    name = f"{p.antecedent} -> {p.consequent}"
    for n in WINDOWS:
        o, b = float(np.mean(obs["nearest"] <= n)), float(np.mean(base <= n))
        rows.append(dict(pair=name, level=p.level, window_days=n, missed_orders=len(missed),
                         observed=o, observed_after_only=float(np.mean(obs["forward"] <= n)),
                         observed_before_only=float(np.mean(obs["backward"] <= n)),
                         baseline=b, excess=o - b))

curve = pd.DataFrame(rows)
curve.round(4).to_csv(os.path.join(OUT, "window_curve.csv"), index=False)

for name, g in curve.groupby("pair", sort=False):
    g = g.set_index("window_days")
    peak = g.excess.max()
    # smallest window that reaches 90% of the largest excess: linked purchases have mostly arrived by then
    knee = int(g.index[g.excess >= 0.9 * peak][0])
    summary[name] = {"missed_orders": int(g.missed_orders.iloc[0]), "max_excess": round(float(peak), 4),
                     "window_at_90pct_of_max_excess": knee,
                     "observed_at_knee": round(float(g.observed[knee]), 4),
                     "excess_at_knee": round(float(g.excess[knee]), 4),
                     "baseline_at_knee": round(float(g.baseline[knee]), 4)}
with open(os.path.join(OUT, "window_check_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

pd.set_option("display.width", 220)
for name, g in curve.groupby("pair", sort=False):
    print("\n" + name)
    print(g[["window_days", "observed", "observed_after_only", "observed_before_only", "baseline", "excess"]].round(3).to_string(index=False))
print(json.dumps(summary, indent=2))
