"""
Walk-forward backtests.

Usage:
    python3 backtest.py "<folder with the six sponsor CSVs>"

A. Churn model, expanding window
   Snapshots at every month end from 2022-12-31 to 2023-10-31 (each needs 365 days of history and a full
   180-day label window inside the data). For each test cutoff T, the models train only on snapshots whose
   label window closed by T (cutoff + 180 days <= T), so every training label was observable on date T.
   That gives five test folds: Jun, Jul, Aug, Sep and Oct 2023. Hyperparameters are fixed to the values
   chosen in churn_model.py, so the backtest does not tune on its own test folds.

B. Bundle rules over time
   Confidence, lift and support of Implants -> Healing Components (category level) and of the top SKU
   bundle 025.4101 -> 025.4201, by calendar quarter.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from categories import CATEGORY_MAPPING
from churn_features import H, load_orders, snapshot

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = sys.argv[1]
RNG = 42
HGB_PARAMS = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0)

# ------------------------------------------------------------------ A. churn walk-forward
orders, top_groups = load_orders(DATA)
cutoffs = [d.strftime("%Y-%m-%d") for d in pd.date_range("2022-12-31", "2023-10-31", freq="ME")]
snaps = {c: snapshot(orders, top_groups, c) for c in cutoffs}
CAT = ["customer_group", "dso"]
NUM = [c for c in snaps[cutoffs[0]].columns if c not in CAT + ["customer_number", "churn", "cutoff"]]
SKEWED = [c for c in NUM if c not in ("trend_90", "recency_over_gap", "eshop_share_365",
                                      "implant_share_365", "restor_share_365")]


def logit_model():
    return Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                              ("sc", StandardScaler())]), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])),
        ("clf", LogisticRegression(max_iter=2000))])


def hgb_model():
    return Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUM),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])),
        ("clf", HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                               random_state=RNG, **HGB_PARAMS))])


def logx(X):
    X = X.copy()
    X[SKEWED] = np.log1p(X[SKEWED].clip(lower=0))
    return X


folds = []
for T in cutoffs:
    train_cuts = [c for c in cutoffs if pd.Timestamp(c) + pd.Timedelta(days=H) <= pd.Timestamp(T)]
    if not train_cuts:
        continue
    tr = pd.concat([snaps[c] for c in train_cuts], ignore_index=True)
    te = snaps[T]
    y, yt = tr.churn.values, te.churn.values
    gb = hgb_model().fit(tr[NUM + CAT], y)
    lr = logit_model().fit(logx(tr[NUM + CAT]), y)
    p_gb = gb.predict_proba(te[NUM + CAT])[:, 1]
    p_lr = lr.predict_proba(logx(te[NUM + CAT]))[:, 1]
    k10 = int(len(yt) * 0.10)
    top10 = np.argsort(-p_gb)[:k10]
    ev = p_gb * te.value_365.values
    churned_value = (te.value_365.values * yt).sum()
    k2 = int(len(yt) * 0.02)
    top2_ev = np.argsort(-ev)[:k2]
    folds.append(dict(
        test_cutoff=T, label_window_end=(pd.Timestamp(T) + pd.Timedelta(days=H)).strftime("%Y-%m-%d"),
        train_snapshots=len(train_cuts), train_rows=len(tr), test_customers=len(te),
        churn_rate=yt.mean(), mean_predicted=p_gb.mean(),
        auc_recency=roc_auc_score(yt, te.recency_days.values),
        auc_logistic=roc_auc_score(yt, p_lr), auc_gbm=roc_auc_score(yt, p_gb),
        pr_auc_gbm=average_precision_score(yt, p_gb), brier_gbm=brier_score_loss(yt, p_gb),
        top_decile_lift=yt[top10].mean() / yt.mean(),
        top2pct_ev_churned_value_capture=(te.value_365.values[top2_ev] * yt[top2_ev]).sum() / churned_value,
        churned_value_365=churned_value))
    print(f"{T}: trained on {len(train_cuts)} snapshots, AUC gbm {folds[-1]['auc_gbm']:.3f}", flush=True)

bt = pd.DataFrame(folds)
bt.round(4).to_csv(os.path.join(OUT, "backtest_churn.csv"), index=False)

# ------------------------------------------------------------------ B. bundle rules by quarter
cols = ["order_date", "order_number", "material_number", "PRH4"]
L = pd.concat([pd.read_csv(f, dtype=str, usecols=cols) for f in sorted(glob.glob(os.path.join(DATA, "20*_*.csv")))],
              ignore_index=True)
L["category"] = L.PRH4.fillna("n/a").str.lower().map(CATEGORY_MAPPING).fillna(L.PRH4)
L["q"] = pd.PeriodIndex(L.order_date, freq="Q").astype(str)


def rule_by_quarter(col, a, c, name):
    flags = pd.DataFrame({"q": L.q, "order_number": L.order_number, "A": L[col] == a, "C": L[col] == c})
    o = flags.groupby(["q", "order_number"])[["A", "C"]].max()
    o["both"] = o.A & o.C
    g = o.groupby(level="q").agg(orders=("A", "size"), a=("A", "sum"), c=("C", "sum"), both=("both", "sum"))
    g["support"] = g.both / g.orders
    g["confidence"] = g.both / g.a
    g["lift"] = g.confidence / (g.c / g.orders)
    g["rule"] = name
    return g.reset_index()


rules = pd.concat([
    rule_by_quarter("category", "Implants", "Healing Components", "Implants -> Healing Components"),
    rule_by_quarter("material_number", "025.4101", "025.4201", "SKU 025.4101 -> 025.4201"),
], ignore_index=True)
rules["partial_quarter"] = rules.q == "2024Q2"
rules.round(4).to_csv(os.path.join(OUT, "backtest_rules_by_quarter.csv"), index=False)

summary = dict(
    folds=len(bt),
    auc_gbm_mean=bt.auc_gbm.mean(), auc_gbm_min=bt.auc_gbm.min(), auc_gbm_max=bt.auc_gbm.max(),
    auc_logistic_mean=bt.auc_logistic.mean(), auc_recency_mean=bt.auc_recency.mean(),
    calibration_gap_max=float((bt.mean_predicted - bt.churn_rate).abs().max()),
    top2pct_capture_mean=bt.top2pct_ev_churned_value_capture.mean(),
)
full = rules[~rules.partial_quarter]
for r, g in full.groupby("rule"):
    summary[r] = dict(confidence_min=g.confidence.min(), confidence_max=g.confidence.max(),
                      lift_min=g.lift.min(), lift_max=g.lift.max())
with open(os.path.join(OUT, "backtest_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 25)
print(bt.round(3).to_string(index=False))
print(rules.round(3).to_string(index=False))
print(json.dumps(summary, indent=2, default=float))
