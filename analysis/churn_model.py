"""
Straumann USA: customer churn model with an out-of-time test.

Usage:
    python3 churn_model.py "<folder with the six sponsor CSVs>"

Definition
  A snapshot at cutoff date T scores every customer with at least one order in the 365 days up to T.
  Features use orders on or before T only. Label: churn = 1 if the customer places no order in (T, T+180 days].

Design
  Train: snapshots at 2022-12-31 and 2023-04-30 (label windows end 2023-06-29 and 2023-10-27).
  Test:  snapshot at 2023-10-31 (label window ends 2024-04-28, the last date in the data). This is
         out-of-time: no test label overlaps a training label window.
  Models: recency-only baseline, logistic regression, gradient boosting (HistGradientBoosting).
          Hyperparameters are chosen by 5-fold cross-validation grouped by customer on the training snapshots.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
RNG = 42
H = 180  # prediction window, days
TRAIN_CUTOFFS = ["2022-12-31", "2023-04-30"]
TEST_CUTOFF = "2023-10-31"

from churn_features import load_orders, snapshot

orders, top_groups = load_orders(sys.argv[1])



train = pd.concat([snapshot(orders, top_groups, c) for c in TRAIN_CUTOFFS], ignore_index=True)
test = snapshot(orders, top_groups, TEST_CUTOFF)

CAT = ["customer_group", "dso"]
NUM = [c for c in train.columns if c not in CAT + ["customer_number", "churn", "cutoff"]]
Xtr, ytr, gtr = train[NUM + CAT], train.churn.values, train.customer_number.values
Xte, yte = test[NUM + CAT], test.churn.values

# ------------------------------------------------------------------ models
logit = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("log", "passthrough"), ("sc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])),
    ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def log1p_df(X):
    X = X.copy()
    for c in NUM:
        if c not in ("trend_90", "recency_over_gap", "eshop_share_365", "implant_share_365", "restor_share_365"):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def hgb(params):
    return Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUM),
                                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])),
        ("clf", HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                               random_state=RNG, **params))])


gkf = GroupKFold(n_splits=5)
grid = [dict(learning_rate=lr, max_leaf_nodes=ml, min_samples_leaf=msl, l2_regularization=1.0)
        for lr in (0.05, 0.1) for ml in (15, 31) for msl in (50, 200)]
cv = []
for p in grid:
    aucs = []
    for tr_i, va_i in gkf.split(Xtr, ytr, gtr):
        m = hgb(p).fit(Xtr.iloc[tr_i], ytr[tr_i])
        aucs.append(roc_auc_score(ytr[va_i], m.predict_proba(Xtr.iloc[va_i])[:, 1]))
    cv.append(dict(**p, cv_auc_mean=np.mean(aucs), cv_auc_sd=np.std(aucs)))
cv = pd.DataFrame(cv).sort_values("cv_auc_mean", ascending=False)
cv.round(4).to_csv(os.path.join(OUT, "churn_cv_grid.csv"), index=False)
best = {k: cv.iloc[0][k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")}
best["max_leaf_nodes"] = int(best["max_leaf_nodes"])
best["min_samples_leaf"] = int(best["min_samples_leaf"])

logit_cv = []
for tr_i, va_i in gkf.split(Xtr, ytr, gtr):
    m = logit.fit(log1p_df(Xtr.iloc[tr_i]), ytr[tr_i])
    logit_cv.append(roc_auc_score(ytr[va_i], m.predict_proba(log1p_df(Xtr.iloc[va_i]))[:, 1]))

gb = hgb(best).fit(Xtr, ytr)
lr = logit.fit(log1p_df(Xtr), ytr)
p_gb = gb.predict_proba(Xte)[:, 1]
p_lr = lr.predict_proba(log1p_df(Xte))[:, 1]
p_rec = Xte.recency_days.values  # baseline: longer since last order = higher risk


def metrics(y, p, prob=True):
    out = dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
    if prob:
        out.update(brier=brier_score_loss(y, p), log_loss=log_loss(y, p))
    k = int(len(y) * 0.1)
    top = np.argsort(-p)[:k]
    out["top_decile_churn_rate"] = y[top].mean()
    out["top_decile_lift"] = y[top].mean() / y.mean()
    out["top_decile_capture"] = y[top].sum() / y.sum()
    return out


comp = pd.DataFrame({
    "Recency only (baseline)": metrics(yte, p_rec, prob=False),
    "Logistic regression": {**metrics(yte, p_lr), "cv_auc_train": np.mean(logit_cv)},
    "Gradient boosting": {**metrics(yte, p_gb), "cv_auc_train": cv.iloc[0].cv_auc_mean},
}).T
comp.round(4).to_csv(os.path.join(OUT, "churn_model_comparison.csv"))

# ------------------------------------------------------------------ business view on the test snapshot
res = test[["customer_number", "customer_group", "value_365", "recency_days", "orders_365"]].copy()
res["p_churn"] = p_gb
res["churn"] = yte
res["decile"] = pd.qcut(res.p_churn.rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
dec = res.groupby("decile").agg(customers=("churn", "size"), churners=("churn", "sum"),
                                predicted=("p_churn", "mean"), actual=("churn", "mean"),
                                value_365=("value_365", "sum"))
dec["churned_value_365"] = res[res.churn == 1].groupby("decile").value_365.sum()
dec["cum_churner_capture"] = dec.churners.cumsum() / dec.churners.sum()
dec["cum_churned_value_capture"] = dec.churned_value_365.cumsum() / dec.churned_value_365.sum()
dec.round(4).to_csv(os.path.join(OUT, "churn_deciles.csv"))

# value-weighted view: customers worth >= $10K in the prior year
hv = res[res.value_365 >= 10_000]
hv_auc = roc_auc_score(hv.churn, hv.p_churn) if hv.churn.nunique() > 1 else np.nan

# who should a retention team call? at-risk accounts ranked by expected value lost
res["expected_value_at_risk"] = res.p_churn * res.value_365
res.sort_values("expected_value_at_risk", ascending=False).to_csv(
    os.path.join(OUT, "churn_scores_test.csv"), index=False)
top500 = res.nlargest(500, "expected_value_at_risk")

# ------------------------------------------------------------------ explainability
samp = Xte.sample(n=min(20_000, len(Xte)), random_state=RNG)
pi = permutation_importance(gb, samp, yte[samp.index], scoring="roc_auc", n_repeats=5, random_state=RNG)
imp = pd.DataFrame({"feature": NUM + CAT, "auc_drop_mean": pi.importances_mean, "auc_drop_sd": pi.importances_std}
                   ).sort_values("auc_drop_mean", ascending=False)
imp.round(5).to_csv(os.path.join(OUT, "churn_feature_importance.csv"), index=False)

seg = res.groupby("customer_group").agg(customers=("churn", "size"), churn_rate=("churn", "mean"),
                                        mean_pred=("p_churn", "mean")).sort_values("customers", ascending=False)

summary = dict(
    horizon_days=H, train_cutoffs=TRAIN_CUTOFFS, test_cutoff=TEST_CUTOFF,
    train_rows=int(len(train)), train_churn_rate=float(ytr.mean()),
    test_rows=int(len(test)), test_churn_rate=float(yte.mean()),
    best_hgb_params=best, high_value_customers_test=int(len(hv)), high_value_auc=float(hv_auc),
    high_value_churn_rate=float(hv.churn.mean()),
    top500_expected_value_at_risk=float(top500.expected_value_at_risk.sum()),
    top500_actual_churners=int(top500.churn.sum()),
    top500_actual_churned_value_365=float(top500.loc[top500.churn == 1, "value_365"].sum()),
)
with open(os.path.join(OUT, "churn_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
print(json.dumps(summary, indent=2, default=float))
print("\nCV grid (top 4)\n", cv.head(4).round(4).to_string(index=False))
print("\nModel comparison (test, out-of-time)\n", comp.round(4).to_string())
print("\nDeciles\n", dec.round(3).to_string())
print("\nPermutation importance (top 12)\n", imp.head(12).round(4).to_string(index=False))
print("\nBy customer group\n", seg.round(3).to_string())
