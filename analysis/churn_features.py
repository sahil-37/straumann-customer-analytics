"""Shared data loading and snapshot features for the churn model and its backtest."""
import glob
import os

import numpy as np
import pandas as pd

H = 180  # prediction window, days


def load_orders(data_dir):
    cols = ["order_date", "order_number", "order_material_net_value", "sales_channel", "PRH1",
            "customer_group", "customer_number", "DSO_Ind"]
    # region is excluded on purpose: it is blank for every 2022 order and filled only from 2023,
    # so "unknown region" would tell the model a customer never ordered again (label leakage).
    files = sorted(glob.glob(os.path.join(data_dir, "20*_*.csv")))
    assert len(files) == 6
    lines = pd.concat([pd.read_csv(f, dtype=str, usecols=cols) for f in files], ignore_index=True)
    lines["v"] = lines.order_material_net_value.astype(float)
    lines["d"] = pd.to_datetime(lines.order_date)
    lines["v_implant"] = np.where(lines.PRH1 == "Implant Solutions", lines.v, 0.0)
    lines["v_restor"] = np.where(lines.PRH1 == "Restorative Solutions", lines.v, 0.0)

    orders = lines.groupby(["customer_number", "order_number"], sort=False).agg(
        d=("d", "min"), v=("v", "sum"), v_implant=("v_implant", "sum"), v_restor=("v_restor", "sum"),
        eshop=("sales_channel", lambda s: (s == "eShop").any()), n_lines=("v", "size"),
        n_prh1=("PRH1", "nunique"), customer_group=("customer_group", "first"),
        dso=("DSO_Ind", "first")).reset_index()
    top_groups = orders.customer_group.value_counts().head(8).index
    del lines
    return orders, top_groups


def snapshot(orders, top_groups, cutoff, H=H):
    T = pd.Timestamp(cutoff)
    hist = orders[orders.d <= T]
    fut = orders[(orders.d > T) & (orders.d <= T + pd.Timedelta(days=H))]
    w365 = hist[hist.d > T - pd.Timedelta(days=365)]
    elig = w365.customer_number.unique()
    h = hist[hist.customer_number.isin(elig)].sort_values(["customer_number", "d"])

    def win(days):
        return h[h.d > T - pd.Timedelta(days=days)].groupby("customer_number")

    # every behavioral feature looks back 365 days at most, so all snapshots see the same amount of history
    h = h[h.d > T - pd.Timedelta(days=365)]
    f = pd.DataFrame(index=pd.Index(elig, name="customer_number"))
    g_all = h.groupby("customer_number")
    f["recency_days"] = (T - g_all.d.max()).dt.days
    f["days_since_first_in_365"] = (T - g_all.d.min()).dt.days
    for dd in (30, 90, 180, 365):
        f[f"orders_{dd}"] = win(dd).size()
    f["value_90"] = win(90).v.sum()
    f["value_365"] = win(365).v.sum()
    prev90 = h[(h.d > T - pd.Timedelta(days=180)) & (h.d <= T - pd.Timedelta(days=90))].groupby("customer_number").size()
    f["orders_prev_90"] = prev90
    g365 = win(365)
    f["aov_365"] = g365.v.mean()
    f["lines_per_order_365"] = g365.n_lines.mean()
    f["eshop_share_365"] = g365.eshop.mean()
    f["implant_share_365"] = g365.v_implant.sum() / g365.v.sum().replace(0, np.nan)
    f["restor_share_365"] = g365.v_restor.sum() / g365.v.sum().replace(0, np.nan)
    f["active_months_365"] = g365.d.apply(lambda s: s.dt.to_period("M").nunique())
    f["max_product_lines_per_order_365"] = g365.n_prh1.max()
    gaps = h.assign(gap=g_all.d.diff().dt.days).groupby("customer_number").gap
    f["mean_gap_days"] = gaps.mean()
    f["std_gap_days"] = gaps.std()
    f = f.fillna({c: 0 for c in f.columns if c.startswith(("orders_", "value_"))})
    f["trend_90"] = (f.orders_90 + 1) / (f.orders_prev_90 + 1)
    f["recency_over_gap"] = f.recency_days / (f.mean_gap_days + 1)
    f = f.replace([np.inf, -np.inf], np.nan)
    # static attributes known as of the cutoff only
    st = hist[hist.customer_number.isin(elig)].groupby("customer_number").agg(
        customer_group=("customer_group", "first"), dso=("dso", "first"))
    st["customer_group"] = st.customer_group.fillna("Unknown")
    st["customer_group"] = st.customer_group.where(st.customer_group.isin(top_groups) | (st.customer_group == "Unknown"), "Other")
    st["dso"] = st.dso.fillna("Unknown")
    f = f.join(st)
    f["churn"] = (~f.index.isin(fut.customer_number.unique())).astype(int)
    f["cutoff"] = cutoff
    return f.reset_index()
