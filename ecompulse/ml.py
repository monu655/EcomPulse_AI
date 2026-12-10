"""Predictive analytics: 30-day sales forecast, product demand forecast, churn-risk model, revenue trend.

Design principles
-----------------
* Every model is compared with a simple baseline on rolling-origin / time-based back-tests; metrics are shown to the user.
* No random train/test shuffling for time-dependent problems (that would leak the future into the past).
* Predictions are estimates with an empirical error range taken from back-tests - never guarantees.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HORIZON = 30
MIN_HISTORY_DAYS = 210


# ======================================================================================
# 1) Daily revenue forecast
# ======================================================================================
def daily_series(sales: pd.DataFrame, end: pd.Timestamp, value: str = "revenue") -> pd.Series:
    if sales.empty:
        return pd.Series(dtype=float)
    s = sales.groupby("order_date")[value].sum()
    idx = pd.date_range(s.index.min(), end.normalize(), freq="D")
    return s.reindex(idx).fillna(0.0)


def _features(index: pd.DatetimeIndex, t0: pd.Timestamp, k_fourier: int) -> pd.DataFrame:
    t = ((index - t0).days.values / 365.0)
    doy = index.dayofyear.values
    X = {"t": t}
    for k in range(1, k_fourier + 1):
        X[f"s{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"c{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    for d in range(1, 7):
        X[f"dow{d}"] = (index.dayofweek.values == d).astype(float)
    return pd.DataFrame(X, index=index)


def _model_seasonal_naive(y: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    last = y.iloc[-28:]
    wd_mean = last.groupby(last.index.dayofweek).mean()
    return np.array([wd_mean.get(d, last.mean()) for d in future.dayofweek])


def _model_ridge(y: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    k = 4 if len(y) >= 700 else (3 if len(y) >= 450 else 2)
    t0 = y.index[0]
    X = _features(y.index, t0, k)
    z = np.log1p(y.values)
    mdl = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(X, z)
    resid = z - mdl.predict(X)
    smear = float(np.mean(np.exp(resid)))
    pred = np.exp(mdl.predict(_features(future, t0, k))) * smear - 1
    return np.clip(pred, 0, None)


def _model_gbm(y: pd.Series, future: pd.DatetimeIndex) -> np.ndarray:
    def feats(idx):
        return np.column_stack([(idx - y.index[0]).days.values / 365.0, idx.dayofweek.values, idx.dayofyear.values, idx.month.values])
    mdl = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=0)
    mdl.fit(feats(y.index), y.values)
    return np.clip(mdl.predict(feats(future)), 0, None)


MODELS = {
    "Seasonal naive (last 4 weeks, by weekday)": _model_seasonal_naive,
    "Ridge: trend + yearly seasonality + weekday": _model_ridge,
    "Gradient boosting on calendar features": _model_gbm,
}


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return dict(mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))), wape=float(np.abs(err).sum() / max(actual.sum(), 1e-9)),
                bias=float(err.sum() / max(actual.sum(), 1e-9)))


def forecast_sales(daily: pd.Series, horizon: int = HORIZON, max_folds: int = 6) -> dict:
    """Pick the best of three models by rolling-origin WAPE and forecast `horizon` days ahead."""
    n = len(daily)
    if n < MIN_HISTORY_DAYS:
        return dict(error=f"Need at least {MIN_HISTORY_DAYS} days of history for a forecast; the selected scope has {n}.")
    n_folds = int(min(max_folds, (n - 180) // horizon))
    if n_folds < 2:
        return dict(error="Not enough history for a rolling back-test (need >= 240 days).")
    rows, bt = [], []
    for name, fn in MODELS.items():
        fold_m, ratios, tot = [], [], []
        for j in range(n_folds, 0, -1):
            cut = n - j * horizon
            train, test = daily.iloc[:cut], daily.iloc[cut:cut + horizon]
            pred = fn(train, test.index)
            m = _metrics(test.values, pred)
            fold_m.append(m)
            tot.append(test.values.sum() / max(pred.sum(), 1e-9))
            bt.append(pd.DataFrame({"date": test.index, "actual": test.values, "pred": pred, "model": name, "fold": n_folds - j + 1}))
        rows.append(dict(model=name, wape=np.mean([m["wape"] for m in fold_m]), mae=np.mean([m["mae"] for m in fold_m]),
                         rmse=np.mean([m["rmse"] for m in fold_m]), bias=np.mean([m["bias"] for m in fold_m]),
                         worst_fold_total_err=float(max(abs(1 / r - 1) for r in tot)), folds=n_folds))
    metrics = pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)
    best = metrics.loc[0, "model"]
    bt = pd.concat(bt, ignore_index=True)
    bbest = bt[bt["model"] == best]
    ratio = (bbest["actual"] / bbest["pred"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
    q10, q90 = float(ratio.quantile(0.10)), float(ratio.quantile(0.90))
    fold_tot = bbest.groupby("fold").apply(lambda g: g["actual"].sum() / max(g["pred"].sum(), 1e-9), include_groups=False)
    r7 = []
    for _, g in bbest.groupby("fold"):
        a_, p_ = g["actual"].rolling(7).sum(), g["pred"].rolling(7).sum()
        r7.append((a_ / p_.replace(0, np.nan)).dropna())
    r7 = pd.concat(r7)
    band7 = (float(r7.quantile(0.10)), float(r7.quantile(0.90)))
    future = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    yhat = MODELS[best](daily, future)
    fc = pd.DataFrame({"date": future, "forecast": yhat, "low": yhat * q10, "high": yhat * q90})
    total = float(yhat.sum())
    naive_row = metrics[metrics["model"].str.startswith("Seasonal naive")].iloc[0]
    return dict(forecast=fc, metrics=metrics, best=best, backtest=bbest, band7=band7, total=total, total_low=total * float(fold_tot.min()),
                total_high=total * float(fold_tot.max()), band=(q10, q90), history=daily, folds=n_folds,
                skill_vs_naive=float(1 - metrics.loc[0, "wape"] / naive_row["wape"]) if naive_row["wape"] else float("nan"),
                last_30_actual=float(daily.iloc[-horizon:].sum()), horizon=horizon)


# ======================================================================================
# 2) Product demand forecast (weekly units, seasonal-index x recent level, vs naive)
# ======================================================================================
def _weekly(sales: pd.DataFrame, end: pd.Timestamp, by: str | None = None) -> pd.DataFrame | pd.Series:
    w = sales.set_index("order_date")["quantity"]
    if by is None:
        s = w.resample("W-SUN").sum()
        s = s[s.index <= end]
        return s
    out = {}
    for k, g in sales.groupby(by):
        s = g.set_index("order_date")["quantity"].resample("W-SUN").sum()
        out[k] = s[s.index <= end]
    return pd.DataFrame(out).fillna(0.0)


def _seasonal_index(weekly: pd.Series) -> pd.Series:
    """Week-of-year index from ratio to centred 52-week moving average; returns Series indexed 1..53 (mean 1)."""
    if len(weekly) < 104:
        return pd.Series(1.0, index=range(1, 54))
    cma = weekly.rolling(52, center=True, min_periods=52).mean()
    ratio = (weekly / cma.replace(0, np.nan)).dropna()
    if ratio.empty:
        return pd.Series(1.0, index=range(1, 54))
    woy = ratio.index.isocalendar().week.values.astype(int)
    idx = ratio.groupby(woy).median().reindex(range(1, 54))
    idx = idx.interpolate(limit_direction="both")
    ext = pd.concat([idx.iloc[-3:], idx, idx.iloc[:3]])
    sm = ext.rolling(3, center=True).mean().iloc[3:-3]
    sm = sm.fillna(1.0).clip(lower=0.25)
    return sm / sm.mean()


def _fc_seasonal_level(hist: pd.Series, seas: pd.Series, horizon_weeks: int = 4) -> np.ndarray:
    woy = hist.index.isocalendar().week.values.astype(int)
    de = hist.values / seas.reindex(woy).values
    level = de[-8:].mean()
    fut = pd.date_range(hist.index[-1] + pd.Timedelta(days=7), periods=horizon_weeks, freq="W-SUN")
    return level * seas.reindex(fut.isocalendar().week.values.astype(int)).values


def _fc_naive(hist: pd.Series, horizon_weeks: int = 4) -> np.ndarray:
    return np.repeat(hist.iloc[-8:].mean(), horizon_weeks)


def demand_forecast(dim_sales: pd.DataFrame, products: pd.DataFrame, inventory: pd.DataFrame, end: pd.Timestamp, top_n: int = 20) -> dict:
    """30-day unit demand forecast for the top products; compares against stock on hand."""
    end = end.normalize()
    ds = dim_sales[dim_sales["order_date"] <= end]
    if ds.empty:
        return dict(error="No sales in scope.")
    wk = _weekly(ds, end, by="product_id")
    cat_of = products.set_index("product_id")["category"]
    cat_wk = _weekly(ds, end, by="category")
    n_weeks = len(wk)
    if n_weeks < 40:
        return dict(error="Need at least ~40 weeks of history for product demand forecasts.")
    first_sale = ds.groupby("product_id")["order_date"].min()
    eligible = [p for p in wk.columns if (end - first_sale[p]).days >= 26 * 7]
    recent = wk.iloc[-13:].sum().reindex(eligible).sort_values(ascending=False)
    chosen = list(recent[recent > 0].head(top_n).index)
    if not chosen:
        return dict(error="No products with enough history and recent demand.")
    # ---- backtest (origins 4,8,12,16 weeks before the end; indices computed on data BEFORE each origin)
    origins = [n_weeks - 4 * k for k in (1, 2, 3, 4)]
    act, f_sl, f_nv = [], [], []
    for o in origins:
        seas_by_cat = {c: _seasonal_index(cat_wk[c].iloc[:o]) for c in cat_wk.columns}
        for p in chosen:
            hist = wk[p].iloc[:o]
            if len(hist) < 26:
                continue
            a = wk[p].iloc[o:o + 4].values
            if len(a) < 4:
                continue
            act.append(a.sum()); f_sl.append(_fc_seasonal_level(hist, seas_by_cat[cat_of[p]]).sum()); f_nv.append(_fc_naive(hist).sum())
    act, f_sl, f_nv = map(np.array, (act, f_sl, f_nv))
    if len(act) == 0:
        return dict(error="Not enough history for a back-test.")

    def m(pred):
        return dict(wape=float(np.abs(pred - act).sum() / act.sum()), bias=float((pred - act).sum() / act.sum()), mae=float(np.abs(pred - act).mean()))
    metrics = pd.DataFrame([dict(model="Seasonal index x recent level", **m(f_sl)), dict(model="Naive (mean of last 8 weeks)", **m(f_nv))])
    metrics["backtest_cases"] = len(act)
    best_is_seasonal = metrics.loc[0, "wape"] <= metrics.loc[1, "wape"]
    best_pred = f_sl if best_is_seasonal else f_nv
    ratio = pd.Series(act / np.where(best_pred > 0, best_pred, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
    q10, q90 = float(ratio.quantile(.1)), float(ratio.quantile(.9))
    # ---- final forecasts
    seas_final = {c: _seasonal_index(cat_wk[c]) for c in cat_wk.columns}
    inv = inventory.set_index("product_id")
    rows, series = [], {}
    for p in chosen:
        hist = wk[p]
        sl = _fc_seasonal_level(hist, seas_final[cat_of[p]]); nv = _fc_naive(hist)
        fc = sl if best_is_seasonal else nv
        f30 = float(fc.sum() * 30 / 28)
        last30 = float(hist.iloc[-4:].sum() * 30 / 28)
        stock = float(inv.at[p, "stock_on_hand"]) if p in inv.index else float("nan")
        lead = float(inv.at[p, "lead_time_days"]) if p in inv.index else float("nan")
        daily = f30 / 30
        cover = stock / daily if daily > 0 and np.isfinite(stock) else float("inf")
        if np.isfinite(stock) and stock < f30 * q10:
            action = "Shortfall likely within 30 days" if cover < 30 else "Watch"
        elif np.isfinite(lead) and cover < lead:
            action = "Reorder now (cover < lead time)"
        else:
            action = "Sufficient"
        rows.append(dict(product_id=p, product=products.set_index("product_id").at[p, "product_name"], category=cat_of[p], units_last_30d=last30,
                         forecast_30d=f30, low=f30 * q10, high=f30 * q90, stock_on_hand=stock, days_cover=cover, lead_time_days=lead, action=action))
        fut = pd.date_range(hist.index[-1] + pd.Timedelta(days=7), periods=4, freq="W-SUN")
        series[p] = (hist.iloc[-26:], pd.Series(fc, index=fut))
    table = pd.DataFrame(rows).sort_values("forecast_30d", ascending=False).reset_index(drop=True)
    return dict(table=table, metrics=metrics, best="Seasonal index x recent level" if best_is_seasonal else "Naive (mean of last 8 weeks)",
                band=(q10, q90), series=series, products_considered=len(eligible))


# ======================================================================================
# 3) Churn-risk model (time-based validation)
# ======================================================================================
CHURN_HORIZON = 90
FEATURES = ["recency_days", "frequency", "monetary", "aov", "avg_gap_days", "overdue_ratio", "orders_90d", "orders_prev_90d", "rev_90d",
            "rev_prev_90d", "discount_share", "return_rate", "n_categories", "tenure_days", "is_school", "is_business"]


def build_order_table(fact: pd.DataFrame) -> pd.DataFrame:
    o = fact.groupby("order_id").agg(customer_id=("customer_id", "first"), order_date=("order_date", "first"), status=("status", "first"),
                                     revenue=("revenue", "sum"), gross=("gross_sales", "sum"), disc=("discount_amt", "sum"),
                                     n_cat=("category", "nunique")).reset_index()
    return o


def _snapshot_features(o: pd.DataFrame, cust: pd.DataFrame, snap: pd.Timestamp) -> pd.DataFrame:
    up = o[o["order_date"] <= snap]
    comp = up[up["status"] == "Completed"]
    if comp.empty:
        return pd.DataFrame()
    g = comp.groupby("customer_id").agg(last=("order_date", "max"), first=("order_date", "min"), frequency=("order_id", "nunique"),
                                        monetary=("revenue", "sum"), gross=("gross", "sum"), disc=("disc", "sum"), n_categories=("n_cat", "max"))
    g["recency_days"] = (snap - g["last"]).dt.days
    g["aov"] = g["monetary"] / g["frequency"]
    span = (g["last"] - g["first"]).dt.days
    g["avg_gap_days"] = np.where(g["frequency"] > 1, span / (g["frequency"] - 1).replace(0, np.nan), np.nan)
    g["avg_gap_days"] = g["avg_gap_days"].fillna(180.0)
    g["overdue_ratio"] = g["recency_days"] / g["avg_gap_days"].clip(lower=7)
    d90 = comp[comp["order_date"] > snap - pd.Timedelta(days=90)].groupby("customer_id").agg(orders_90d=("order_id", "nunique"), rev_90d=("revenue", "sum"))
    p90 = comp[(comp["order_date"] <= snap - pd.Timedelta(days=90)) & (comp["order_date"] > snap - pd.Timedelta(days=180))].groupby("customer_id").agg(
        orders_prev_90d=("order_id", "nunique"), rev_prev_90d=("revenue", "sum"))
    g = g.join(d90).join(p90)
    for c in ("orders_90d", "rev_90d", "orders_prev_90d", "rev_prev_90d"):
        g[c] = g[c].fillna(0.0)
    g["discount_share"] = g["disc"] / g["gross"].replace(0, np.nan)
    g["discount_share"] = g["discount_share"].fillna(0.0)
    sr = up[up["status"].isin(["Completed", "Returned"])].groupby("customer_id")["status"].apply(lambda s: (s == "Returned").mean())
    g["return_rate"] = sr.reindex(g.index).fillna(0.0)
    c = cust.set_index("customer_id")
    g["tenure_days"] = (snap - c["signup_date"].reindex(g.index)).dt.days.clip(lower=0).fillna(0)
    g["is_school"] = (c["customer_type"].reindex(g.index) == "School").astype(int)
    g["is_business"] = (c["customer_type"].reindex(g.index) == "Business").astype(int)
    g = g[g["recency_days"] <= 365]
    g["snapshot"] = snap
    return g.reset_index()


def _label(o: pd.DataFrame, snap: pd.Timestamp, ids: np.ndarray) -> pd.Series:
    fut = o[(o["status"] == "Completed") & (o["order_date"] > snap) & (o["order_date"] <= snap + pd.Timedelta(days=CHURN_HORIZON))]
    active = set(fut["customer_id"])
    return pd.Series([0 if i in active else 1 for i in ids], index=ids)   # 1 = churned (no purchase in next 90 days)


def _prob_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = (p >= thr).astype(int)
    k = max(int(len(p) * 0.1), 1)
    top = np.argsort(-p)[:k]
    base = y.mean()
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)),
                log_loss=float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
                top_decile_lift=float(y[top].mean() / base) if base > 0 else float("nan"), base_rate=float(base))


def train_churn_model(fact: pd.DataFrame, customers: pd.DataFrame) -> dict:
    """Train, validate (time-based) and score all currently active customers."""
    o = build_order_table(fact)
    dmin, dmax = o["order_date"].min(), o["order_date"].max()
    last_snap = dmax - pd.Timedelta(days=CHURN_HORIZON)
    snaps = list(pd.date_range(dmin + pd.Timedelta(days=210), last_snap, freq="30D"))
    if len(snaps) < 8:
        return dict(error="Not enough history to train a churn model (need ~11+ months).")
    frames = []
    for s in snaps:
        X = _snapshot_features(o, customers, s)
        if X.empty:
            continue
        X["churned"] = _label(o, s, X["customer_id"].values).values
        frames.append(X)
    data = pd.concat(frames, ignore_index=True)
    test_snaps = snaps[-3:]
    train_cut = test_snaps[0] - pd.Timedelta(days=CHURN_HORIZON)          # label windows of training rows must end before the test period
    tr = data[data["snapshot"] <= train_cut]; te = data[data["snapshot"].isin(test_snaps)]
    if tr["churned"].nunique() < 2 or te["churned"].nunique() < 2:
        return dict(error="Churn labels are degenerate in the selected history.")
    ytr, yte = tr["churned"].values, te["churned"].values

    def gbm():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, l2_regularization=2.0, random_state=0)

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5))

    def prep(df):
        X = df[FEATURES].copy()
        for c in ("monetary", "aov", "rev_90d", "rev_prev_90d", "frequency"):
            X[c] = np.log1p(X[c])
        return X.fillna(0.0)

    models = {"Gradient boosting (production)": gbm().fit(prep(tr), ytr), "Logistic regression (benchmark)": lr().fit(prep(tr), ytr)}
    rows = []
    preds = {}
    for name, mdl in models.items():
        p = mdl.predict_proba(prep(te))[:, 1]
        preds[name] = p
        rows.append(dict(model=name, **_prob_metrics(yte, p)))
    # baseline: rank by recency only (scaled to 0-1; probability metrics not meaningful, rank metrics are)
    rec = te["recency_days"].values.astype(float)
    base_auc = roc_auc_score(yte, rec)
    base_row = dict(model="Baseline: recency only (rank)", roc_auc=float(base_auc), pr_auc=float(average_precision_score(yte, rec)), brier=np.nan,
                    log_loss=np.nan, precision=np.nan, recall=np.nan, f1=np.nan,
                    top_decile_lift=float(yte[np.argsort(-rec)[:max(int(len(rec) * .1), 1)]].mean() / yte.mean()), base_rate=float(yte.mean()))
    metrics = pd.concat([pd.DataFrame(rows), pd.DataFrame([base_row])], ignore_index=True)
    prod_name = "Gradient boosting (production)"
    p_te = preds[prod_name]
    cal = pd.DataFrame({"p": p_te, "y": yte})
    cal["bin"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False)
    calib = cal.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = permutation_importance(models[prod_name], prep(te), yte, scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
    importance = pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean}).sort_values("importance", ascending=False).reset_index(drop=True)
    # ---- refit on all labelled snapshots and score customers today
    final = gbm().fit(prep(data), data["churned"].values)
    now = _snapshot_features(o, customers, dmax)
    now["churn_prob"] = final.predict_proba(prep(now))[:, 1]
    yr = o[(o["status"] == "Completed") & (o["order_date"] > dmax - pd.Timedelta(days=365))].groupby("customer_id")["revenue"].sum()
    now["revenue_12m"] = now["customer_id"].map(yr).fillna(0.0)
    now["expected_revenue_at_risk"] = now["churn_prob"] * now["revenue_12m"] * (CHURN_HORIZON / 365)
    now["risk_tier"] = pd.cut(now["churn_prob"], [-0.01, 0.35, 0.65, 1.01], labels=["Low", "Medium", "High"])
    c = customers.set_index("customer_id")
    now["customer"] = now["customer_id"].map(c["customer_name"]); now["type"] = now["customer_id"].map(c["customer_type"])
    now["state"] = now["customer_id"].map(c["state_code"])
    return dict(metrics=metrics, calibration=calib, importance=importance, scores=now, snapshot=dmax, train_rows=int(len(tr)), test_rows=int(len(te)),
                train_snapshots=int(tr["snapshot"].nunique()), test_snapshots=[s.strftime("%Y-%m-%d") for s in test_snaps], base_rate=float(yte.mean()),
                horizon=CHURN_HORIZON, total_rows=int(len(data)))


def smooth_forecast(res: dict) -> pd.DataFrame:
    """7-day average of the forecast (windows seeded with the last 6 actual days for continuity) and its back-tested range."""
    h, fc = res["history"], res["forecast"]
    ser = pd.concat([h.iloc[-6:], pd.Series(fc["forecast"].values, index=fc["date"])])
    avg = (ser.rolling(7).mean().iloc[6:]).rename("avg")
    q10, q90 = res["band7"]
    return pd.DataFrame({"date": avg.index, "avg": avg.values, "low": avg.values * q10, "high": avg.values * q90})
