"""Analytics layer. Every number shown in the product is computed here from the filtered data.

Conventions
-----------
* "Sales" = order lines with status == 'Completed'. Returned and Cancelled orders are tracked separately
  (see `leakage`) and never counted as revenue.
* revenue = quantity * unit_price * (1 - discount_pct);  profit = revenue - quantity * unit_cost.
* Revenue Growth = % change of revenue vs the immediately preceding window of equal length.
  Sales Growth   = % change of units sold vs the same preceding window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .core import Filters, apply_filters, completed, pct_change, safe_div, ONE_DAY

# ======================================================================================
# KPIs
# ======================================================================================
def kpi_block(sales: pd.DataFrame) -> dict:
    revenue = float(sales["revenue"].sum())
    orders = int(sales["order_id"].nunique())
    profit = float(sales["profit"].sum())
    return dict(
        revenue=revenue, orders=orders, customers=int(sales["customer_id"].nunique()), units=int(sales["quantity"].sum()),
        aov=safe_div(revenue, orders, 0.0), profit=profit, margin=safe_div(profit, revenue, 0.0),
        gross_sales=float(sales["gross_sales"].sum()), discounts=float(sales["discount_amt"].sum()), cogs=float(sales["cogs"].sum()),
    )


def kpis(fact: pd.DataFrame, f: Filters) -> dict:
    cur_df = completed(apply_filters(fact, f))
    ps, pe = f.prev_window()
    has_prev = ps >= fact["order_date"].min()
    prev_df = completed(apply_filters(fact, f, start=ps, end=pe))
    cur, prev = kpi_block(cur_df), kpi_block(prev_df)
    delta = {k: (pct_change(cur[k], prev[k]) if has_prev else float("nan")) for k in cur}
    delta["margin_pts"] = (cur["margin"] - prev["margin"]) * 100 if has_prev else float("nan")
    return dict(cur=cur, prev=prev, delta=delta, has_prev=bool(has_prev), prev_window=(ps, pe),
                revenue_growth=delta["revenue"], sales_growth=delta["units"])


def sparkline(sales: pd.DataFrame, metric: str, f: Filters, n: int = 26) -> list[float]:
    """Weekly series (<= n points) for KPI sparklines."""
    if sales.empty:
        return []
    s = sales.set_index("order_date")
    if metric == "orders":
        ser = s.resample("W")["order_id"].nunique()
    elif metric == "customers":
        ser = s.resample("W")["customer_id"].nunique()
    elif metric == "aov":
        ser = s.resample("W")["revenue"].sum() / s.resample("W")["order_id"].nunique().replace(0, np.nan)
    elif metric == "margin":
        ser = s.resample("W")["profit"].sum() / s.resample("W")["revenue"].sum().replace(0, np.nan)
    elif metric == "units":
        ser = s.resample("W")["quantity"].sum()
    else:
        ser = s.resample("W")[metric].sum()
    ser = ser.fillna(0.0)
    if len(ser) > n:  # downsample by averaging neighbouring points
        ser = ser.groupby(np.arange(len(ser)) * n // len(ser)).mean()
    return [float(v) for v in ser.values]


# ======================================================================================
# Time series & summaries
# ======================================================================================
GRAINS = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS"}


def timeseries(sales: pd.DataFrame, grain: str = "Monthly") -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame(columns=["period", "revenue", "profit", "orders", "units", "customers"])
    freq = GRAINS[grain]
    s = sales.set_index("order_date")
    out = pd.DataFrame({
        "revenue": s["revenue"].resample(freq).sum(), "profit": s["profit"].resample(freq).sum(),
        "orders": s["order_id"].resample(freq).nunique(), "units": s["quantity"].resample(freq).sum(),
        "customers": s["customer_id"].resample(freq).nunique(),
    }).fillna(0)
    out.index.name = "period"
    return out.reset_index()


def monthly_summary(dim_sales: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Monthly table for the window. `dim_sales` has dimension filters but ALL dates so MoM / YoY can be computed."""
    if dim_sales.empty:
        return pd.DataFrame()
    g = dim_sales.groupby("month").agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"),
                                       customers=("customer_id", "nunique"), units=("quantity", "sum"))
    full = pd.date_range(g.index.min(), g.index.max(), freq="MS")
    g = g.reindex(full).fillna(0)
    g["aov"] = g["revenue"] / g["orders"].replace(0, np.nan)
    g["margin"] = g["profit"] / g["revenue"].replace(0, np.nan)
    g["mom"] = g["revenue"].pct_change(fill_method=None)
    g["yoy"] = g["revenue"].pct_change(12, fill_method=None)
    g.index.name = "month"
    g = g.reset_index()
    m0 = f.start.to_period("M").to_timestamp()
    g = g[(g["month"] >= m0) & (g["month"] <= f.end)].copy()
    last_day = g["month"] + pd.offsets.MonthEnd(0)
    g["partial"] = (g["month"] < f.start) | (last_day > f.end)
    g.loc[g["month"].dt.to_period("M") == f.start.to_period("M"), "partial"] |= f.start.day > 1
    return g


def yearly_summary(dim_sales: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Yearly table. Years with fewer than 12 months of data are compared against the same months of the prior year."""
    if dim_sales.empty:
        return pd.DataFrame()
    ms = dim_sales.groupby("month").agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
    ms["year"] = ms.index.year; ms["m"] = ms.index.month
    data_max_month = dim_sales["month"].max()
    rows = []
    for y, g in ms.groupby("year"):
        months = sorted(g["m"].tolist())
        full_year = len(months) == 12
        row = dict(year=int(y), revenue=g["revenue"].sum(), profit=g["profit"].sum(), orders=g["orders"].sum(), months=len(months),
                   label=str(y) if full_year else f"{y} (YTD, {len(months)} mo)")
        prev = ms[(ms["year"] == y - 1) & (ms["m"].isin(months))]
        row["yoy_like_for_like"] = pct_change(row["revenue"], prev["revenue"].sum()) if len(prev) == len(months) else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["margin"] = out["profit"] / out["revenue"].replace(0, np.nan)
    return out[(out["year"] >= f.start.year) & (out["year"] <= f.end.year)]


def month_by_year(dim_sales: pd.DataFrame, f: Filters, metric: str = "revenue") -> pd.DataFrame:
    if dim_sales.empty:
        return pd.DataFrame()
    d = dim_sales.assign(year=dim_sales["order_date"].dt.year, m=dim_sales["order_date"].dt.month)
    d = d[(d["year"] >= f.start.year) & (d["year"] <= f.end.year)]
    return d.pivot_table(index="m", columns="year", values=metric, aggfunc="sum").reindex(range(1, 13))


def category_summary(sales: pd.DataFrame) -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame()
    g = sales.groupby(["category", "department"]).agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("quantity", "sum"),
                                                      orders=("order_id", "nunique"), gross=("gross_sales", "sum"), disc=("discount_amt", "sum")).reset_index()
    g["margin"] = g["profit"] / g["revenue"].replace(0, np.nan)
    g["discount_rate"] = g["disc"] / g["gross"].replace(0, np.nan)
    g["share"] = g["revenue"] / g["revenue"].sum()
    return g.drop(columns=["gross", "disc"]).sort_values("revenue", ascending=False).reset_index(drop=True)


def product_summary(sales: pd.DataFrame, products: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """One row per catalogue product (zero-sale products included). `products` must carry product_name and category."""
    p = products[["product_id", "sku", "product_name", "category", "launch_date"]].copy()
    g = sales.groupby("product_id").agg(revenue=("revenue", "sum"), profit=("profit", "sum"), units=("quantity", "sum"),
                                        orders=("order_id", "nunique"), gross=("gross_sales", "sum"), disc=("discount_amt", "sum"))
    out = p.merge(g.reset_index(), on="product_id", how="left")
    for c in ("revenue", "profit", "units", "orders", "gross", "disc"):
        out[c] = out[c].fillna(0)
    out["margin"] = out["profit"] / out["revenue"].replace(0, np.nan)
    out["discount_rate"] = out["disc"] / out["gross"].replace(0, np.nan)
    out["avg_price"] = out["gross"] / out["units"].replace(0, np.nan)
    out["new_launch"] = out["launch_date"] > (f.end - pd.Timedelta(days=90))
    out["listed_days"] = (f.end - out["launch_date"].clip(lower=f.start)).dt.days.clip(lower=0) + 1
    out["rev_per_listed_day"] = out["revenue"] / out["listed_days"]
    return out.drop(columns=["gross", "disc"])


def top_customers(sales: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame()
    g = sales.groupby("customer_id").agg(customer=("customer_name", "first"), type=("customer_type", "first"), state=("state_code", "first"),
                                         revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"),
                                         last_order=("order_date", "max")).reset_index()
    g["aov"] = g["revenue"] / g["orders"]
    return g.sort_values("revenue", ascending=False).head(n).reset_index(drop=True)


def region_summary(sales: pd.DataFrame) -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame()
    g = sales.groupby("region").agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"),
                                    customers=("customer_id", "nunique"), units=("quantity", "sum")).reset_index()
    g["aov"] = g["revenue"] / g["orders"]
    g["margin"] = g["profit"] / g["revenue"].replace(0, np.nan)
    g["share"] = g["revenue"] / g["revenue"].sum()
    return g.sort_values("revenue", ascending=False).reset_index(drop=True)


def state_summary(sales: pd.DataFrame) -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame()
    g = sales.groupby(["state_code", "state_name", "region"]).agg(revenue=("revenue", "sum"), profit=("profit", "sum"),
                                                                  orders=("order_id", "nunique"), customers=("customer_id", "nunique"),
                                                                  units=("quantity", "sum")).reset_index()
    g["aov"] = g["revenue"] / g["orders"]
    return g[g["state_code"] != "UNK"].sort_values("revenue", ascending=False).reset_index(drop=True)


def regional_demand(sales: pd.DataFrame) -> pd.DataFrame:
    """Units by region x category (demand mix)."""
    if sales.empty:
        return pd.DataFrame()
    return sales.pivot_table(index="region", columns="category", values="quantity", aggfunc="sum", fill_value=0)


def leakage(fact_f: pd.DataFrame) -> dict:
    """Return / cancellation exposure on the filtered window (uses all statuses)."""
    if fact_f.empty:
        return dict(orders=0, return_rate=0.0, cancel_rate=0.0, returned_value=0.0, cancelled_value=0.0)
    o = fact_f.groupby("order_id").agg(status=("status", "first"), value=("revenue", "sum"))
    n = len(o)
    r, c = o[o["status"] == "Returned"], o[o["status"] == "Cancelled"]
    return dict(orders=n, return_rate=len(r) / n, cancel_rate=len(c) / n, returned_value=float(r["value"].sum()),
                cancelled_value=float(c["value"].sum()))


# ======================================================================================
# Marketing spend helpers (prorated by day)
# ======================================================================================
def campaign_daily(campaigns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in campaigns.itertuples(index=False):
        days = pd.date_range(c.start_date, c.end_date, freq="D")
        n = len(days)
        rows.append(pd.DataFrame({"date": days, "campaign_id": c.campaign_id, "channel": c.channel,
                                  "spend": c.spend / n, "clicks": c.clicks / n, "impressions": c.impressions / n}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "campaign_id", "channel", "spend", "clicks", "impressions"])


def spend_in_window(cdaily: pd.DataFrame, f: Filters, start=None, end=None) -> float:
    s = pd.Timestamp(start) if start is not None else f.start
    e = pd.Timestamp(end) if end is not None else f.end
    d = cdaily[(cdaily["date"] >= s) & (cdaily["date"] <= e)]
    if f.channels:
        d = d[d["channel"].isin(f.channels)]
    return float(d["spend"].sum())


def _month_start(s: pd.Series) -> pd.Series:
    return s.dt.to_period("M").dt.to_timestamp()


def monthly_pnl(fact: pd.DataFrame, f: Filters, cdaily: pd.DataFrame) -> pd.DataFrame:
    """Monthly P&L: net revenue, COGS, gross profit, allocated marketing, contribution profit."""
    sales = completed(apply_filters(fact, f))
    if sales.empty:
        return pd.DataFrame()
    m = sales.groupby("month").agg(gross_sales=("gross_sales", "sum"), discounts=("discount_amt", "sum"), revenue=("revenue", "sum"),
                                   cogs=("cogs", "sum"))
    base = completed(apply_filters(fact, f.without_dims()))
    base_rev = base.groupby("month")["revenue"].sum()
    d = cdaily[(cdaily["date"] >= f.start) & (cdaily["date"] <= f.end)]
    if f.channels:
        d = d[d["channel"].isin(f.channels)]
    spend_m = d.groupby(_month_start(d["date"]))["spend"].sum() if len(d) else pd.Series(dtype=float)
    idx = pd.date_range(f.start.to_period("M").to_timestamp(), f.end, freq="MS")
    m = m.reindex(idx).fillna(0)
    share = (m["revenue"] / base_rev.reindex(idx)).fillna(0) if f.has_dim_filters else pd.Series(1.0, index=idx)
    m["marketing"] = spend_m.reindex(idx).fillna(0) * share
    m["gross_profit"] = m["revenue"] - m["cogs"]
    m["contribution"] = m["gross_profit"] - m["marketing"]
    m.index.name = "month"
    return m.reset_index()


def pnl_summary(pm: pd.DataFrame) -> dict:
    if pm.empty:
        return {}
    t = pm[["gross_sales", "discounts", "revenue", "cogs", "gross_profit", "marketing", "contribution"]].sum()
    out = {k: float(v) for k, v in t.items()}
    out["gross_margin"] = safe_div(out["gross_profit"], out["revenue"], 0.0)
    out["contribution_margin"] = safe_div(out["contribution"], out["revenue"], 0.0)
    out["loss_months"] = int((pm["contribution"] < 0).sum())
    return out


# ======================================================================================
# Customers: RFM, segments, repeat, retention, cohorts, CLV, churn indicators
# ======================================================================================
SEGMENT_ORDER = ["Champions", "Loyal Customers", "New Customers", "Promising", "At-Risk Customers", "Hibernating"]


def _score(series: pd.Series, ascending: bool) -> pd.Series:
    """1-5 score from percentile rank (robust to ties and tiny samples)."""
    pct = series.rank(method="average", pct=True, ascending=ascending)
    return np.ceil(pct * 5).clip(1, 5).astype(int)


def assign_segment(r: int, fq: int, orders: int, recency_days: float, is_new: bool) -> str:
    if is_new and orders == 1:
        return "New Customers"
    if r >= 4 and fq >= 4:
        return "Champions"
    if r >= 3 and fq >= 3:
        return "Loyal Customers"
    if r <= 2 and fq >= 3:
        return "At-Risk Customers"
    if r >= 3:
        return "Promising"
    return "Hibernating"


def rfm(sales: pd.DataFrame, first_order: pd.Series, snapshot: pd.Timestamp) -> pd.DataFrame:
    """RFM table. `first_order` maps customer_id -> date of first completed order in scope (all history)."""
    if sales.empty:
        return pd.DataFrame()
    g = sales.groupby("customer_id").agg(customer=("customer_name", "first"), type=("customer_type", "first"), state=("state_code", "first"),
                                         last_order=("order_date", "max"), frequency=("order_id", "nunique"), monetary=("revenue", "sum"),
                                         profit=("profit", "sum")).reset_index()
    g["recency_days"] = (snapshot - g["last_order"]).dt.days
    g["R"] = _score(g["recency_days"], ascending=False)       # smaller recency = better = higher score
    g["F"] = _score(g["frequency"], ascending=True)
    g["M"] = _score(g["monetary"], ascending=True)
    g["rfm_score"] = g["R"] * 100 + g["F"] * 10 + g["M"]
    g["first_order"] = g["customer_id"].map(first_order)
    g["is_new"] = g["first_order"] >= (snapshot - pd.Timedelta(days=60))
    g["segment"] = [assign_segment(r, fq, o, rd, n) for r, fq, o, rd, n in zip(g["R"], g["F"], g["frequency"], g["recency_days"], g["is_new"])]
    return g


def segment_summary(r: pd.DataFrame) -> pd.DataFrame:
    if r.empty:
        return pd.DataFrame()
    g = r.groupby("segment").agg(customers=("customer_id", "count"), revenue=("monetary", "sum"), profit=("profit", "sum"),
                                 avg_recency=("recency_days", "mean"), avg_frequency=("frequency", "mean"), avg_monetary=("monetary", "mean")).reset_index()
    g["customer_share"] = g["customers"] / g["customers"].sum()
    g["revenue_share"] = g["revenue"] / g["revenue"].sum()
    g["segment"] = pd.Categorical(g["segment"], SEGMENT_ORDER, ordered=True)
    return g.sort_values("segment").reset_index(drop=True)


def repeat_purchase(sales: pd.DataFrame, dim_sales_upto_end: pd.DataFrame, f: Filters) -> dict:
    """Repeat behaviour in the window plus a cohort-style 90-day repeat rate from full history in scope."""
    if sales.empty:
        return {}
    per = sales.groupby("customer_id")["order_id"].nunique()
    repeat_customers = int((per >= 2).sum())
    rev_c = sales.groupby("customer_id")["revenue"].sum()
    out = dict(customers=int(len(per)), repeat_customers=repeat_customers, repeat_rate=repeat_customers / len(per),
               orders_per_customer=float(per.mean()), revenue_from_repeat=float(rev_c[per[per >= 2].index].sum() / rev_c.sum()),
               distribution=per.clip(upper=8).value_counts().sort_index())
    # days to second order & 90-day repeat rate (customers with >= 90 days of follow-up)
    o = dim_sales_upto_end.groupby(["customer_id", "order_id"])["order_date"].first().reset_index().sort_values(["customer_id", "order_date"])
    o["n"] = o.groupby("customer_id").cumcount()
    first = o[o["n"] == 0].set_index("customer_id")["order_date"]
    second = o[o["n"] == 1].set_index("customer_id")["order_date"]
    gap = (second - first.reindex(second.index)).dt.days
    out["median_days_to_second_order"] = float(gap.median()) if len(gap) else float("nan")
    eligible = first[first <= f.end - pd.Timedelta(days=90)]
    if len(eligible):
        repeat90 = ((second.reindex(eligible.index) - eligible).dt.days <= 90).sum()
        out["repeat_rate_90d"] = float(repeat90 / len(eligible)); out["repeat_rate_90d_n"] = int(len(eligible))
    else:
        out["repeat_rate_90d"] = float("nan"); out["repeat_rate_90d_n"] = 0
    out["gap_distribution"] = gap
    return out


def cohort_retention(dim_sales_upto_end: pd.DataFrame, f: Filters, max_cohorts: int = 24) -> tuple[pd.DataFrame, pd.Series]:
    """Monthly acquisition cohorts (first completed purchase in scope) -> % of cohort active k months later."""
    if dim_sales_upto_end.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    d = dim_sales_upto_end[["customer_id", "month"]].drop_duplicates()
    first = d.groupby("customer_id")["month"].min().rename("cohort")
    d = d.merge(first, on="customer_id")
    d["k"] = (d["month"].dt.year - d["cohort"].dt.year) * 12 + (d["month"].dt.month - d["cohort"].dt.month)
    c0 = f.start.to_period("M").to_timestamp()
    d = d[(d["cohort"] >= c0)]
    if d.empty:
        return pd.DataFrame(), pd.Series(dtype=float)
    sizes = d[d["k"] == 0].groupby("cohort")["customer_id"].nunique()
    act = d.groupby(["cohort", "k"])["customer_id"].nunique().unstack("k")
    ret = act.div(sizes, axis=0)
    last_month = dim_sales_upto_end["month"].max()
    # mask cells that are not yet observable
    for cohort in ret.index:
        max_k = (last_month.year - cohort.year) * 12 + (last_month.month - cohort.month)
        ret.loc[cohort, [c for c in ret.columns if c > max_k]] = np.nan
    ret = ret.tail(max_cohorts)
    sizes = sizes.reindex(ret.index)
    return ret, sizes


def retention_curve(ret: pd.DataFrame, sizes: pd.Series) -> pd.Series:
    if ret.empty:
        return pd.Series(dtype=float)
    num = (ret.mul(sizes, axis=0)).sum(skipna=True)
    den = ret.notna().mul(sizes, axis=0).sum()
    return (num / den.replace(0, np.nan)).dropna()


def clv_estimate(dim_sales_upto_end: pd.DataFrame, f: Filters) -> dict:
    """Simple, transparent CLV: AOV x orders/yr x gross margin x expected lifetime (years).

    Parameters are measured on the trailing 12 months ending at the window end. Churn is estimated as the share of
    customers active in the first half of that year who did not buy in the second half, annualised.
    """
    d = dim_sales_upto_end
    end = f.end
    t0 = end - pd.Timedelta(days=364)
    y = d[(d["order_date"] >= t0) & (d["order_date"] <= end)]
    if y["customer_id"].nunique() < 30:
        return {}
    orders = y["order_id"].nunique(); cust = y["customer_id"].nunique()
    rev = y["revenue"].sum(); profit = y["profit"].sum()
    aov = rev / orders; freq = orders / cust; margin = profit / rev
    mid = t0 + pd.Timedelta(days=182)
    first_half = set(y.loc[y["order_date"] < mid, "customer_id"])
    second_half = set(y.loc[y["order_date"] >= mid, "customer_id"])
    h = 1 - len(first_half & second_half) / max(len(first_half), 1)
    annual_churn = float(np.clip(1 - (1 - h) ** 2, 0.05, 0.95))
    lifetime = float(min(1 / annual_churn, 5.0))
    clv = aov * freq * margin * lifetime
    hist = d.groupby("customer_id")["profit"].sum()
    return dict(aov=float(aov), orders_per_customer_year=float(freq), gross_margin=float(margin), half_year_inactivity=float(h),
                annual_churn=annual_churn, lifetime_years=lifetime, clv=float(clv), historical_profit_per_customer=float(hist.mean()),
                customers_in_sample=int(cust), n_all_customers=int(len(hist)))


def clv_by_type(dim_sales_upto_end: pd.DataFrame, f: Filters) -> pd.DataFrame:
    rows = []
    for t, g in dim_sales_upto_end.groupby("customer_type"):
        r = clv_estimate(g, f)
        if r:
            rows.append(dict(customer_type=t, **{k: r[k] for k in ("aov", "orders_per_customer_year", "gross_margin", "annual_churn", "lifetime_years", "clv", "customers_in_sample")}))
    return pd.DataFrame(rows)


def churn_indicators(r: pd.DataFrame, sales: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Transparent rule-based churn-risk flags (the ML model lives in ecompulse.ml)."""
    if r.empty:
        return pd.DataFrame()
    s = sales.sort_values(["customer_id", "order_date"])
    o = s.groupby(["customer_id", "order_id"])["order_date"].first().reset_index()
    o["gap"] = o.groupby("customer_id")["order_date"].diff().dt.days
    med_gap = o.groupby("customer_id")["gap"].median()
    out = r.copy()
    out["median_gap_days"] = out["customer_id"].map(med_gap)
    out["overdue_ratio"] = out["recency_days"] / out["median_gap_days"].replace(0, np.nan)
    e = f.end
    l90 = s[(s["order_date"] > e - pd.Timedelta(days=90))].groupby("customer_id")["revenue"].sum()
    p90 = s[(s["order_date"] <= e - pd.Timedelta(days=90)) & (s["order_date"] > e - pd.Timedelta(days=180))].groupby("customer_id")["revenue"].sum()
    out["rev_last_90d"] = out["customer_id"].map(l90).fillna(0.0)
    out["rev_prev_90d"] = out["customer_id"].map(p90).fillna(0.0)
    out["flag_overdue"] = (out["overdue_ratio"] > 2) & (out["frequency"] >= 3)
    out["flag_inactive"] = (out["recency_days"] > 120) & (out["frequency"] >= 3)
    out["flag_declining"] = (out["rev_prev_90d"] > 0) & (out["rev_last_90d"] < 0.5 * out["rev_prev_90d"])
    out["flags"] = out[["flag_overdue", "flag_inactive", "flag_declining"]].sum(axis=1)
    out["risk_level"] = pd.cut(out["flags"], [-1, 0, 1, 3], labels=["Low", "Medium", "High"])
    return out


# ======================================================================================
# Products: discounts, seasonality, inventory
# ======================================================================================
DISCOUNT_BINS = [-0.001, 0.0, 0.10, 0.20, 0.30, 0.71]
DISCOUNT_LABELS = ["No discount", "1-10%", "11-20%", "21-30%", "Over 30%"]


def discount_effectiveness(sales: pd.DataFrame) -> dict:
    """Discount bucket economics + stratified unit uplift + break-even uplift.

    Uplift is estimated within category x customer-type strata (so a category that is both discounted more AND sells
    more units is not mistaken for a discount effect) and averaged with weights = discounted lines. It is
    observational: it reduces, but does not remove, confounding.
    """
    if sales.empty:
        return {}
    d = sales.assign(bucket=pd.cut(sales["discount_pct"], DISCOUNT_BINS, labels=DISCOUNT_LABELS))
    g = d.groupby("bucket", observed=True).agg(lines=("order_item_id", "count"), units_per_line=("quantity", "mean"), revenue=("revenue", "sum"),
                                              profit=("profit", "sum"), gross=("gross_sales", "sum"), cogs=("cogs", "sum"),
                                              disc=("discount_amt", "sum")).reset_index()
    g["profit_per_line"] = g["profit"] / g["lines"]
    g["margin"] = g["profit"] / g["revenue"].replace(0, np.nan)
    g["pre_discount_margin"] = 1 - g["cogs"] / g["gross"].replace(0, np.nan)
    g["avg_discount"] = g["disc"] / g["gross"].replace(0, np.nan)
    # stratified uplift per bucket
    strata = ["category", "customer_type"]
    base = d[d["bucket"] == "No discount"].groupby(strata)["quantity"].mean().rename("base_units")
    uplift = {}
    for b in DISCOUNT_LABELS[1:]:
        sub = d[d["bucket"] == b].groupby(strata)["quantity"].agg(["mean", "count"]).join(base, how="inner")
        sub = sub[sub["count"] >= 5]
        if len(sub) and sub["count"].sum() > 0:
            ratios = sub["mean"] / sub["base_units"]
            uplift[b] = float(np.average(ratios, weights=sub["count"]) - 1)
        else:
            uplift[b] = float("nan")
    g["observed_uplift"] = g["bucket"].astype(str).map(uplift)
    m, dd = g["pre_discount_margin"], g["avg_discount"]
    g["breakeven_uplift"] = np.where((m - dd) > 0, m / (m - dd) - 1, np.inf)
    g.loc[g["bucket"] == "No discount", ["observed_uplift", "breakeven_uplift"]] = np.nan
    g["verdict"] = np.where(g["bucket"] == "No discount", "baseline",
                            np.where(g["observed_uplift"] >= g["breakeven_uplift"], "Profit-accretive", "Margin-dilutive"))
    cat = d.groupby("category").apply(lambda x: pd.Series({
        "discounted_share": (x["discount_pct"] > 0).mean(), "avg_discount": x["discount_amt"].sum() / x["gross_sales"].sum(),
        "margin_discounted": x.loc[x["discount_pct"] > 0, "profit"].sum() / max(x.loc[x["discount_pct"] > 0, "revenue"].sum(), 1e-9),
        "margin_full_price": x.loc[x["discount_pct"] == 0, "profit"].sum() / max(x.loc[x["discount_pct"] == 0, "revenue"].sum(), 1e-9)}),
        include_groups=False).reset_index()
    return dict(buckets=g.drop(columns=["gross", "cogs", "disc"]), by_category=cat, uplift=uplift)


def _ratio_to_cma(series: pd.Series) -> pd.Series:
    """Classical decomposition ratio: actual / centred 12-month moving average (removes trend/growth)."""
    cma = series.rolling(12).mean().rolling(2).mean().shift(-6)
    return series / cma.replace(0, np.nan)


def seasonality(dim_sales: pd.DataFrame) -> dict:
    """Seasonal indices by ratio-to-centred-moving-average, so business growth does not masquerade as seasonality.

    Needs >= 24 months of history in scope; otherwise only the actual year x month heatmap and weekday pattern are returned.
    """
    if dim_sales.empty:
        return {}
    ms = dim_sales.groupby("month")["revenue"].sum()
    ms = ms.reindex(pd.date_range(ms.index.min(), ms.index.max(), freq="MS")).fillna(0)
    heat = dim_sales.assign(year=dim_sales["order_date"].dt.year, m=dim_sales["order_date"].dt.month).pivot_table(
        index="year", columns="m", values="revenue", aggfunc="sum")
    out = dict(heatmap=heat, months_available=int(len(ms)))
    if len(ms) >= 24:
        ratio = _ratio_to_cma(ms).dropna()
        if ratio.index.month.nunique() == 12:
            mi = ratio.groupby(ratio.index.month).mean()
            out["month_index"] = mi / mi.mean()
            cat_idx = {}
            for c, g in dim_sales.groupby("category"):
                s = g.groupby("month")["revenue"].sum().reindex(ms.index).fillna(0)
                r = _ratio_to_cma(s).dropna()
                if r.index.month.nunique() == 12:
                    x = r.groupby(r.index.month).mean()
                    cat_idx[c] = x / x.mean()
            if cat_idx:
                out["category_month_index"] = pd.DataFrame(cat_idx).T.reindex(columns=range(1, 13))
    dd = dim_sales.groupby("order_date")["revenue"].sum()
    wd = dd.groupby(dd.index.dayofweek).mean()
    out["weekday_index"] = (wd / wd.mean()).reindex(range(7))
    return out


def inventory_performance(inv: pd.DataFrame, products: pd.DataFrame, categories: pd.DataFrame, sales_demand: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Stock cover vs recent demand. `sales_demand` = Completed lines filtered by date/category only (stock is not tracked by region)."""
    span = min(90, f.days)
    recent = sales_demand[sales_demand["order_date"] > f.end - pd.Timedelta(days=span)]
    units = recent.groupby("product_id")["quantity"].sum()
    p = products.merge(categories[["category_id", "category_name"]], on="category_id").merge(inv, on="product_id", how="left")
    p["units_recent"] = p["product_id"].map(units).fillna(0)
    p["daily_demand"] = p["units_recent"] / span
    p["days_cover"] = np.where(p["daily_demand"] > 0, p["stock_on_hand"] / p["daily_demand"].replace(0, np.nan), np.inf)
    p["annual_turnover"] = np.where(p["stock_on_hand"] > 0, p["daily_demand"] * 365 / p["stock_on_hand"].replace(0, np.nan), np.nan)
    p["stock_value_cost"] = p["stock_on_hand"] * p["unit_cost"]
    cond = [
        p["daily_demand"] == 0,
        (p["stock_on_hand"] == 0),
        p["days_cover"] < p["lead_time_days"],
        p["stock_on_hand"] <= p["reorder_level"],
        p["days_cover"] > 120,
    ]
    p["status"] = np.select(cond, ["No recent demand", "Out of stock", "Stock-out risk", "Reorder now", "Overstock"], default="Healthy")
    p["category"] = p["category_name"]
    return p.drop(columns=["category_name"])


# ======================================================================================
# Marketing
# ======================================================================================
def campaign_performance(fact: pd.DataFrame, f: Filters, campaigns: pd.DataFrame, customers: pd.DataFrame, regions: pd.DataFrame,
                         cdaily: pd.DataFrame) -> pd.DataFrame:
    """Per-campaign results inside the window.

    Derived from transactions : attributed orders / revenue / profit, new customers, CAC, ROAS.
    From the (synthetic) spend ledger: spend, prorated by day to the window.
    SIMULATED                 : impressions, clicks -> CTR, CPC, conversion rate.
    If category/region/customer-type filters are on, spend is allocated by attributed-revenue share of the filtered slice.
    """
    sales_f = completed(apply_filters(fact, f))
    sales_base = completed(apply_filters(fact, f.without_dims()))
    att_f = sales_f[sales_f["campaign_id"].notna()]
    att_b = sales_base[sales_base["campaign_id"].notna()]
    a = att_f.groupby("campaign_id").agg(orders=("order_id", "nunique"), revenue=("revenue", "sum"), profit=("profit", "sum"))
    base_rev = att_b.groupby("campaign_id")["revenue"].sum()
    win = cdaily[(cdaily["date"] >= f.start) & (cdaily["date"] <= f.end)]
    w = win.groupby("campaign_id").agg(spend_window=("spend", "sum"), clicks=("clicks", "sum"), impressions=("impressions", "sum"))
    cust = customers.merge(regions[["state_code", "region_name"]], on="state_code", how="left")
    if f.customer_types:
        cust = cust[cust["customer_type"].isin(f.customer_types)]
    if f.regions:
        cust = cust[cust["region_name"].isin(f.regions)]
    cn = cust[(cust["signup_date"] >= f.start) & (cust["signup_date"] <= f.end) & cust["acquisition_campaign_id"].notna()]
    new_c = cn.groupby("acquisition_campaign_id").size().rename("new_customers")
    c = campaigns.set_index("campaign_id")[["campaign_name", "channel", "start_date", "end_date", "spend"]].join(w, how="inner")
    if f.channels:
        c = c[c["channel"].isin(f.channels)]
    c = c.join(a, how="left").join(new_c, how="left")
    for col in ("orders", "revenue", "profit", "new_customers"):
        c[col] = c[col].fillna(0)
    if f.has_dim_filters:
        share = (c["revenue"] / base_rev.reindex(c.index)).replace([np.inf, -np.inf], np.nan).fillna(0)
        c["alloc_share"] = share
    else:
        c["alloc_share"] = 1.0
    c["spend_alloc"] = c["spend_window"] * c["alloc_share"]
    c["clicks_sim"] = c["clicks"] * c["alloc_share"]
    c["impressions_sim"] = c["impressions"] * c["alloc_share"]
    c = c.reset_index()
    c["roas"] = c["revenue"] / c["spend_alloc"].replace(0, np.nan)
    c["profit_roi"] = (c["profit"] - c["spend_alloc"]) / c["spend_alloc"].replace(0, np.nan)
    c["cac"] = c["spend_alloc"] / c["new_customers"].replace(0, np.nan)
    c["conv_rate_sim"] = c["orders"] / c["clicks_sim"].replace(0, np.nan)
    c["ctr_sim"] = c["clicks_sim"] / c["impressions_sim"].replace(0, np.nan)
    c["cpc_sim"] = c["spend_alloc"] / c["clicks_sim"].replace(0, np.nan)
    return c[c["spend_alloc"] > 0].sort_values("revenue", ascending=False).reset_index(drop=True)


def channel_performance(cp: pd.DataFrame) -> pd.DataFrame:
    if cp.empty:
        return pd.DataFrame()
    g = cp.groupby("channel").agg(campaigns=("campaign_id", "count"), spend=("spend_alloc", "sum"), orders=("orders", "sum"), revenue=("revenue", "sum"),
                                  profit=("profit", "sum"), new_customers=("new_customers", "sum"), clicks=("clicks_sim", "sum"),
                                  impressions=("impressions_sim", "sum")).reset_index()
    g["roas"] = g["revenue"] / g["spend"].replace(0, np.nan)
    g["cac"] = g["spend"] / g["new_customers"].replace(0, np.nan)
    g["conv_rate_sim"] = g["orders"] / g["clicks"].replace(0, np.nan)
    g["ctr_sim"] = g["clicks"] / g["impressions"].replace(0, np.nan)
    g["profit_roi"] = (g["profit"] - g["spend"]) / g["spend"].replace(0, np.nan)
    return g.sort_values("revenue", ascending=False).reset_index(drop=True)


def marketing_totals(cp: pd.DataFrame, sales: pd.DataFrame) -> dict:
    spend = float(cp["spend_alloc"].sum()) if len(cp) else 0.0
    rev = float(cp["revenue"].sum()) if len(cp) else 0.0
    new_c = float(cp["new_customers"].sum()) if len(cp) else 0.0
    orders = float(cp["orders"].sum()) if len(cp) else 0.0
    clicks = float(cp["clicks_sim"].sum()) if len(cp) else 0.0
    total_rev = float(sales["revenue"].sum())
    return dict(spend=spend, attributed_revenue=rev, attributed_orders=orders, roas=safe_div(rev, spend), cac=safe_div(spend, new_c),
                new_customers=new_c, conv_rate_sim=safe_div(orders, clicks), attributed_share=safe_div(rev, total_rev, 0.0))


# ======================================================================================
# EDA & statistics
# ======================================================================================
def order_level(sales: pd.DataFrame) -> pd.DataFrame:
    return sales.groupby("order_id").agg(order_date=("order_date", "first"), customer_id=("customer_id", "first"), revenue=("revenue", "sum"),
                                         profit=("profit", "sum"), items=("order_item_id", "count"), units=("quantity", "sum"),
                                         discount_amt=("discount_amt", "sum"), gross=("gross_sales", "sum")).reset_index()


def describe_table(sales: pd.DataFrame) -> pd.DataFrame:
    if sales.empty:
        return pd.DataFrame()
    o = order_level(sales)
    cols = {"Order value ($)": o["revenue"], "Order profit ($)": o["profit"], "Items per order": o["items"], "Units per order": o["units"],
            "Line quantity": sales["quantity"], "Unit price ($)": sales["unit_price"], "Discount %": sales["discount_pct"] * 100,
            "Line margin %": (sales["profit"] / sales["revenue"].replace(0, np.nan)) * 100}
    rows = []
    for name, s in cols.items():
        s = s.dropna()
        rows.append({"variable": name, "count": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(), "25%": s.quantile(.25), "median": s.median(),
                     "75%": s.quantile(.75), "max": s.max(), "skew": stats.skew(s), "kurtosis": stats.kurtosis(s)})
    return pd.DataFrame(rows)


def correlation_matrix(sales: pd.DataFrame, method: str = "spearman") -> pd.DataFrame:
    if sales.empty or len(sales) < 10:
        return pd.DataFrame()
    d = pd.DataFrame({"quantity": sales["quantity"], "unit_price": sales["unit_price"], "discount_pct": sales["discount_pct"],
                      "line_revenue": sales["revenue"], "line_profit": sales["profit"],
                      "margin_pct": sales["profit"] / sales["revenue"].replace(0, np.nan)}).dropna()
    return d.corr(method=method)


def outlier_report(sales: pd.DataFrame) -> dict:
    """Order-value outliers by IQR fences (1.5x) and robust z-score (MAD). Outliers are reported, not removed."""
    o = order_level(sales)
    if len(o) < 20:
        return {}
    x = o["revenue"]
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr; lo = q1 - 1.5 * iqr
    med = x.median(); mad = np.median(np.abs(x - med)) or 1e-9
    rz = 0.6745 * (x - med) / mad
    o = o.assign(iqr_outlier=(x > hi) | (x < lo), robust_z=rz, mad_outlier=rz.abs() > 3.5)
    return dict(orders=o, upper_fence=float(hi), lower_fence=float(lo), n_iqr=int(o["iqr_outlier"].sum()), n_mad=int(o["mad_outlier"].sum()),
                share_orders=float(o["iqr_outlier"].mean()), share_revenue=float(o.loc[o["iqr_outlier"], "revenue"].sum() / x.sum()),
                median=float(med), q1=float(q1), q3=float(q3), qty_flagged=int(sales["qty_outlier"].sum()))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((a.mean() - b.mean()) / sp) if sp else float("nan")


def hypothesis_tests(sales: pd.DataFrame, fact_f: pd.DataFrame) -> list[dict]:
    """A small battery of tests with plain-English readings. alpha = 0.05."""
    out = []
    if len(sales) < 100:
        return out
    # 1. discount vs units per line
    a = sales.loc[sales["discount_pct"] > 0, "quantity"].values.astype(float)
    b = sales.loc[sales["discount_pct"] == 0, "quantity"].values.astype(float)
    if len(a) > 30 and len(b) > 30:
        t = stats.ttest_ind(a, b, equal_var=False)
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = _cohens_d(a, b)
        out.append(dict(test="Discounted vs full-price lines: units per line", method="Welch t-test (+ Mann-Whitney U check)",
                        h0="Mean units per line is equal for discounted and full-price lines", statistic=float(t.statistic), p_value=float(t.pvalue),
                        p_value_alt=float(u.pvalue), effect=d, effect_name="Cohen's d",
                        reading=(f"Discounted lines average {a.mean():.2f} units vs {b.mean():.2f} at full price (d={d:.2f}). "
                                 + ("Significant at 5% - but this is observational and not adjusted for category/customer mix." if t.pvalue < .05 else "No significant difference at 5%."))))
    # 2. weekday vs weekend daily revenue
    dd = sales.groupby("order_date")["revenue"].sum()
    wk = dd[dd.index.dayofweek < 5].values; we = dd[dd.index.dayofweek >= 5].values
    if len(wk) > 20 and len(we) > 8:
        t = stats.ttest_ind(wk, we, equal_var=False)
        u = stats.mannwhitneyu(wk, we, alternative="two-sided")
        d = _cohens_d(wk, we)
        out.append(dict(test="Weekday vs weekend: daily revenue", method="Welch t-test (+ Mann-Whitney U check)",
                        h0="Mean daily revenue is equal on weekdays and weekends", statistic=float(t.statistic), p_value=float(t.pvalue),
                        p_value_alt=float(u.pvalue), effect=d, effect_name="Cohen's d",
                        reading=(f"Weekday days average ${wk.mean():,.0f} vs ${we.mean():,.0f} on weekends (d={d:.2f}). "
                                 + ("Significant at 5%." if t.pvalue < .05 else "No significant difference at 5%."))))
    # 3. order value by customer type
    o = sales.groupby("order_id").agg(rev=("revenue", "sum"), ctype=("customer_type", "first"))
    groups = [g["rev"].values for _, g in o.groupby("ctype") if len(g) > 10]
    if len(groups) >= 2:
        h = stats.kruskal(*groups)
        n = sum(len(g) for g in groups); k = len(groups)
        eps2 = float((h.statistic - k + 1) / (n - k)) if n > k else float("nan")
        meds = o.groupby("ctype")["rev"].median().round(0).to_dict()
        out.append(dict(test="Order value across customer types", method="Kruskal-Wallis H",
                        h0="Order-value distributions are the same for all customer types", statistic=float(h.statistic), p_value=float(h.pvalue),
                        p_value_alt=float("nan"), effect=eps2, effect_name="epsilon-squared",
                        reading=f"Median order value by type: {meds}. " + ("Distributions differ significantly (5%)." if h.pvalue < .05 else "No significant difference (5%).")))
    # 4. returns by customer type (all statuses)
    if len(fact_f):
        ot = fact_f.groupby("order_id").agg(status=("status", "first"), ctype=("customer_type", "first"))
        ot = ot[ot["status"].isin(["Completed", "Returned"])]
        ct = pd.crosstab(ot["ctype"], ot["status"] == "Returned")
        if ct.shape == (ct.shape[0], 2) and ct.shape[0] >= 2 and (ct.values.sum(axis=0) > 0).all():
            chi2, p, _, _ = stats.chi2_contingency(ct)
            v = float(np.sqrt(chi2 / ct.values.sum()))
            rates = (ct[True] / ct.sum(axis=1)).round(4).mul(100).round(2).to_dict()
            out.append(dict(test="Return rate across customer types", method="Chi-square test of independence",
                            h0="Return rate does not depend on customer type", statistic=float(chi2), p_value=float(p), p_value_alt=float("nan"),
                            effect=v, effect_name="Cramer's V",
                            reading=f"Return rates (%): {rates}. " + ("Association is significant (5%)." if p < .05 else "No significant association (5%).")))
    return out


def trend_analysis(monthly: pd.DataFrame) -> dict:
    """OLS trend on monthly revenue (complete months only) + simple descriptive growth."""
    if monthly.empty:
        return {}
    m = monthly[~monthly["partial"]].copy()
    if len(m) < 6:
        return {}
    x = np.arange(len(m)); y = m["revenue"].values
    lr = stats.linregress(x, y)
    return dict(slope_per_month=float(lr.slope), intercept=float(lr.intercept), r2=float(lr.rvalue ** 2), p_value=float(lr.pvalue),
                pct_per_month=float(lr.slope / y.mean()), months=int(len(m)), fitted=pd.Series(lr.intercept + lr.slope * x, index=m["month"]),
                actual=pd.Series(y, index=m["month"]))
