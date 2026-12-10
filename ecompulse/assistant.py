"""AI Business Intelligence assistant - the analytics engine.

Flow:  question -> intent routing -> computations on the CURRENT FILTERED data -> structured Answer
       (findings, numeric evidence tables, hypotheses, recommendations, caveats)
       -> optional LLM narration (ecompulse.llm), which is verified against the evidence.

Nothing here is invented: every figure comes from a pandas computation on the filtered dataset. Reasons are phrased as
hypotheses ("consistent with"), never as proven causes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analytics as A
from .core import Filters, apply_filters, completed, pct_change
from .fmt import money, num, pct


@dataclass
class Answer:
    intent: str
    title: str
    findings: list[str] = field(default_factory=list)
    evidence: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    facts: list[float] = field(default_factory=list)


@dataclass
class Context:
    fact: pd.DataFrame
    dims: dict
    f: Filters
    churn: dict | None = None            # optional ML result (ecompulse.ml.train_churn_model)
    forecast: dict | None = None
    _cache: dict = field(default_factory=dict)

    def get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def fact_f(self):
        return self.get("fact_f", lambda: apply_filters(self.fact, self.f))

    @property
    def sales(self):
        return self.get("sales", lambda: completed(self.fact_f))

    @property
    def prev_window(self):
        return self.f.prev_window()

    @property
    def prev_sales(self):
        ps, pe = self.prev_window
        return self.get("prev", lambda: completed(apply_filters(self.fact, self.f, start=ps, end=pe)))

    @property
    def has_prev(self):
        return self.prev_window[0] >= self.fact["order_date"].min()

    @property
    def dim_sales(self):
        return self.get("dim", lambda: completed(apply_filters(self.fact, self.f, dates=False)))

    @property
    def cust_hist(self):
        """Completed lines in the 365 days up to the window end (dimension filters kept, date window ignored).
        Customer-behaviour analyses (RFM, churn flags) need history longer than a 1-month selection."""
        def mk():
            d = self.dim_sales
            return d[(d["order_date"] <= self.f.end) & (d["order_date"] > self.f.end - pd.Timedelta(days=365))]
        return self.get("cust_hist", mk)

    @property
    def cdaily(self):
        return self.get("cdaily", lambda: A.campaign_daily(self.dims["campaigns"]))

    @property
    def products_full(self):
        def mk():
            return self.dims["products"].merge(self.dims["categories"], on="category_id").rename(columns={"category_name": "category"})
        return self.get("pfull", mk)


# --------------------------------------------------------------------------------------
# Intent routing
# --------------------------------------------------------------------------------------
INTENTS = [
    ("sales_change", r"\b(why|reason|cause|explain|drop|decreas|declin|fell|fall|down|lower|dip|slump|decline|change)\w*\b.*\b(sales?|revenue|orders?)\b|\b(sales?|revenue|orders?)\b.*\b(drop|decreas|declin|fell|fall|down|lower|dip|slump|decline|changed?)\w*"),
    ("profit_products", r"\b(profit|profitable|profitability|margin)\w*\b.*\b(product|item|sku)s?\b|\b(product|item|sku)s?\b.*\b(profit|profitable|margin)\w*"),
    ("inventory", r"\b(inventory|stock|stocking|reorder|shortage|overstock|replenish)\w*\b"),
    ("at_risk", r"\b(churn|leav|lapse|losing|retention|inactive|defect|win.?back)\w*\b|\b(customers?|clients?|accounts?|buyers?)\b.*\brisk\b|\brisk\b.*\b(customers?|clients?|accounts?|buyers?)\b"),
    ("top_category", r"\b(categor|department)\w*\b"),
    ("improve", r"\b(improve|recommend|should|focus|priorit|action|next month|management|advice|suggest|strateg)\w*\b"),
    ("marketing", r"\b(market|campaign|channel|roas|cac|ad spend|advertis|acquisition)\w*\b"),
    ("region", r"\b(region|state|geograph|where)\w*\b"),
    ("forecast", r"\b(forecast|predict|next 30|projection|expect)\w*\b"),
    ("products", r"\b(product|best.?sell|top.?sell|worst|low.?perform)\w*\b"),
    ("customers", r"\b(customer|rfm|segment|loyal|champion)\w*\b"),
]

SUGGESTED = [
    "Why did sales decrease this month?",
    "Which products generate the highest profit?",
    "Which customers are at risk of leaving?",
    "Which category has the highest revenue?",
    "What should management improve next month?",
    "Which marketing channel performs best?",
    "Which products are at risk of stocking out?",
    "How is revenue likely to trend over the next 30 days?",
]


def classify(question: str) -> str:
    q = question.lower().strip()
    for name, pat in INTENTS:
        if re.search(pat, q):
            return name
    return "overview"


def answer(question: str, ctx: Context) -> Answer:
    if ctx.fact_f.empty or ctx.sales.empty:
        return Answer("empty", "No data in the current selection", findings=["There are no completed orders for the selected filters."],
                      recommendations=["Widen the date range or clear some filters, then ask again."])
    intent = classify(question)
    fn = {"sales_change": _sales_change, "profit_products": _profit_products, "at_risk": _at_risk, "top_category": _top_category,
          "improve": _improve, "marketing": _marketing, "region": _region, "forecast": _forecast, "inventory": _inventory,
          "products": _products, "customers": _customers, "overview": _overview}[intent]
    a = fn(ctx)
    a.intent = intent
    return a


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _delta_table(cur: pd.DataFrame, prev: pd.DataFrame, by: str, val: str = "revenue") -> pd.DataFrame:
    c = cur.groupby(by)[val].sum().rename("current")
    p = prev.groupby(by)[val].sum().rename("previous")
    t = pd.concat([c, p], axis=1).fillna(0.0)
    t["change"] = t["current"] - t["previous"]
    t["change_pct"] = t.apply(lambda r: pct_change(r["current"], r["previous"]), axis=1)
    return t.sort_values("change").reset_index()


def _note_scope(a: Answer, ctx: Context):
    a.caveats.append(f"Scope: {ctx.f.describe()}.")
    a.caveats.append("Data is synthetic demo data.")


# --------------------------------------------------------------------------------------
# 1. Why did sales change?
# --------------------------------------------------------------------------------------
def _sales_change(ctx: Context) -> Answer:
    f = ctx.f
    ps, pe = ctx.prev_window
    a = Answer("sales_change", "")
    if not ctx.has_prev:
        a.title = "Sales change analysis"
        a.findings = ["There is no earlier comparison period of the same length before the selected start date, so a change cannot be measured."]
        a.recommendations = ["Move the start date forward (or shorten the range) so an equal-length prior period exists."]
        _note_scope(a, ctx)
        return a
    cur, prev = ctx.sales, ctx.prev_sales
    k = A.kpi_block(cur); kp = A.kpi_block(prev)
    chg = pct_change(k["revenue"], kp["revenue"])
    word = "decreased" if chg < 0 else "increased"
    a.title = f"Revenue {word} {pct(abs(chg))} vs the previous {f.days} days" if np.isfinite(chg) else "Sales change analysis"
    a.findings.append(f"Revenue {money(k['revenue'])} vs {money(kp['revenue'])} in {ps:%d %b %Y} - {pe:%d %b %Y} ({pct(chg, signed=True)}).")
    # volume vs value decomposition
    o_chg, aov_chg = pct_change(k["orders"], kp["orders"]), pct_change(k["aov"], kp["aov"])
    cust_chg = pct_change(k["customers"], kp["customers"])
    vol_effect = (k["orders"] - kp["orders"]) * kp["aov"]
    aov_effect = (k["aov"] - kp["aov"]) * k["orders"]
    a.evidence.append(("Revenue bridge (orders x average order value)", pd.DataFrame({
        "driver": ["Order volume effect", "Average order value effect", "Total change"],
        "usd": [vol_effect, aov_effect, k["revenue"] - kp["revenue"]]})))
    a.findings.append(f"Orders {num(k['orders'])} vs {num(kp['orders'])} ({pct(o_chg, signed=True)}); average order value {money(k['aov'], 2)} vs {money(kp['aov'], 2)} "
                      f"({pct(aov_chg, signed=True)}); active customers {num(k['customers'])} vs {num(kp['customers'])} ({pct(cust_chg, signed=True)}).")
    a.findings.append(f"Of the {money(k['revenue'] - kp['revenue'])} change, {money(vol_effect)} comes from order volume and {money(aov_effect)} from order value.")
    # drivers
    drivers = {}
    for dim, label in (("category", "Category"), ("region", "Region"), ("customer_type", "Customer type"), ("channel", "Acquisition channel")):
        t = _delta_table(cur, prev, dim)
        drivers[dim] = t
        a.evidence.append((f"Revenue change by {label.lower()}", t))
    cat = drivers["category"]
    worst, best = cat.iloc[0], cat.iloc[-1]
    tot = k["revenue"] - kp["revenue"]
    if tot < 0 and worst["change"] < 0:
        share = worst["change"] / tot
        a.findings.append(f"Largest decline: {worst['category']} ({money(worst['change'])}, {pct(worst['change_pct'], signed=True)}), about {pct(share, 0)} of the net decline.")
    elif tot >= 0:
        a.findings.append(f"Largest gain: {best['category']} ({money(best['change'])}, {pct(best['change_pct'], signed=True)}).")
    if tot < 0 and best["change"] > 0:
        a.findings.append(f"Partly offset by {best['category']} ({money(best['change'])}, {pct(best['change_pct'], signed=True)}).")
    reg = drivers["region"]
    if len(reg) > 1:
        r0 = reg.iloc[0] if tot < 0 else reg.iloc[-1]
        a.findings.append(f"{'Weakest' if tot < 0 else 'Strongest'} region: {r0['region']} ({money(r0['change'])}, {pct(r0['change_pct'], signed=True)}).")
    # leakage / discount / marketing / inventory signals
    fprev = apply_filters(ctx.fact, f, start=ps, end=pe)
    lk, lkp = A.leakage(ctx.fact_f), A.leakage(fprev)
    if lk["orders"] and lkp["orders"]:
        a.evidence.append(("Returns and cancellations", pd.DataFrame({
            "metric": ["Return rate", "Cancellation rate", "Returned value", "Cancelled value"],
            "current": [pct(lk["return_rate"]), pct(lk["cancel_rate"]), money(lk["returned_value"]), money(lk["cancelled_value"])],
            "previous": [pct(lkp["return_rate"]), pct(lkp["cancel_rate"]), money(lkp["returned_value"]), money(lkp["cancelled_value"])]})))
        if lk["cancel_rate"] - lkp["cancel_rate"] > 0.015:
            a.reasons.append(f"Cancellation rate rose from {pct(lkp['cancel_rate'])} to {pct(lk['cancel_rate'])}, consistent with lost sales from unfulfilled orders (worth checking stock availability).")
        if lk["return_rate"] - lkp["return_rate"] > 0.01:
            a.reasons.append(f"Return rate rose from {pct(lkp['return_rate'])} to {pct(lk['return_rate'])}.")
    if k["gross_sales"] and kp["gross_sales"]:
        dr, drp = k["discounts"] / k["gross_sales"], kp["discounts"] / kp["gross_sales"]
        if abs(dr - drp) > 0.005:
            a.reasons.append(f"Average discount rate moved from {pct(drp)} to {pct(dr)}, which affects revenue per unit and margin.")
    m, mp = k["margin"], kp["margin"]
    if np.isfinite(m) and np.isfinite(mp) and abs(m - mp) > 0.01:
        a.reasons.append(f"Gross margin moved from {pct(mp)} to {pct(m)} ({(m - mp) * 100:+.1f} pts).")
    s_cur, s_prev = A.spend_in_window(ctx.cdaily, f), A.spend_in_window(ctx.cdaily, f, start=ps, end=pe)
    if s_prev > 0:
        sp_chg = pct_change(s_cur, s_prev)
        a.evidence.append(("Marketing spend (synthetic ledger)", pd.DataFrame({"period": ["current", "previous"], "spend_usd": [s_cur, s_prev]})))
        if sp_chg < -0.15 and cust_chg < -0.05:
            a.reasons.append(f"Marketing spend fell {pct(abs(sp_chg), 0)} ({money(s_cur)} vs {money(s_prev)}) while active customers fell {pct(abs(cust_chg), 0)} - consistent with reduced acquisition, though not proof.")
        elif sp_chg > 0.15 and cust_chg < 0:
            a.reasons.append(f"Spend rose {pct(sp_chg, 0)} yet active customers fell - campaign efficiency deserves review.")
    # seasonality hint
    se = A.seasonality(ctx.dim_sales)
    if "month_index" in se and f.days <= 62:
        mi = se["month_index"]
        i_cur, i_prev = mi.get(f.end.month, np.nan), mi.get(ps.month, np.nan)
        if np.isfinite(i_cur) and np.isfinite(i_prev) and abs(i_cur / i_prev - 1) > 0.1:
            a.reasons.append(f"Seasonal indices differ: {f.end:%B} typically runs at {i_cur:.2f}x an average month vs {i_prev:.2f}x for {ps:%B}, so part of the change is expected seasonality.")
    inv = A.inventory_performance(ctx.dims["inventory"], ctx.products_full, ctx.dims["categories"], completed(apply_filters(ctx.fact, f, dims=False)), f)
    low = inv[inv["status"].isin(["Out of stock", "Stock-out risk"]) & (inv["category"] == worst["category"])] if tot < 0 else inv.iloc[0:0]
    if len(low):
        a.reasons.append(f"{len(low)} of {worst['category']}'s products are out of stock or below lead-time cover, which can cap sales.")
    if not a.reasons:
        a.reasons.append("No single operational signal stands out in the data; the change looks spread across categories and customer groups.")
    a.recommendations = []
    if tot < 0:
        a.recommendations.append(f"Investigate {worst['category']} first - it explains the largest share of the decline.")
        if vol_effect < aov_effect:
            a.recommendations.append("Volume is the main problem: review acquisition spend and re-engagement of lapsed customers (see Customer Analytics).")
        else:
            a.recommendations.append("Order value is the main problem: review discounting and basket composition.")
    else:
        a.recommendations.append(f"Protect momentum in {best['category']} and check inventory cover for it.")
    a.recommendations.append("Compare with the same period last year before acting, to separate seasonality from genuine change.")
    a.caveats.append("Associations shown are observational; they indicate where to look, not what caused the change.")
    _note_scope(a, ctx)
    a.facts += [k["revenue"], kp["revenue"], chg, vol_effect, aov_effect]
    return a


# --------------------------------------------------------------------------------------
# 2. Highest-profit products
# --------------------------------------------------------------------------------------
def _profit_products(ctx: Context) -> Answer:
    ps = A.product_summary(ctx.sales, ctx.products_full, ctx.f)
    ps = ps[ps["revenue"] > 0]
    top = ps.sort_values("profit", ascending=False).head(10)
    tot_p = ctx.sales["profit"].sum()
    a = Answer("profit_products", f"Top profit generator: {top.iloc[0]['product_name']}")
    share = top["profit"].sum() / tot_p
    a.findings.append(f"The top 10 products generate {money(top['profit'].sum())} of {money(tot_p)} total profit ({pct(share, 0)}).")
    t1 = top.iloc[0]
    a.findings.append(f"#1 {t1['product_name']} ({t1['category']}): profit {money(t1['profit'])} on revenue {money(t1['revenue'])} (margin {pct(t1['margin'])}).")
    hi_margin = ps[ps["revenue"] >= ps["revenue"].median()].sort_values("margin", ascending=False).head(3)
    a.findings.append("Highest-margin products among above-median sellers: " + "; ".join(f"{r.product_name} ({pct(r.margin)})" for r in hi_margin.itertuples()) + ".")
    loss = ps[ps["profit"] <= 0]
    if len(loss):
        a.findings.append(f"{len(loss)} product(s) lost money in this scope.")
    a.evidence.append(("Top 10 products by profit", top[["product_name", "category", "revenue", "profit", "margin", "units"]]))
    bot = ps.sort_values("margin").head(5)
    a.evidence.append(("Lowest-margin products", bot[["product_name", "category", "revenue", "profit", "margin", "discount_rate"]]))
    cat_share = top.groupby("category")["profit"].sum().sort_values(ascending=False)
    a.reasons.append(f"Profit is concentrated in {cat_share.index[0]} ({pct(cat_share.iloc[0] / top['profit'].sum(), 0)} of the top-10 profit); high-priced items with decent margins and volume dominate in absolute dollars.")
    if ps["discount_rate"].corr(ps["margin"]) < -0.2:
        a.reasons.append(f"Across products, higher average discount rates go with lower margins (correlation {ps['discount_rate'].corr(ps['margin']):.2f}) - an association, not proof that discounts alone cause the gap.")
    a.recommendations = [f"Keep {t1['product_name']} and the other top-10 items well stocked and prominent.",
                         "Review price/discount policy on the lowest-margin products listed in the evidence table." if len(bot) else "",
                         "Rank products by profit, not revenue, in merchandising decisions."]
    a.recommendations = [r for r in a.recommendations if r]
    a.facts += [tot_p, share]
    _note_scope(a, ctx)
    return a


# --------------------------------------------------------------------------------------
# 3. At-risk customers
# --------------------------------------------------------------------------------------
def _at_risk(ctx: Context) -> Answer:
    f = ctx.f
    first = ctx.dim_sales.groupby("customer_id")["order_date"].min()
    hist = ctx.cust_hist
    r = A.rfm(hist, first, f.end)
    ci = A.churn_indicators(r, hist, f)
    a = Answer("at_risk", "Customers at risk of leaving")
    a.caveats.append("Customer-risk analysis uses the 12 months up to the end date (not just the selected window) so purchase patterns are visible.")
    seg = A.segment_summary(r)
    ar = seg[seg["segment"] == "At-Risk Customers"]
    if len(ar):
        row = ar.iloc[0]
        a.findings.append(f"{num(row['customers'])} customers ({pct(row['customer_share'], 0)}) are 'At-Risk' (previously frequent, now inactive) and account for {money(row['revenue'])} ({pct(row['revenue_share'], 0)}) of trailing-12-month revenue.")
    hi = ci[ci["risk_level"] == "High"].sort_values("monetary", ascending=False)
    a.findings.append(f"{num(len(hi))} customers trip two or more rule-based churn flags (overdue vs usual purchase gap, 120+ days inactive, or revenue down 50%+); they represent {money(hi['monetary'].sum())} of trailing-12-month revenue.")
    if len(hi):
        a.evidence.append(("Highest-value customers with HIGH rule-based churn risk",
                           hi.head(10)[["customer", "type", "state", "monetary", "frequency", "recency_days", "median_gap_days", "flags"]]))
    a.evidence.append(("RFM segment summary", seg[["segment", "customers", "revenue", "avg_recency", "avg_frequency"]]))
    if ctx.churn and "scores" in ctx.churn:
        sc = ctx.churn["scores"]
        if ctx.f.customer_types:
            sc = sc[sc["type"].isin(ctx.f.customer_types)]
        high = sc[sc["risk_tier"] == "High"].sort_values("expected_revenue_at_risk", ascending=False)
        auc = ctx.churn["metrics"].iloc[0]["roc_auc"]
        a.findings.append(f"ML model (validated ROC-AUC {auc:.2f} on later months): {num(len(high))} customers have a High modelled probability of no purchase in the next {ctx.churn['horizon']} days; "
                          f"expected revenue at risk is about {money(high['expected_revenue_at_risk'].sum())}.")
        a.evidence.append(("Top customers by expected revenue at risk (ML)", high.head(10)[["customer", "type", "state", "churn_prob", "revenue_12m", "expected_revenue_at_risk"]]))
    by_type = ci.groupby("type")["risk_level"].apply(lambda s: (s == "High").mean()).rename("high_risk_share").reset_index()
    a.evidence.append(("High-risk share by customer type", by_type))
    a.reasons = ["Customers whose gap since last order is far longer than their own usual gap are consistent with having switched supplier or finished a seasonal need.",
                 "School customers buy seasonally, so some inactivity is expected outside the back-to-school period - check type-level patterns before treating them as lost."]
    a.recommendations = ["Contact the high-value high-risk accounts personally (account manager call / tailored offer).",
                         "Run an automated win-back email to the rest of the At-Risk segment; measure response against a held-out group.",
                         "Review why overdue business accounts stopped ordering (price, availability, service)."]
    a.caveats += ["Rule-based flags are heuristics; the ML probabilities are estimates validated on later months, not certainties."]
    a.facts += [len(hi)]
    _note_scope(a, ctx)
    return a


# --------------------------------------------------------------------------------------
# 4. Top category
# --------------------------------------------------------------------------------------
def _top_category(ctx: Context) -> Answer:
    cs = A.category_summary(ctx.sales)
    a = Answer("top_category", f"{cs.iloc[0]['category']} has the highest revenue")
    t = cs.iloc[0]
    a.findings.append(f"{t['category']} leads with {money(t['revenue'])} ({pct(t['share'])} of revenue) and {money(t['profit'])} profit (margin {pct(t['margin'])}).")
    if len(cs) > 1:
        s = cs.iloc[1]
        a.findings.append(f"Runner-up: {s['category']} with {money(s['revenue'])} ({pct(s['share'])}).")
    bp = cs.sort_values("profit", ascending=False).iloc[0]
    if bp["category"] != t["category"]:
        a.findings.append(f"Note: {bp['category']} earns the most profit ({money(bp['profit'])}), not {t['category']}.")
    bm = cs.sort_values("margin", ascending=False).iloc[0]
    a.findings.append(f"Best margin: {bm['category']} ({pct(bm['margin'])}); weakest: {cs.sort_values('margin').iloc[0]['category']} ({pct(cs['margin'].min())}).")
    a.evidence.append(("Category performance", cs[["category", "department", "revenue", "profit", "margin", "units", "share"]]))
    if ctx.has_prev:
        d = _delta_table(ctx.sales, ctx.prev_sales, "category")
        a.evidence.append(("Revenue change vs previous period", d))
    a.reasons.append("Revenue ranking reflects price level x units sold: high-ticket categories can lead on dollars while lower-priced categories lead on volume.")
    a.recommendations = [f"Ensure {t['category']} inventory and promotion plans reflect its weight in revenue.",
                         "Evaluate categories on profit and margin as well as revenue before allocating budget."]
    a.facts += [t["revenue"], t["share"]]
    _note_scope(a, ctx)
    return a


# --------------------------------------------------------------------------------------
# 5. What should management improve?
# --------------------------------------------------------------------------------------
def _improve(ctx: Context) -> Answer:
    f = ctx.f
    a = Answer("improve", "Priorities for next month")
    k = A.kpi_block(ctx.sales)
    issues: list[tuple[float, str, str]] = []     # (estimated $ impact, finding, recommendation)
    # returns / cancellations
    lk = A.leakage(ctx.fact_f)
    lost = lk["returned_value"] + lk["cancelled_value"]
    if lk["orders"]:
        a.findings.append(f"Returns + cancellations tied up {money(lost)} of order value (return rate {pct(lk['return_rate'])}, cancellation rate {pct(lk['cancel_rate'])}).")
        o = ctx.fact_f.groupby(["category", "order_id"])["status"].first().reset_index()
        cr = o.groupby("category")["status"].apply(lambda s: (s == "Cancelled").mean()).rename("cancel_rate")
        rr = o.groupby("category")["status"].apply(lambda s: (s == "Returned").mean()).rename("return_rate")
        lt = pd.concat([cr, rr], axis=1).reset_index().sort_values("cancel_rate", ascending=False)
        a.evidence.append(("Cancellation / return rate by category", lt))
        w = lt.iloc[0]
        if w["cancel_rate"] > 1.5 * lt["cancel_rate"].median() and w["cancel_rate"] > 0.05:
            issues.append((lk["cancelled_value"], f"{w['category']} cancellation rate is {pct(w['cancel_rate'])} vs median {pct(lt['cancel_rate'].median())}.",
                           f"Fix availability/fulfilment for {w['category']}."))
    # inventory
    inv = A.inventory_performance(ctx.dims["inventory"], ctx.products_full, ctx.dims["categories"], completed(apply_filters(ctx.fact, f, dims=False)), f)
    risk = inv[inv["status"].isin(["Out of stock", "Stock-out risk", "Reorder now"])].copy()
    if len(risk):
        risk["monthly_rev_at_risk"] = risk["daily_demand"] * 30 * risk["list_price"]
        a.evidence.append(("Products needing replenishment (largest first)", risk.sort_values("monthly_rev_at_risk", ascending=False).head(10)[
            ["product_name", "category", "stock_on_hand", "daily_demand", "days_cover", "lead_time_days", "status", "monthly_rev_at_risk"]]))
        issues.append((float(risk["monthly_rev_at_risk"].sum()), f"{len(risk)} products are out of stock, below lead-time cover or at reorder level (about {money(risk['monthly_rev_at_risk'].sum())} of monthly demand at list price).",
                       "Place replenishment orders for the products in the evidence table, prioritising the highest monthly demand."))
    over = inv[inv["status"] == "Overstock"]
    if len(over):
        issues.append((float(over["stock_value_cost"].sum()) * 0.1, f"{len(over)} products hold more than 120 days of stock (tied-up cost value {money(over['stock_value_cost'].sum())}).",
                       "Pause purchasing and consider promotions for overstocked lines."))
    # marketing
    cp = A.campaign_performance(ctx.fact, f, ctx.dims["campaigns"], ctx.dims["customers"], ctx.dims["regions"], ctx.cdaily)
    chp = A.channel_performance(cp)
    if len(chp):
        a.evidence.append(("Channel efficiency", chp[["channel", "spend", "revenue", "roas", "cac", "profit_roi"]]))
        bad = chp[chp["profit_roi"] < 0]
        for r in bad.itertuples():
            issues.append((abs(r.profit_roi) * r.spend, f"{r.channel}: attributed profit does not cover spend (profit ROI {pct(r.profit_roi, 0)}, ROAS {r.roas:.1f}x).",
                           f"Cut or restructure {r.channel} spend; shift budget to the best-ROI channel ({chp.sort_values('profit_roi', ascending=False).iloc[0]['channel']})."))
    # discounting
    de = A.discount_effectiveness(ctx.sales)
    if de:
        b = de["buckets"]
        dil = b[b["verdict"] == "Margin-dilutive"]
        if len(dil):
            gap = dil["lines"].sum() * 0.0
            names = ", ".join(dil["bucket"].astype(str))
            issues.append((float(ctx.sales["discount_amt"].sum()) * 0.1, f"Discount tiers {names} are margin-dilutive: the unit uplift they generate is below the break-even uplift.",
                           "Tighten deep discounts (>10-20%) to items with proven volume response."))
    # churn
    first = ctx.dim_sales.groupby("customer_id")["order_date"].min()
    r = A.rfm(ctx.cust_hist, first, f.end)
    ci = A.churn_indicators(r, ctx.cust_hist, f)
    if len(ci):
        hi = ci[ci["risk_level"] == "High"]
        if len(hi):
            issues.append((float(hi["monetary"].sum()) * 0.05, f"{len(hi)} customers show multiple churn warning signs ({money(hi['monetary'].sum())} of trailing-12-month revenue).",
                           "Launch a win-back programme for high-value at-risk customers."))
    issues.sort(key=lambda x: -x[0])
    for _, fnd, rec in issues[:5]:
        a.findings.append(fnd); a.recommendations.append(rec)
    if ctx.forecast and "forecast" in ctx.forecast:
        fc = ctx.forecast
        a.findings.append(f"Model estimate for the next 30 days: {money(fc['total'])} (back-tested range {money(fc['total_low'])} - {money(fc['total_high'])}); the last 30 days were {money(fc['last_30_actual'])}.")
    if not a.recommendations:
        a.recommendations.append("No material issues detected in the selected scope; keep monitoring KPIs weekly.")
    a.reasons = ["Priorities are ranked by estimated dollar exposure using simple rules; the ranking is a starting point for discussion, not a forecast of savings."]
    a.caveats.append("Dollar exposures are rough, rule-based estimates and are not guaranteed gains.")
    a.facts += [lost, k["revenue"]]
    _note_scope(a, ctx)
    return a


# --------------------------------------------------------------------------------------
# extra intents
# --------------------------------------------------------------------------------------
def _marketing(ctx: Context) -> Answer:
    f = ctx.f
    cp = A.campaign_performance(ctx.fact, f, ctx.dims["campaigns"], ctx.dims["customers"], ctx.dims["regions"], ctx.cdaily)
    a = Answer("marketing", "Marketing performance")
    if cp.empty:
        a.findings.append("No campaign spend falls inside the selected scope.")
        _note_scope(a, ctx)
        return a
    ch = A.channel_performance(cp); tot = A.marketing_totals(cp, ctx.sales)
    a.findings.append(f"Spend {money(tot['spend'])} (synthetic ledger) drove {money(tot['attributed_revenue'])} of attributed revenue (ROAS {tot['roas']:.2f}x, CAC {money(tot['cac'], 0)} per new customer).")
    b = ch.sort_values("profit_roi", ascending=False).iloc[0]; w = ch.sort_values("profit_roi").iloc[0]
    a.findings.append(f"Best channel on profit ROI: {b['channel']} ({pct(b['profit_roi'], 0)}; ROAS {b['roas']:.1f}x). Weakest: {w['channel']} ({pct(w['profit_roi'], 0)}).")
    a.evidence.append(("Channel comparison", ch[["channel", "spend", "revenue", "roas", "cac", "profit_roi", "new_customers"]]))
    a.reasons = ["Attribution here is rule-based (campaign tagged on the order); it ignores assisted conversions.", "Conversion rate, CTR and CPC use SIMULATED impressions/clicks."]
    a.recommendations = [f"Test shifting budget from {w['channel']} toward {b['channel']}, with a holdout to confirm incrementality."]
    a.caveats.append("Impressions and clicks are simulated; spend is from the synthetic ledger.")
    _note_scope(a, ctx)
    a.facts += [tot["spend"], tot["roas"], tot["cac"]]
    return a


def _region(ctx: Context) -> Answer:
    rs = A.region_summary(ctx.sales); ss = A.state_summary(ctx.sales)
    a = Answer("region", f"{rs.iloc[0]['region']} is the largest region")
    a.findings.append(f"{rs.iloc[0]['region']} contributes {money(rs.iloc[0]['revenue'])} ({pct(rs.iloc[0]['share'])}). Top state: {ss.iloc[0]['state_name']} ({money(ss.iloc[0]['revenue'])}).")
    a.evidence += [("Revenue by region", rs[["region", "revenue", "profit", "orders", "aov", "share"]]), ("Top 10 states", ss.head(10)[["state_name", "revenue", "orders", "aov"]])]
    a.reasons = ["Revenue by state broadly follows the customer base (synthetic population weights)."]
    a.recommendations = ["Review regional fulfilment lead times and promotional coverage for the weaker regions."]
    _note_scope(a, ctx)
    a.facts += [rs.iloc[0]["revenue"]]
    return a


def _forecast(ctx: Context) -> Answer:
    a = Answer("forecast", "30-day revenue outlook")
    fc = ctx.forecast
    if not fc or "forecast" not in fc:
        a.findings.append((fc or {}).get("error", "A forecast is not available for this scope. Open Predictive Analytics to build it."))
        _note_scope(a, ctx)
        return a
    a.findings.append(f"Model estimate for the next {fc['horizon']} days: {money(fc['total'])} (rolling back-test range {money(fc['total_low'])} - {money(fc['total_high'])}). Last {fc['horizon']} days actual: {money(fc['last_30_actual'])}.")
    m = fc["metrics"].iloc[0]
    a.findings.append(f"Best model: {fc['best']} - average back-test WAPE {pct(m['wape'])}, i.e. daily errors average about that share of daily revenue; {pct(fc['skill_vs_naive'])} better than a naive baseline.")
    a.evidence.append(("Back-test comparison", fc["metrics"]))
    a.recommendations = ["Use the forecast as a planning input with its range, not as a target or a guarantee."]
    a.caveats += ["Forecasts assume past patterns continue; promotions, stock-outs and external events are not modelled."]
    _note_scope(a, ctx)
    a.facts += [fc["total"], fc["total_low"], fc["total_high"], fc["last_30_actual"]]
    return a


def _inventory(ctx: Context) -> Answer:
    f = ctx.f
    inv = A.inventory_performance(ctx.dims["inventory"], ctx.products_full, ctx.dims["categories"], completed(apply_filters(ctx.fact, f, dims=False)), f)
    if f.categories:
        inv = inv[inv["category"].isin(f.categories)]
    a = Answer("inventory", "Inventory risk")
    vc = inv["status"].value_counts()
    a.findings.append("Status mix: " + ", ".join(f"{k} {v}" for k, v in vc.items()) + ".")
    risk = inv[inv["status"].isin(["Out of stock", "Stock-out risk", "Reorder now"])].sort_values("days_cover")
    if len(risk):
        a.evidence.append(("Products to replenish", risk.head(10)[["product_name", "category", "stock_on_hand", "daily_demand", "days_cover", "lead_time_days", "status"]]))
        cat = risk.groupby("category").size().sort_values(ascending=False)
        a.findings.append(f"Most at-risk category: {cat.index[0]} ({cat.iloc[0]} products).")
    a.recommendations = ["Reorder the listed products now; for items with cover below lead time a stock-out before the next delivery is likely at current demand."]
    a.caveats.append("Inventory is a single synthetic snapshot; cover uses the last 90 days of demand.")
    _note_scope(a, ctx)
    return a


def _products(ctx: Context) -> Answer:
    ps = A.product_summary(ctx.sales, ctx.products_full, ctx.f)
    sold = ps[ps["revenue"] > 0]
    mature = ps[~ps["new_launch"] & (ps["listed_days"] >= 60)]
    a = Answer("products", "Product performance")
    t = sold.sort_values("revenue", ascending=False).head(5)
    a.findings.append("Top sellers by revenue: " + "; ".join(f"{r.product_name} ({money(r.revenue)})" for r in t.itertuples()) + ".")
    lo = mature.sort_values("rev_per_listed_day").head(5)
    a.findings.append("Lowest revenue per listed day among established products: " + "; ".join(f"{r.product_name} ({money(r.revenue)})" for r in lo.itertuples()) + ".")
    a.evidence += [("Top 10 by revenue", sold.sort_values("revenue", ascending=False).head(10)[["product_name", "category", "revenue", "profit", "margin", "units"]]),
                   ("Low performers (established products)", lo[["product_name", "category", "revenue", "units", "margin"]])]
    a.recommendations = ["Review the low performers for pricing, visibility or delisting; newly launched items are excluded from this list."]
    _note_scope(a, ctx)
    return a


def _customers(ctx: Context) -> Answer:
    f = ctx.f
    first = ctx.dim_sales.groupby("customer_id")["order_date"].min()
    r = A.rfm(ctx.cust_hist, first, f.end); seg = A.segment_summary(r)
    a = Answer("customers", "Customer segments (trailing 12 months)")
    ch = seg.sort_values("revenue", ascending=False).iloc[0]
    a.findings.append(f"{ch['segment']} drive the most revenue: {money(ch['revenue'])} from {num(ch['customers'])} customers ({pct(ch['revenue_share'], 0)} of revenue).")
    a.evidence.append(("RFM segments", seg[["segment", "customers", "revenue", "customer_share", "revenue_share", "avg_recency", "avg_frequency"]]))
    a.recommendations = ["Protect Champions with loyalty perks; nurture New and Promising customers toward a second purchase; win back At-Risk customers."]
    _note_scope(a, ctx)
    return a


def _overview(ctx: Context) -> Answer:
    k = A.kpis(ctx.fact, ctx.f)
    c = k["cur"]
    a = Answer("overview", "Business snapshot")
    a.findings.append(f"Revenue {money(c['revenue'])}, profit {money(c['profit'])} (margin {pct(c['margin'])}), {num(c['orders'])} orders from {num(c['customers'])} customers, AOV {money(c['aov'], 2)}.")
    if k["has_prev"]:
        a.findings.append(f"Versus the previous equal-length period: revenue {pct(k['revenue_growth'], signed=True)}, units {pct(k['sales_growth'], signed=True)}.")
    a.reasons = ["I did not recognise a specific question, so this is a general snapshot. Try one of the suggested questions."]
    a.recommendations = ["Ask about sales changes, top products, at-risk customers, categories, marketing, inventory or the 30-day outlook."]
    _note_scope(a, ctx)
    a.facts += [c["revenue"], c["profit"]]
    return a


# --------------------------------------------------------------------------------------
# Plain-text rendering (used for the UI, reports and tests)
# --------------------------------------------------------------------------------------
def to_text(a: Answer) -> str:
    out = [a.title, ""]
    for head, items in (("Key findings", a.findings), ("Possible reasons (hypotheses)", a.reasons), ("Recommendations", a.recommendations), ("Caveats", a.caveats)):
        if items:
            out.append(head)
            out += [f"- {x}" for x in items]
            out.append("")
    return "\n".join(out).strip()
