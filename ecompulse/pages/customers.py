"""Module 3 - Customer Analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analytics as A
from .. import state, ui
from ..fmt import money, num, pct

SEG_DEF = {
    "Champions": "Bought very recently AND very often (R>=4, F>=4).",
    "Loyal Customers": "Recent and regular buyers (R>=3, F>=3).",
    "New Customers": "First purchase within the last 60 days and only one order so far.",
    "Promising": "Fairly recent but low frequency - the next purchase decides if they stick.",
    "At-Risk Customers": "Used to buy often (F>=3) but have gone quiet (R<=2).",
    "Hibernating": "Low recency and low frequency - mostly lapsed.",
}


def render(ctx, version):
    f = ctx.f
    ui.page_header("Customer Analytics", "Segmentation, repeat behaviour, retention, cohorts, lifetime value and churn risk")
    if ctx.sales.empty:
        ui.empty_state()
        return
    dim = ctx.dim_sales
    hist = ctx.cust_hist
    first = dim.groupby("customer_id")["order_date"].min()
    r = A.rfm(hist, first, f.end)
    if r.empty:
        ui.empty_state("No customers with purchases in the 12 months before the end date")
        return
    upto = dim[dim["order_date"] <= f.end]

    t_seg, t_rep, t_coh, t_clv, t_churn = st.tabs(["Segments (RFM)", "Repeat & retention", "Cohorts", "Lifetime value", "Churn risk"])

    # ------------------------------------------------------------------ RFM
    with t_seg:
        ui.note(f"RFM is computed on purchases in the 12 months up to {f.end:%d %b %Y} (dimension filters apply). R, F and M are scored 1-5 by percentile rank.")
        seg = A.segment_summary(r)
        cols = st.columns(len(seg))
        for col, row in zip(cols, seg.itertuples()):
            with col:
                ui.kpi_card(str(row.segment), num(row.customers), None, None, f"{pct(row.revenue_share, 0)} of revenue")
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            ui.section("Customers vs revenue by segment", "Share of customers compared with share of revenue")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=seg["segment"].astype(str), y=seg["customer_share"], name="Share of customers", marker_color=ui.colors()[0], hovertemplate="%{y:.1%}"))
            fig.add_trace(go.Bar(x=seg["segment"].astype(str), y=seg["revenue_share"], name="Share of revenue", marker_color=ui.colors()[1], hovertemplate="%{y:.1%}"))
            fig.update_layout(barmode="group")
            ui.show(fig, "cust_seg_share", 330, yfmt=".0%")
        with c2:
            ui.section("Recency x frequency", "Customers per R-score and F-score cell")
            hm = r.pivot_table(index="F", columns="R", values="customer_id", aggfunc="count").reindex(index=range(5, 0, -1), columns=range(1, 6)).fillna(0)
            fig = go.Figure(go.Heatmap(z=hm.values, x=[f"R{c}" for c in hm.columns], y=[f"F{i}" for i in hm.index], colorscale=ui.seq_scale(), text=hm.values.astype(int), texttemplate="%{text}",
                                       hovertemplate="%{y} %{x}: %{z} customers<extra></extra>", showscale=False))
            ui.show(fig, "cust_rfm_heat", 330, legend=False)
            ui.note("Scores use percentile rank, and customers with identical values share a score - so a score level can be empty when many customers tie (e.g. a single order).")
        with st.expander("Segment definitions"):
            for k, v in SEG_DEF.items():
                st.markdown(f"**{k}** - {v}")
        ui.section("Customer list", "Filter by segment; download the table from the toolbar at the table's top right")
        pick = st.multiselect("Segment", list(SEG_DEF), key="cust_seg_pick", placeholder="All segments")
        tbl = r if not pick else r[r["segment"].isin(pick)]
        tbl = tbl.sort_values("monetary", ascending=False)
        ui.df_show(tbl[["customer", "type", "state", "segment", "recency_days", "frequency", "monetary", "R", "F", "M"]].head(500),
                   {"recency_days": "int", "frequency": "int", "monetary": "usd"}, height=360)
        ui.note(f"Showing the top {min(500, len(tbl))} of {len(tbl):,} customers by revenue.")

    # ------------------------------------------------------------------ repeat & retention
    with t_rep:
        rp = A.repeat_purchase(ctx.sales, upto, f)
        if not rp:
            ui.empty_state()
        else:
            ps, pe = f.prev_window()
            prev_c = set(dim[(dim["order_date"] >= ps) & (dim["order_date"] <= pe)]["customer_id"]) if ctx.has_prev else set()
            cur_c = set(ctx.sales["customer_id"])
            ret_rate = len(prev_c & cur_c) / len(prev_c) if prev_c else float("nan")
            cols = st.columns(5)
            with cols[0]: ui.kpi_card("Repeat rate (in period)", pct(rp["repeat_rate"]), None, None, f"{num(rp['repeat_customers'])} of {num(rp['customers'])} customers bought 2+ times")
            with cols[1]: ui.kpi_card("Retention vs previous period", pct(ret_rate) if np.isfinite(ret_rate) else "n/a", None, None, "previous-period customers who bought again now")
            with cols[2]: ui.kpi_card("Orders per customer", f"{rp['orders_per_customer']:.2f}", None, None, "in the selected period")
            with cols[3]: ui.kpi_card("90-day repeat rate", pct(rp["repeat_rate_90d"]) if np.isfinite(rp["repeat_rate_90d"]) else "n/a", None, None,
                                      f"first-time buyers with a 2nd order in 90 days (n={num(rp['repeat_rate_90d_n'])})")
            with cols[4]: ui.kpi_card("Median days to 2nd order", num(rp["median_days_to_second_order"]) if np.isfinite(rp["median_days_to_second_order"]) else "n/a", None, None, "among customers who reordered")
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                ui.section("Orders per customer", "Distribution of order counts in the period (8 = 8 or more)")
                dist = rp["distribution"]
                fig = go.Figure(go.Bar(x=[str(i) if i < 8 else "8+" for i in dist.index], y=dist.values, marker_color=ui.colors()[0], hovertemplate="%{x} orders: %{y:,} customers<extra></extra>"))
                ui.show(fig, "cust_dist", 310, legend=False)
            with c2:
                ui.section("Days between first and second order", "Histogram, capped at 180 days")
                gap = rp["gap_distribution"].dropna()
                gap = gap[gap <= 180]
                fig = go.Figure(go.Histogram(x=gap, nbinsx=36, marker_color=ui.colors()[0], hovertemplate="%{x} days: %{y:,}<extra></extra>"))
                ui.show(fig, "cust_gap", 310, legend=False, xtitle="days")
            ui.insight(f"<b>{pct(rp['revenue_from_repeat'], 0)}</b> of revenue in this period came from customers who ordered more than once.")

    # ------------------------------------------------------------------ cohorts
    with t_coh:
        ret, sizes = A.cohort_retention(upto, f)
        if ret.empty or len(ret) < 2:
            ui.empty_state("Not enough cohorts", "Choose a range of at least 3 months (cohorts are customers' first purchase month within the selected range).")
        else:
            ui.section("Monthly cohort retention", "Share of each cohort that bought again k months after their first purchase. Cells not yet observable are blank.")
            y = [f"{c:%b %Y} (n={int(sizes[c]):,})" for c in ret.index]
            fig = go.Figure(go.Heatmap(z=ret.values * 100, x=[f"M{c}" for c in ret.columns], y=y, colorscale=ui.seq_scale(), zmin=0, zmax=max(40, float(np.nanmax(ret.values[:, 1:]) * 100) if ret.shape[1] > 1 else 100),
                                       hovertemplate="%{y}<br>%{x}: %{z:.1f}% active<extra></extra>", colorbar=dict(title="%", thickness=10)))
            fig.update_yaxes(autorange="reversed")
            ui.show(fig, "cust_cohort", max(320, 26 * len(ret) + 90), legend=False)
            curve = A.retention_curve(ret, sizes)
            if len(curve) > 1:
                ui.section("Average retention curve", "Weighted by cohort size; months with few observed cohorts are noisier")
                fig = go.Figure(go.Scatter(x=[f"M{k}" for k in curve.index], y=curve.values, mode="lines+markers", line=dict(width=2.5, color=ui.colors()[0]), marker=dict(size=7),
                                           hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
                ui.show(fig, "cust_curve", 280, legend=False, yfmt=".0%")
                m1 = curve.get(1, np.nan)
                if np.isfinite(m1):
                    ui.insight(f"On average <b>{pct(m1, 0)}</b> of a cohort buys again in the month after their first purchase. Month-0 is always 100% by definition.")
            ui.note("Cohort = month of a customer's first completed purchase in the data (customers who joined before the data starts are excluded from cohorts).")

    # ------------------------------------------------------------------ CLV
    with t_clv:
        clv = A.clv_estimate(upto, f)
        if not clv:
            ui.empty_state("Not enough customers for a stable CLV estimate", "At least 30 customers with purchases in the 12 months before the end date are needed.")
        else:
            cols = st.columns(4)
            with cols[0]: ui.kpi_card("Estimated CLV (gross profit)", money(clv["clv"], 0), None, None, "per customer, expected future lifetime")
            with cols[1]: ui.kpi_card("Orders per customer / year", f"{clv['orders_per_customer_year']:.2f}", None, None, f"AOV {money(clv['aov'], 2)}")
            with cols[2]: ui.kpi_card("Estimated annual churn", pct(clv["annual_churn"], 0), None, None, "from half-year inactivity")
            with cols[3]: ui.kpi_card("Expected lifetime", f"{clv['lifetime_years']:.1f} yrs", None, None, "1 / churn, capped at 5 years")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            ui.insight(f"<b>CLV = AOV x orders per year x gross margin x expected lifetime</b> = {money(clv['aov'], 2)} x {clv['orders_per_customer_year']:.2f} x {pct(clv['gross_margin'])} x {clv['lifetime_years']:.2f} = <b>{money(clv['clv'], 0)}</b>. "
                       f"For comparison, customers observed so far have generated {money(clv['historical_profit_per_customer'], 0)} of gross profit on average (historical, not future).")
            bt = A.clv_by_type(upto, f)
            if len(bt):
                ui.section("CLV by customer type")
                c1, c2 = st.columns([1, 1.2])
                with c1:
                    fig = go.Figure(go.Bar(x=bt["customer_type"], y=bt["clv"], marker_color=ui.colors()[0], text=[money(v) for v in bt["clv"]], textposition="outside", cliponaxis=False))
                    ui.show(fig, "cust_clv_type", 300, legend=False, yfmt="$.2s")
                with c2:
                    ui.df_show(bt, {"aov": "usd2", "orders_per_customer_year": "num2", "gross_margin": "pct", "annual_churn": "pct", "lifetime_years": "num1", "clv": "usd", "customers_in_sample": "int"})
            ui.note("A simple, transparent estimate - not a predictive model. Churn is annualised from the share of customers active in the first half of the year who did not buy in the second half. Customer acquisition cost is not subtracted.")

    # ------------------------------------------------------------------ churn
    with t_churn:
        ci = A.churn_indicators(r, hist, f)
        ui.section("Rule-based churn indicators", "Transparent flags on the same 12-month window")
        cc = st.columns(4)
        lv = ci["risk_level"].value_counts()
        with cc[0]: ui.kpi_card("High risk (2+ flags)", num(lv.get("High", 0)), None, None, f"{money(ci.loc[ci['risk_level'] == 'High', 'monetary'].sum())} trailing revenue")
        with cc[1]: ui.kpi_card("Medium risk (1 flag)", num(lv.get("Medium", 0)), None, None, f"{money(ci.loc[ci['risk_level'] == 'Medium', 'monetary'].sum())} trailing revenue")
        with cc[2]: ui.kpi_card("Overdue vs own pattern", num(int(ci["flag_overdue"].sum())), None, None, "silent > 2x their usual gap")
        with cc[3]: ui.kpi_card("Revenue falling", num(int(ci["flag_declining"].sum())), None, None, "last 90d < half of prior 90d")
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        hi = ci[ci["risk_level"] == "High"].sort_values("monetary", ascending=False).head(200)
        ui.df_show(hi[["customer", "type", "state", "monetary", "frequency", "recency_days", "median_gap_days", "overdue_ratio", "flags"]],
                   {"monetary": "usd", "frequency": "int", "recency_days": "int", "median_gap_days": "num1", "overdue_ratio": "num1", "flags": "int"}, height=300)
        ui.note("Flags: (1) days since last order > 2x the customer's median gap, (2) 120+ days inactive with 3+ orders, (3) revenue in the last 90 days below half of the prior 90 days.")

        st.divider()
        ui.section("Machine-learning churn model", "Probability of no completed purchase in the next 90 days (trained on all customers; time-based validation)")
        res = state.cached_churn(version)
        if "error" in res:
            st.warning(res["error"])
        else:
            m = res["metrics"]
            prod = m.iloc[0]
            cols = st.columns(4)
            with cols[0]: ui.kpi_card("ROC-AUC (hold-out)", f"{prod['roc_auc']:.3f}", None, None, f"recency-only baseline {m.iloc[2]['roc_auc']:.3f}")
            with cols[1]: ui.kpi_card("PR-AUC", f"{prod['pr_auc']:.3f}", None, None, f"base churn rate {pct(res['base_rate'], 0)}")
            with cols[2]: ui.kpi_card("Precision / recall @0.5", f"{prod['precision']:.2f} / {prod['recall']:.2f}", None, None, f"F1 {prod['f1']:.2f}")
            with cols[3]: ui.kpi_card("Brier score", f"{prod['brier']:.3f}", None, None, "lower is better; calibration below")
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                ui.section("Calibration (hold-out months)", "Predicted vs observed churn by probability decile - points near the diagonal are well calibrated")
                cal = res["calibration"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=ui.theme()["text3"], width=1), name="Perfect", hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["observed"], mode="lines+markers", name="Model", line=dict(width=2.5, color=ui.colors()[0]), marker=dict(size=8),
                                         hovertemplate="predicted %{x:.0%}<br>observed %{y:.0%}<extra></extra>"))
                fig.update_xaxes(tickformat=".0%", title="Predicted probability"); fig.update_yaxes(tickformat=".0%", title="Observed churn rate")
                ui.show(fig, "cust_calib", 320)
            with c2:
                ui.section("What drives the prediction", "Permutation importance: drop in ROC-AUC when a feature is shuffled")
                imp = res["importance"].head(8).sort_values("importance")
                fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=ui.colors()[0], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
                ui.show(fig, "cust_imp", 320, legend=False)
            with st.expander("Model comparison and validation design"):
                ui.df_show(m, {c: "num2" for c in m.columns if c not in ("model",)})
                st.markdown(f"Training rows: **{res['train_rows']:,}** (monthly snapshots up to {res['test_snapshots'][0]} minus a 90-day label gap) · Test rows: **{res['test_rows']:,}** "
                            f"(snapshots {', '.join(res['test_snapshots'])}). The model never sees data from after a snapshot date when building that snapshot's features, and validation uses later months than training. "
                            "The baseline ranks customers by recency alone.")
            sc = res["scores"]
            if f.customer_types:
                sc = sc[sc["type"].isin(f.customer_types)]
            if f.regions:
                rmap = ctx.dims["regions"].set_index("state_code")["region_name"]
                sc = sc[sc["state"].map(rmap).isin(f.regions)]
            ui.section("Highest expected revenue at risk", f"Scored as of {res['snapshot']:%d %b %Y}. Expected revenue at risk = churn probability x trailing-12-month revenue x 90/365.")
            top = sc.sort_values("expected_revenue_at_risk", ascending=False).head(50)
            ui.df_show(top[["customer", "type", "state", "churn_prob", "risk_tier", "recency_days", "frequency", "revenue_12m", "expected_revenue_at_risk"]],
                       {"churn_prob": "pct", "recency_days": "int", "frequency": "int", "revenue_12m": "usd", "expected_revenue_at_risk": "usd"}, height=330)
            ui.note("Probabilities are estimates, not certainties. The model is retrained when the database changes. Category filters do not apply to the ML scores.")
