"""Module 5 - Marketing Analytics (clear separation of derived vs simulated data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analytics as A
from .. import ui
from ..fmt import money, num, pct


def render(ctx, version):
    f = ctx.f
    ui.page_header("Marketing Analytics", "Spend, attributed revenue, acquisition cost and return on ad spend")
    st.markdown('<span class="ep-badge syn">SYNTHETIC</span><span class="ep-sub">Spend comes from a synthetic ledger. </span>'
                '<span class="ep-badge real">DERIVED FROM ORDERS</span><span class="ep-sub">Orders, revenue, profit, new customers, CAC, ROAS are computed from the (synthetic) transactions. </span>'
                '<span class="ep-badge sim">SIMULATED</span><span class="ep-sub">Impressions, clicks, CTR, CPC and conversion rate are simulated traffic metrics.</span>', unsafe_allow_html=True)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    cp = A.campaign_performance(ctx.fact, f, ctx.dims["campaigns"], ctx.dims["customers"], ctx.dims["regions"], ctx.cdaily)
    if cp.empty:
        ui.empty_state("No marketing spend in this selection", "Campaigns run in specific periods (back-to-school, holiday...). Widen the date range or clear the channel filter.")
        return
    tot = A.marketing_totals(cp, ctx.sales)
    cols = st.columns(6)
    items = [("Marketing spend", money(tot["spend"]), "synthetic ledger"), ("Attributed revenue", money(tot["attributed_revenue"]), f"{pct(tot['attributed_share'], 0)} of all revenue"),
             ("ROAS", f"{tot['roas']:.2f}x", "attributed revenue / spend"), ("CAC", money(tot["cac"], 0), f"{num(tot['new_customers'])} new customers"),
             ("Conversion rate (sim.)", pct(tot["conv_rate_sim"], 2), "orders / simulated clicks"), ("Attributed orders", num(tot["attributed_orders"]), "tagged to a campaign")]
    for col, (lab, val, sub) in zip(cols, items):
        with col:
            ui.kpi_card(lab, val, None, None, sub)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    ch = A.channel_performance(cp)
    t1, t2, t3, t4 = st.tabs(["Channel comparison", "Campaigns", "Spend vs revenue over time", "Data sources"])
    with t1:
        c1, c2, c3 = st.columns(3)
        order = ch.sort_values("roas")
        with c1:
            ui.section("ROAS by channel", "Attributed revenue per $1 of spend")
            fig = go.Figure(go.Bar(y=order["channel"], x=order["roas"], orientation="h", marker_color=ui.colors()[0], text=[f"{v:.1f}x" for v in order["roas"]], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.2f}x<extra></extra>"))
            fig.update_xaxes(range=[0, float(order["roas"].max()) * 1.2])
            ui.show(fig, "mk_roas", 300, legend=False)
        with c2:
            ui.section("CAC by channel", "Spend per newly acquired customer")
            o2 = ch.dropna(subset=["cac"]).sort_values("cac", ascending=False)
            fig = go.Figure(go.Bar(y=o2["channel"], x=o2["cac"], orientation="h", marker_color=ui.colors()[0], text=[money(v) for v in o2["cac"]], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:$,.0f}<extra></extra>"))
            fig.update_xaxes(range=[0, float(o2["cac"].max()) * 1.2]) if len(o2) else None
            ui.show(fig, "mk_cac", 300, legend=False)
        with c3:
            ui.section("Profit ROI by channel", "(Attributed gross profit - spend) / spend")
            o3 = ch.sort_values("profit_roi")
            fig = go.Figure(go.Bar(y=o3["channel"], x=o3["profit_roi"], orientation="h", marker_color=[ui.colors()[2] if v >= 0 else ui.colors()[7] for v in o3["profit_roi"]],
                                   text=[pct(v, 0) for v in o3["profit_roi"]], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
            fig.update_xaxes(tickformat=".0%")
            ui.show(fig, "mk_roi", 300, legend=False)
        ui.df_show(ch[["channel", "campaigns", "spend", "revenue", "profit", "orders", "new_customers", "roas", "cac", "profit_roi", "conv_rate_sim", "ctr_sim"]],
                   {"campaigns": "int", "spend": "usd", "revenue": "usd", "profit": "usd", "orders": "int", "new_customers": "int", "roas": "num2", "cac": "usd", "profit_roi": "pct", "conv_rate_sim": "pct", "ctr_sim": "pct"})
        best, worst = ch.sort_values("profit_roi").iloc[-1], ch.sort_values("profit_roi").iloc[0]
        ui.insight(f"<b>{best['channel']}</b> returns the most profit per ad dollar ({pct(best['profit_roi'], 0)}); <b>{worst['channel']}</b> returns the least ({pct(worst['profit_roi'], 0)}). "
                   "Attribution is last-touch by campaign tag, so channels that assist but do not close are undervalued.")
    with t2:
        ui.section("Campaign comparison", "Spend is the part of each campaign's budget that falls inside the selected dates")
        show = cp.copy()
        show["period"] = show["start_date"].dt.strftime("%d %b %Y") + " - " + show["end_date"].dt.strftime("%d %b %Y")
        ui.df_show(show[["campaign_name", "channel", "period", "spend_alloc", "revenue", "profit", "orders", "new_customers", "roas", "cac", "profit_roi", "conv_rate_sim"]],
                   {"spend_alloc": "usd", "revenue": "usd", "profit": "usd", "orders": "int", "new_customers": "int", "roas": "num2", "cac": "usd", "profit_roi": "pct", "conv_rate_sim": "pct"}, height=330)
        names = list(cp["campaign_name"])
        pick = st.multiselect("Compare campaigns (up to 4)", names, default=names[:3], max_selections=4, key="mk_pick")
        if pick:
            sub = cp[cp["campaign_name"].isin(pick)]
            mets = [("spend_alloc", "Spend", "$,.0f"), ("revenue", "Attributed revenue", "$,.0f"), ("roas", "ROAS", ".2f"), ("cac", "CAC", "$,.0f")]
            cols = st.columns(4)
            for col, (m, lab, fmt_) in zip(cols, mets):
                with col:
                    ui.section(lab)
                    fig = go.Figure(go.Bar(x=sub["campaign_name"].str.replace(" - ", "<br>", regex=False), y=sub[m], marker_color=ui.colors()[0], hovertemplate="%{y:" + fmt_ + "}<extra></extra>"))
                    ui.show(fig, f"mk_cmp_{m}", 270, legend=False, yfmt=fmt_)
    with t3:
        d = ctx.cdaily[(ctx.cdaily["date"] >= f.start) & (ctx.cdaily["date"] <= f.end)]
        if f.channels:
            d = d[d["channel"].isin(f.channels)]
        sp = d.groupby(d["date"].dt.to_period("M").dt.to_timestamp())["spend"].sum().rename("spend")
        sl = ctx.sales[ctx.sales["campaign_id"].notna()]
        rv = sl.groupby("month")["revenue"].sum().rename("revenue")
        mm = pd.concat([sp, rv], axis=1).fillna(0).reset_index().rename(columns={"index": "month"})
        mm.columns = ["month", "spend", "revenue"]
        c1, c2 = st.columns(2)
        with c1:
            ui.section("Marketing spend by month", "Synthetic ledger, prorated by day")
            fig = go.Figure(go.Bar(x=mm["month"], y=mm["spend"], marker_color=ui.colors()[1], hovertemplate="%{x|%b %Y}: %{y:$,.0f}<extra></extra>"))
            ui.show(fig, "mk_spend_m", 300, legend=False, yfmt="$.2s")
        with c2:
            ui.section("Campaign-attributed revenue by month", "Derived from orders tagged to a campaign")
            fig = go.Figure(go.Bar(x=mm["month"], y=mm["revenue"], marker_color=ui.colors()[0], hovertemplate="%{x|%b %Y}: %{y:$,.0f}<extra></extra>"))
            ui.show(fig, "mk_rev_m", 300, legend=False, yfmt="$.2s")
        ui.note("Two charts on purpose: spend and revenue sit on very different scales, so they are not combined on one axis. Orders without a campaign tag are 'Organic / Direct'.")
        by_ch = ctx.sales.groupby("channel")["revenue"].sum().sort_values()
        ui.section("All revenue by acquisition channel", "Includes Organic / Direct (orders with no campaign tag)")
        fig = go.Figure(go.Bar(y=by_ch.index, x=by_ch.values, orientation="h", marker_color=ui.colors()[0], hovertemplate="%{y}: %{x:$,.0f}<extra></extra>"))
        ui.show(fig, "mk_by_ch", 300, legend=False)
    with t4:
        rows = [("Spend", "Synthetic", "Generated budget ledger (`campaigns.spend`)"),
                ("Attributed orders / revenue / profit", "Derived from synthetic orders", "Orders carry a `campaign_id` (campaign active on order date, or the customer's acquisition campaign for first orders)"),
                ("New customers, CAC", "Derived from synthetic customers", "Customers whose `acquisition_campaign_id` is the campaign and who signed up in the window; CAC = spend / new customers"),
                ("ROAS, profit ROI", "Derived", "ROAS = attributed revenue / spend. Profit ROI = (attributed gross profit - spend) / spend"),
                ("Impressions, clicks, CTR, CPC, conversion rate", "SIMULATED", "Generated from channel-typical rates; not observed. Conversion rate = attributed orders / simulated clicks")]
        ui.df_show(pd.DataFrame(rows, columns=["Metric", "Origin", "How it is produced"]))
        st.markdown("**Attribution caveat.** Attribution is rule-based (one campaign per order). It cannot measure incrementality - customers might have bought anyway. "
                    "To test true lift you need a holdout experiment.")
        if f.has_dim_filters:
            st.markdown("**Filtered view.** With category / region / customer-type filters on, spend, clicks and impressions are allocated to the slice in proportion to its share of each campaign's attributed revenue.")
