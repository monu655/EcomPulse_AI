"""Module 1 - Executive Dashboard."""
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
    ui.page_header("Executive Dashboard", f"{f.describe()}")
    sales = ctx.sales
    if sales.empty:
        ui.empty_state()
        return
    k = A.kpis(ctx.fact, f)
    c, d = k["cur"], k["delta"]
    sub = f"vs previous {f.days} days" if k["has_prev"] else "no earlier period available"

    r1 = st.columns(4)
    with r1[0]: ui.kpi_card("Total revenue", money(c["revenue"]), d["revenue"], A.sparkline(sales, "revenue", f), sub, help_text="Completed orders only: qty x price x (1 - discount)")
    with r1[1]: ui.kpi_card("Total orders", num(c["orders"]), d["orders"], A.sparkline(sales, "orders", f), sub)
    with r1[2]: ui.kpi_card("Active customers", num(c["customers"]), d["customers"], A.sparkline(sales, "customers", f), sub, help_text="Customers with at least one completed order in the period")
    with r1[3]: ui.kpi_card("Average order value", money(c["aov"], 2), d["aov"], A.sparkline(sales, "aov", f), sub)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    r2 = st.columns(4)
    with r2[0]: ui.kpi_card("Total profit", money(c["profit"]), d["profit"], A.sparkline(sales, "profit", f), sub, help_text="Revenue minus cost of goods (before marketing)")
    with r2[1]: ui.kpi_card("Profit margin", pct(c["margin"]), d["margin_pts"], A.sparkline(sales, "margin", f), sub, delta_fmt="pts")
    with r2[2]: ui.kpi_card("Revenue growth", pct(d["revenue"], 1, signed=True) if k["has_prev"] else "n/a", d["revenue"], None, f"{money(c['revenue'])} vs {money(k['prev']['revenue'])}" if k["has_prev"] else sub,
                            help_text="% change in revenue vs the previous period of equal length")
    with r2[3]: ui.kpi_card("Sales growth (units)", pct(d["units"], 1, signed=True) if k["has_prev"] else "n/a", d["units"], None, f"{num(c['units'])} vs {num(k['prev']['units'])} units" if k["has_prev"] else sub,
                            help_text="% change in units sold vs the previous period of equal length")
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    dim_sales = ctx.dim_sales   # dimension filters, all dates -> needed for MoM / YoY

    # ---- trend -------------------------------------------------------------------------
    col_t, col_c = st.columns([1.7, 1])
    with col_t:
        h = st.columns([3, 1.2])
        with h[0]: ui.section("Revenue trend", "Revenue and profit over time (completed orders)")
        grain = h[1].selectbox("Grain", list(A.GRAINS), index=2 if f.days > 120 else (1 if f.days > 45 else 0), key="exec_grain", label_visibility="collapsed")
        ts = A.timeseries(sales, grain)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts["period"], y=ts["revenue"], name="Revenue", mode="lines", line=dict(width=2.5, color=ui.colors()[0]), fill="tozeroy",
                                 fillcolor="rgba(37,125,224,.10)" if ui.theme_name() == "light" else "rgba(51,140,237,.14)", hovertemplate="%{y:$,.0f}"))
        fig.add_trace(go.Scatter(x=ts["period"], y=ts["profit"], name="Profit", mode="lines", line=dict(width=2.5, color=ui.colors()[2]), hovertemplate="%{y:$,.0f}"))
        ui.show(fig, "exec_trend", 330, yfmt="$.2s")
    with col_c:
        ui.section("Sales by category", "Revenue and profit margin")
        cs = A.category_summary(sales).sort_values("revenue")
        fig = go.Figure(go.Bar(y=cs["category"], x=cs["revenue"], orientation="h", marker_color=ui.colors()[0], customdata=np.c_[cs["profit"], cs["margin"], cs["share"]],
                               hovertemplate="<b>%{y}</b><br>Revenue %{x:$,.0f}<br>Profit %{customdata[0]:$,.0f}<br>Margin %{customdata[1]:.1%}<br>Share %{customdata[2]:.1%}<extra></extra>",
                               text=[money(v) for v in cs["revenue"]], textposition="outside", textfont=dict(size=10), cliponaxis=False))
        fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, cs["revenue"].max() * 1.22])
        ui.show(fig, "exec_cat", 330, legend=False)

    # ---- monthly / yearly comparisons ----------------------------------------------------
    ui.section("Monthly and yearly comparisons", "Month-over-month and year-over-year performance; partial months/years are marked")
    t1, t2, t3 = st.tabs(["Year-over-year by month", "Monthly table", "Yearly summary"])
    with t1:
        mby = A.month_by_year(dim_sales, f, "revenue")
        if mby.empty:
            ui.empty_state()
        else:
            fig = go.Figure()
            for i, y in enumerate(mby.columns):
                fig.add_trace(go.Scatter(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], y=mby[y], name=str(y), mode="lines+markers",
                                         line=dict(width=2.5, color=ui.colors()[i % 8]), marker=dict(size=6), connectgaps=False, hovertemplate="%{y:$,.0f}"))
            ui.show(fig, "exec_yoy", 320, yfmt="$.2s")
            ui.note("Dimension filters (category / region / customer type) apply; the date filter selects which years are shown. The latest year is incomplete.")
    with t2:
        ms = A.monthly_summary(dim_sales, f)
        if ms.empty:
            ui.empty_state()
        else:
            t = ms.copy()
            t["month"] = t["month"].dt.strftime("%b %Y") + np.where(t["partial"], " *", "")
            ui.df_show(t[["month", "revenue", "profit", "margin", "orders", "customers", "aov", "mom", "yoy"]].iloc[::-1],
                       {"revenue": "usd", "profit": "usd", "margin": "pct", "orders": "int", "customers": "int", "aov": "usd2", "mom": "pct", "yoy": "pct"}, height=330)
            ui.note("* partial month inside the selected range - growth figures for these rows are not like-for-like.")
    with t3:
        ys = A.yearly_summary(dim_sales, f)
        if ys.empty:
            ui.empty_state()
        else:
            cc = st.columns([1.2, 1])
            with cc[0]:
                fig = go.Figure(go.Bar(x=ys["label"], y=ys["revenue"], marker_color=ui.colors()[0], text=[money(v) for v in ys["revenue"]], textposition="outside", cliponaxis=False))
                ui.show(fig, "exec_year", 300, legend=False)
            with cc[1]:
                t = ys[["label", "revenue", "profit", "margin", "yoy_like_for_like"]].rename(columns={"label": "year", "yoy_like_for_like": "yoy (same months)"})
                ui.df_show(t, {"revenue": "usd", "profit": "usd", "margin": "pct", "yoy (same months)": "pct"})
                ui.note("Incomplete years are compared with the same months of the prior year (like-for-like).")

    # ---- products / customers ------------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Top-performing products", "Top 10 by revenue")
        ps = A.product_summary(sales, ctx.products_full, f)
        top = ps.sort_values("revenue", ascending=False).head(10).sort_values("revenue")
        fig = go.Figure(go.Bar(y=top["product_name"], x=top["revenue"], orientation="h", marker_color=ui.colors()[0], customdata=np.c_[top["profit"], top["margin"], top["units"]],
                               hovertemplate="<b>%{y}</b><br>Revenue %{x:$,.0f}<br>Profit %{customdata[0]:$,.0f}<br>Margin %{customdata[1]:.1%}<br>Units %{customdata[2]:,.0f}<extra></extra>"))
        ui.show(fig, "exec_prod", 360, legend=False, yfmt=None)
    with c2:
        ui.section("Top customers", "Top 10 by revenue in the period")
        tc = A.top_customers(sales, 10)
        ui.df_show(tc[["customer", "type", "state", "revenue", "profit", "orders", "aov"]], {"revenue": "usd", "profit": "usd", "orders": "int", "aov": "usd2"}, height=360)

    # ---- regional ---------------------------------------------------------------------------
    ui.section("Regional sales analysis", "Revenue by region and state")
    rs, ss = A.region_summary(sales), A.state_summary(sales)
    rc = st.columns([1, 1.6])
    with rc[0]:
        fig = go.Figure(go.Bar(x=rs["region"], y=rs["revenue"], marker_color=ui.colors()[0], customdata=np.c_[rs["share"], rs["aov"], rs["margin"]],
                               hovertemplate="<b>%{x}</b><br>Revenue %{y:$,.0f}<br>Share %{customdata[0]:.1%}<br>AOV %{customdata[1]:$,.2f}<br>Margin %{customdata[2]:.1%}<extra></extra>"))
        ui.show(fig, "exec_region", 320, legend=False, yfmt="$.2s")
    with rc[1]:
        top_s = ss.head(15).sort_values("revenue", ascending=False)
        fig = go.Figure(go.Bar(x=top_s["state_name"], y=top_s["revenue"], marker_color=ui.colors()[0],
                               hovertemplate="<b>%{x}</b><br>Revenue %{y:$,.0f}<extra></extra>"))
        ui.show(fig, "exec_state", 320, legend=False, yfmt="$.2s")
        ui.note("Top 15 states by revenue. Orders are assigned to their ship-to state.")

    # ---- P&L ---------------------------------------------------------------------------------
    ui.section("Profit and loss analysis", "From gross sales to contribution profit after allocated marketing spend (synthetic spend ledger)")
    pm = A.monthly_pnl(ctx.fact, f, ctx.cdaily)
    ps_ = A.pnl_summary(pm)
    if ps_:
        pc = st.columns([1, 1.3])
        with pc[0]:
            steps = [("Gross sales", ps_["gross_sales"], "absolute"), ("Discounts", -ps_["discounts"], "relative"), ("Net revenue", ps_["revenue"], "total"),
                     ("Cost of goods", -ps_["cogs"], "relative"), ("Gross profit", ps_["gross_profit"], "total"), ("Marketing", -ps_["marketing"], "relative"),
                     ("Contribution", ps_["contribution"], "total")]
            fig = go.Figure(go.Waterfall(x=[s[0] for s in steps], y=[s[1] for s in steps], measure=[s[2] for s in steps],
                                         increasing=dict(marker=dict(color=ui.colors()[0])), decreasing=dict(marker=dict(color=ui.colors()[7])), totals=dict(marker=dict(color=ui.colors()[2])),
                                         connector=dict(line=dict(color=ui.theme()["border"])), text=[money(s[1]) for s in steps], textposition="outside", cliponaxis=False,
                                         hovertemplate="%{x}: %{y:$,.0f}<extra></extra>"))
            ui.show(fig, "exec_pnl_wf", 340, legend=False)
        with pc[1]:
            colors = [ui.colors()[2] if v >= 0 else ui.colors()[7] for v in pm["contribution"]]
            fig = go.Figure(go.Bar(x=pm["month"], y=pm["contribution"], marker_color=colors, hovertemplate="%{x|%b %Y}: %{y:$,.0f}<extra>Contribution</extra>"))
            ui.show(fig, "exec_pnl_m", 340, legend=False, yfmt="$.2s")
        ui.insight(f"Gross margin <b>{pct(ps_['gross_margin'])}</b>; after marketing, contribution margin is <b>{pct(ps_['contribution_margin'])}</b>. "
                   f"{'No month' if ps_['loss_months'] == 0 else str(ps_['loss_months']) + ' month(s)'} had negative contribution profit. Overheads other than marketing are not in the data, so this is not net profit.")
        if f.has_dim_filters:
            ui.note("Marketing spend is allocated to the filtered slice in proportion to its share of monthly revenue.")
