"""Module 4 - Product & Sales Analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analytics as A
from .. import ui
from ..core import apply_filters, completed
from ..fmt import money, num, pct

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def render(ctx, version):
    f = ctx.f
    ui.page_header("Product & Sales Analytics", "Best and worst sellers, profitability, discounts, seasonality, inventory and regional demand")
    sales = ctx.sales
    if sales.empty:
        ui.empty_state()
        return
    ps = A.product_summary(sales, ctx.products_full, f)
    t1, t2, t3, t4, t5, t6 = st.tabs(["Best & low performers", "Profitability", "Discount effectiveness", "Seasonality", "Inventory", "Regional demand"])

    # ---------------------------------------------------------------- best / worst
    with t1:
        metric = st.radio("Rank by", ["Revenue", "Profit", "Units"], horizontal=True, key="prod_rank")
        col = {"Revenue": "revenue", "Profit": "profit", "Units": "units"}[metric]
        sold = ps[ps["revenue"] > 0]
        c1, c2 = st.columns(2)
        with c1:
            ui.section(f"Best-selling products by {metric.lower()}", "Top 15")
            top = sold.sort_values(col, ascending=False).head(15).sort_values(col)
            fig = go.Figure(go.Bar(y=top["product_name"], x=top[col], orientation="h", marker_color=ui.colors()[0], customdata=np.c_[top["category"], top["margin"]],
                                   hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>" + metric + " %{x:,.0f}<br>Margin %{customdata[1]:.1%}<extra></extra>"))
            ui.show(fig, "prod_top", 450, legend=False)
        with c2:
            ui.section("Low performers", "Established products (listed 60+ days in the period, not launched in the last 90 days), ranked by revenue per listed day")
            mature = ps[(~ps["new_launch"]) & (ps["listed_days"] >= 60)].sort_values("rev_per_listed_day").head(15)
            ui.df_show(mature[["product_name", "category", "revenue", "units", "margin", "rev_per_listed_day"]], {"revenue": "usd", "units": "int", "margin": "pct", "rev_per_listed_day": "usd2"}, height=450)
        nl = ps[ps["new_launch"]]
        if len(nl):
            with st.expander(f"{len(nl)} new launch(es) excluded from low-performer ranking"):
                ui.df_show(nl[["product_name", "category", "launch_date", "revenue", "units"]], {"revenue": "usd", "units": "int"})
        zero = ps[(ps["revenue"] == 0) & (~ps["new_launch"])]
        if len(zero):
            ui.insight(f"<b>{len(zero)}</b> catalogue product(s) had no sales in this scope: {', '.join(zero['product_name'].head(5))}{'...' if len(zero) > 5 else ''}.")

    # ---------------------------------------------------------------- profitability
    with t2:
        cs = A.category_summary(sales)
        c1, c2 = st.columns(2)
        with c1:
            ui.section("Category revenue", "Sorted by revenue")
            c_ = cs.sort_values("revenue")
            fig = go.Figure(go.Bar(y=c_["category"], x=c_["revenue"], orientation="h", marker_color=ui.colors()[0], hovertemplate="%{y}: %{x:$,.0f}<extra></extra>"))
            ui.show(fig, "prod_cat_rev", 330, legend=False)
        with c2:
            ui.section("Category profit margin", "Profit / revenue")
            c_ = cs.sort_values("margin")
            fig = go.Figure(go.Bar(y=c_["category"], x=c_["margin"], orientation="h", marker_color=ui.colors()[2], text=[pct(v) for v in c_["margin"]], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            fig.update_xaxes(tickformat=".0%", range=[0, float(c_["margin"].max()) * 1.2])
            ui.show(fig, "prod_cat_mg", 330, legend=False)
        ui.section("Product profitability map", "Each dot is a product: revenue vs margin. Dot size = profit. Hover for details.")
        sold = ps[ps["revenue"] > 0]
        fig = go.Figure(go.Scatter(x=sold["revenue"], y=sold["margin"], mode="markers", marker=dict(size=np.clip(np.sqrt(sold["profit"].clip(lower=1)) / 4, 6, 30), color=ui.colors()[0], opacity=.65,
                                                                                                       line=dict(width=1.5, color=ui.theme()["surface"])),
                                   customdata=np.c_[sold["product_name"], sold["category"], sold["profit"]],
                                   hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Revenue %{x:$,.0f}<br>Margin %{y:.1%}<br>Profit %{customdata[2]:$,.0f}<extra></extra>"))
        fig.update_xaxes(title="Revenue", tickformat="$.2s", showgrid=True, gridcolor=ui.theme()["grid"]); fig.update_yaxes(title="Margin", tickformat=".0%")
        ui.show(fig, "prod_map", 380, legend=False)
        c1, c2 = st.columns(2)
        with c1:
            ui.section("Most profitable products")
            ui.df_show(sold.sort_values("profit", ascending=False).head(10)[["product_name", "category", "revenue", "profit", "margin"]], {"revenue": "usd", "profit": "usd", "margin": "pct"}, height=300)
        with c2:
            ui.section("Lowest-margin products (revenue above median)")
            ui.df_show(sold[sold["revenue"] >= sold["revenue"].median()].sort_values("margin").head(10)[["product_name", "category", "revenue", "margin", "discount_rate"]],
                       {"revenue": "usd", "margin": "pct", "discount_rate": "pct"}, height=300)

    # ---------------------------------------------------------------- discounts
    with t3:
        de = A.discount_effectiveness(sales)
        if not de:
            ui.empty_state()
        else:
            b = de["buckets"]
            ui.section("Does discounting pay off?", "Units per order line and profit per line by discount depth; uplift is compared within category x customer-type groups")
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(go.Bar(x=b["bucket"].astype(str), y=b["profit_per_line"], marker_color=ui.colors()[0], hovertemplate="%{x}: %{y:$,.2f} profit per line<extra></extra>"))
                fig.update_yaxes(tickformat="$,.0f", title="Profit per order line")
                ui.show(fig, "disc_ppl", 310, legend=False)
            with c2:
                d2 = b[b["bucket"].astype(str) != "No discount"]
                fig = go.Figure()
                fig.add_trace(go.Bar(x=d2["bucket"].astype(str), y=d2["observed_uplift"], name="Observed unit uplift", marker_color=ui.colors()[0], hovertemplate="%{y:.0%}"))
                fig.add_trace(go.Bar(x=d2["bucket"].astype(str), y=d2["breakeven_uplift"].clip(upper=5), name="Uplift needed to break even", marker_color=ui.colors()[1], hovertemplate="%{y:.0%}"))
                fig.update_layout(barmode="group"); fig.update_yaxes(tickformat=".0%", title="Unit uplift vs full price")
                ui.show(fig, "disc_uplift", 310)
            t = b.copy(); t["bucket"] = t["bucket"].astype(str)
            ui.df_show(t[["bucket", "lines", "units_per_line", "avg_discount", "margin", "observed_uplift", "breakeven_uplift", "verdict"]],
                       {"lines": "int", "units_per_line": "num2", "avg_discount": "pct", "margin": "pct", "observed_uplift": "pct", "breakeven_uplift": "pct"})
            dil = b[b["verdict"] == "Margin-dilutive"]
            if len(dil):
                ui.insight(f"Discount tiers <b>{', '.join(dil['bucket'].astype(str))}</b> lift unit sales by less than the break-even amount, so each discounted line earns less profit than a full-price line would have.")
            else:
                ui.insight("All discount tiers generate enough extra volume to cover the margin given away (within this selection).")
            ui.note("Break-even uplift = pre-discount margin / (pre-discount margin - discount) - 1. Uplift is observational: discounts are not randomly assigned, so treat the comparison as indicative, not causal. Quantity per line, not incremental orders, is measured.")
            with st.expander("Discounting by category"):
                ui.df_show(de["by_category"], {"discounted_share": "pct", "avg_discount": "pct", "margin_discounted": "pct", "margin_full_price": "pct"})

    # ---------------------------------------------------------------- seasonality
    with t4:
        se = A.seasonality(ctx.dim_sales)
        if not se:
            ui.empty_state()
        else:
            ui.note("Seasonality uses all available history (dimension filters apply, the date filter does not) so that yearly patterns can be separated from growth.")
            if "month_index" in se:
                mi = se["month_index"]
                c1, c2 = st.columns(2)
                with c1:
                    ui.section("Monthly seasonal index", "1.0 = an average month after removing the growth trend (ratio to centred 12-month moving average)")
                    fig = go.Figure(go.Bar(x=MONTHS, y=mi.reindex(range(1, 13)).values, marker_color=[ui.colors()[0] if v >= 1 else ui.colors()[1] for v in mi.reindex(range(1, 13)).values],
                                           hovertemplate="%{x}: %{y:.2f}x<extra></extra>"))
                    fig.add_hline(y=1, line_dash="dot", line_color=ui.theme()["text3"])
                    ui.show(fig, "seas_idx", 320, legend=False)
                    pk, lo = mi.idxmax(), mi.idxmin()
                    ui.insight(f"Peak month: <b>{MONTHS[pk - 1]}</b> ({mi[pk]:.2f}x an average month). Quietest: <b>{MONTHS[lo - 1]}</b> ({mi[lo]:.2f}x).")
                with c2:
                    ui.section("Weekday pattern", "Average daily revenue relative to the weekly mean")
                    wd = se["weekday_index"]
                    fig = go.Figure(go.Bar(x=WEEKDAYS, y=wd.values, marker_color=ui.colors()[0], hovertemplate="%{x}: %{y:.2f}x<extra></extra>"))
                    fig.add_hline(y=1, line_dash="dot", line_color=ui.theme()["text3"])
                    ui.show(fig, "seas_wd", 320, legend=False)
                if "category_month_index" in se:
                    ui.section("Seasonality by category", "Blue = above the category's average month, orange = below")
                    cm = se["category_month_index"]
                    fig = go.Figure(go.Heatmap(z=cm.values, x=MONTHS, y=list(cm.index), colorscale=ui.diverging_scale(), zmid=1, zmin=0.3, zmax=2.2, text=np.round(cm.values, 1), texttemplate="%{text}",
                                               hovertemplate="%{y} - %{x}: %{z:.2f}x<extra></extra>", colorbar=dict(thickness=10)))
                    ui.show(fig, "seas_cat", 360, legend=False)
            else:
                ui.insight("Fewer than 24 months of history are available for this selection, so a growth-adjusted seasonal index cannot be computed. The raw year x month view is shown below.")
            heat = se["heatmap"]
            ui.section("Revenue by year and month", "Raw revenue (includes growth); the latest year is incomplete")
            fig = go.Figure(go.Heatmap(z=heat.reindex(columns=range(1, 13)).values, x=MONTHS, y=[str(y) for y in heat.index], colorscale=ui.seq_scale(),
                                       hovertemplate="%{y} %{x}: %{z:$,.0f}<extra></extra>", colorbar=dict(thickness=10, tickformat="$.2s")))
            fig.update_yaxes(autorange="reversed")
            ui.show(fig, "seas_heat", 240, legend=False)

    # ---------------------------------------------------------------- inventory
    with t5:
        inv = A.inventory_performance(ctx.dims["inventory"], ctx.products_full, ctx.dims["categories"], completed(apply_filters(ctx.fact, f, dims=False)), f)
        if f.categories:
            inv = inv[inv["category"].isin(f.categories)]
        snap = ctx.dims["inventory"]["snapshot_date"].max()
        ui.note(f"Stock is a single snapshot as of {snap:%d %b %Y} (synthetic). Cover = stock on hand / average daily demand over the last {min(90, f.days)} days ending {f.end:%d %b %Y}. Region filter does not apply (stock is not held by region).")
        sc = inv["status"].value_counts()
        order = ["Out of stock", "Stock-out risk", "Reorder now", "Healthy", "Overstock", "No recent demand"]
        cols = st.columns(6)
        for col, s_ in zip(cols, order):
            with col: ui.kpi_card(s_, num(int(sc.get(s_, 0))), None, None, None)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.4])
        with c1:
            ui.section("Inventory turnover by category", "Annualised units sold / stock on hand")
            tv = inv.groupby("category").apply(lambda d: (d["daily_demand"].sum() * 365) / max(d["stock_on_hand"].sum(), 1), include_groups=False).sort_values()
            fig = go.Figure(go.Bar(y=tv.index, x=tv.values, orientation="h", marker_color=ui.colors()[0], hovertemplate="%{y}: %{x:.1f}x per year<extra></extra>"))
            ui.show(fig, "inv_turn", 330, legend=False)
        with c2:
            ui.section("Stock cover vs supplier lead time", "Products below the diagonal cannot be replenished before they run out at current demand")
            q = inv[np.isfinite(inv["days_cover"]) & (inv["days_cover"] < 200)]
            fig = go.Figure(go.Scatter(x=q["lead_time_days"], y=q["days_cover"], mode="markers", marker=dict(size=9, color=ui.colors()[0], opacity=.7, line=dict(width=1.5, color=ui.theme()["surface"])),
                                       customdata=np.c_[q["product_name"], q["status"]], hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Lead time %{x}d, cover %{y:.0f}d<extra></extra>"))
            mx = float(max(q["lead_time_days"].max(), 40))
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color=ui.theme()["text3"], width=1), hoverinfo="skip", showlegend=False))
            fig.update_xaxes(title="Supplier lead time (days)", showgrid=True, gridcolor=ui.theme()["grid"]); fig.update_yaxes(title="Days of stock cover")
            ui.show(fig, "inv_scatter", 330, legend=False)
        pick = st.multiselect("Status", order, default=["Out of stock", "Stock-out risk", "Reorder now", "Overstock"], key="inv_status")
        t = inv[inv["status"].isin(pick)].sort_values("days_cover")
        t = t.assign(days_cover=t["days_cover"].replace(np.inf, np.nan))
        ui.df_show(t[["sku", "product_name", "category", "stock_on_hand", "reorder_level", "daily_demand", "days_cover", "lead_time_days", "status", "stock_value_cost"]],
                   {"stock_on_hand": "int", "reorder_level": "int", "daily_demand": "num1", "days_cover": "num1", "lead_time_days": "int", "stock_value_cost": "usd"}, height=360)

    # ---------------------------------------------------------------- regional demand
    with t6:
        rd = A.regional_demand(sales)
        if rd.empty:
            ui.empty_state()
        else:
            share = rd.div(rd.sum(axis=1), axis=0)
            c1, c2 = st.columns([1.5, 1])
            with c1:
                ui.section("Demand mix by region", "Share of each region's units by category")
                fig = go.Figure(go.Heatmap(z=share.values * 100, x=list(share.columns), y=list(share.index), colorscale=ui.seq_scale(), text=np.round(share.values * 100, 0), texttemplate="%{text:.0f}%",
                                           hovertemplate="%{y} / %{x}: %{z:.1f}% of units<extra></extra>", showscale=False))
                fig.update_xaxes(tickangle=-30)
                ui.show(fig, "reg_mix", 340, legend=False)
            with c2:
                ui.section("Units by region")
                tot = rd.sum(axis=1).sort_values()
                fig = go.Figure(go.Bar(y=tot.index, x=tot.values, orientation="h", marker_color=ui.colors()[0], hovertemplate="%{y}: %{x:,.0f} units<extra></extra>"))
                ui.show(fig, "reg_units", 340, legend=False)
            ss = A.state_summary(sales)
            ui.section("State detail")
            ui.df_show(ss[["state_name", "region", "revenue", "profit", "orders", "customers", "aov"]], {"revenue": "usd", "profit": "usd", "orders": "int", "customers": "int", "aov": "usd2"}, height=320)
