"""Module 7 - Predictive Analytics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analytics as A
from .. import ml, state, ui
from ..fmt import money, num, pct

LIMITS = """
- Forecasts extrapolate patterns in past data. They cannot anticipate promotions, price changes, stock-outs, competitors or macro events.
- The shown range comes from how wrong the same model was in earlier back-tests (10th-90th percentile of actual/forecast); real errors can fall outside it.
- Only about three years of synthetic history exist, so yearly seasonality is learned from 2-3 cycles.
- Accuracy is measured with rolling-origin back-tests (the model is always scored on dates after its training data), never with random splits.
- Treat every number as an estimate to support planning, not as a guaranteed result.
"""


def render(ctx, version):
    f = ctx.f
    ui.page_header("Predictive Analytics", "30-day sales forecast, product demand, churn risk and revenue trend - with back-tested accuracy")
    st.info("Forecasts are estimates, not guarantees. They use the full history up to the selected end date (dimension filters apply; the start date does not).", icon="ℹ️")
    if ctx.sales.empty and ctx.dim_sales.empty:
        ui.empty_state()
        return
    t1, t2, t3, t4 = st.tabs(["Sales forecast (30 days)", "Product demand", "Churn risk", "Revenue trend"])

    with t1:
        res = state.cached_forecast(version, f.key())
        if "error" in res:
            st.warning(res["error"]); st.caption("Try clearing filters or choosing a later end date.")
        else:
            m = res["metrics"].iloc[0]
            cols = st.columns(4)
            with cols[0]: ui.kpi_card("Estimated next 30 days", money(res["total"]), None, None, f"likely range {money(res['total_low'])} - {money(res['total_high'])}")
            with cols[1]: ui.kpi_card("Last 30 days (actual)", money(res["last_30_actual"]), res["total"] / res["last_30_actual"] - 1 if res["last_30_actual"] else None, None, "estimate vs last 30 days")
            with cols[2]: ui.kpi_card("Back-test WAPE", pct(m["wape"]), None, None, f"daily error as share of revenue ({res['folds']} folds)")
            with cols[3]: ui.kpi_card("Skill vs naive baseline", pct(res["skill_vs_naive"], 0), None, None, "error reduction vs 'repeat last 4 weeks'")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            ui.section("Recent revenue and 30-day estimate", f"Model: {res['best']}. Lines show 7-day averages; the shaded band is the back-tested range.")
            h = res["history"].iloc[-120:]; p = res["forecast"]
            sm = ml.smooth_forecast(res)
            hs = h.rolling(7).mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sm["date"], y=sm["high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=sm["date"], y=sm["low"], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(37,125,224,.16)" if ui.theme_name() == "light" else "rgba(51,140,237,.22)", name="Back-tested range", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=h.index, y=hs, mode="lines", name="Actual (7-day avg)", line=dict(width=2.5, color=ui.theme()["text3"]), hovertemplate="%{y:$,.0f}"))
            fig.add_trace(go.Scatter(x=sm["date"], y=sm["avg"], mode="lines", name="Forecast (7-day avg)", line=dict(width=2.5, color=ui.colors()[0], dash="dot"), hovertemplate="%{y:$,.0f}"))
            ui.show(fig, "pred_fc", 340, yfmt="$.2s")
            c1, c2 = st.columns([1.1, 1])
            with c1:
                ui.section("Model comparison (rolling-origin back-test)", "Lower WAPE is better. The best model is chosen automatically.")
                mt = res["metrics"].copy()
                ui.df_show(mt[["model", "wape", "mae", "rmse", "bias", "worst_fold_total_err"]], {"wape": "pct", "mae": "usd", "rmse": "usd", "bias": "pct", "worst_fold_total_err": "pct"})
                ui.note("WAPE = sum|error| / sum(actual). MAE/RMSE are daily dollars. Bias > 0 means over-forecasting. 'Worst fold total err' = largest error in a 30-day total.")
            with c2:
                ui.section("How the best model did in past folds", "Actual vs predicted daily revenue (7-day averages)")
                bt = res["backtest"].sort_values("date")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=bt["date"], y=bt["actual"].rolling(7, min_periods=1).mean(), name="Actual", mode="lines", line=dict(width=2, color=ui.theme()["text3"])))
                fig.add_trace(go.Scatter(x=bt["date"], y=bt["pred"].rolling(7, min_periods=1).mean(), name="Predicted", mode="lines", line=dict(width=2, color=ui.colors()[0])))
                ui.show(fig, "pred_bt", 260, yfmt="$.2s")
            with st.expander("Forecast table (daily)"):
                ui.df_show(p, {"forecast": "usd", "low": "usd", "high": "usd"}, height=300)
            if res["skill_vs_naive"] < 0.03:
                ui.insight("The model barely beats the naive baseline, so treat its output with extra caution.")

    with t2:
        dm = state.cached_demand(version, f.key())
        if "error" in dm:
            st.warning(dm["error"])
        else:
            tb = dm["table"]
            mt = dm["metrics"]
            cols = st.columns(3)
            with cols[0]: ui.kpi_card("Back-test WAPE (4-week totals)", pct(mt.iloc[0]["wape"] if dm["best"].startswith("Seasonal") else mt.iloc[1]["wape"]), None, None, f"{dm['best']}; {int(mt.iloc[0]['backtest_cases'])} product-periods")
            with cols[1]: ui.kpi_card("Naive baseline WAPE", pct(mt.iloc[1]["wape"]), None, None, "mean of last 8 weeks")
            with cols[2]: ui.kpi_card("Products needing attention", num(int(tb["action"].ne("Sufficient").sum())), None, None, f"of top {len(tb)} by forecast demand")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            ui.section("30-day demand forecast vs stock", "Top products by forecast units; range = 10th-90th percentile of back-test errors")
            show = tb.sort_values("forecast_30d").tail(15)
            fig = go.Figure()
            fig.add_trace(go.Bar(y=show["product"], x=show["forecast_30d"], orientation="h", name="Forecast units (30d)", marker_color=ui.colors()[0],
                                 error_x=dict(type="data", symmetric=False, array=(show["high"] - show["forecast_30d"]).values, arrayminus=(show["forecast_30d"] - show["low"]).values,
                                              color=ui.theme()["text3"], thickness=1.2), hovertemplate="%{y}<br>forecast %{x:,.0f} units<extra></extra>"))
            fig.add_trace(go.Bar(y=show["product"], x=show["stock_on_hand"], orientation="h", name="Stock on hand", marker_color=ui.colors()[1], hovertemplate="stock %{x:,.0f}<extra></extra>"))
            fig.update_layout(barmode="group")
            ui.show(fig, "pred_dem", 520)
            ui.df_show(tb[["product", "category", "units_last_30d", "forecast_30d", "low", "high", "stock_on_hand", "days_cover", "lead_time_days", "action"]],
                       {"units_last_30d": "int", "forecast_30d": "int", "low": "int", "high": "int", "stock_on_hand": "int", "days_cover": "num1", "lead_time_days": "int"}, height=380)
            ui.note("Weekly units, seasonal index (from the product's category) x recent level, vs a naive average. Products with fewer than 26 weeks of history are skipped. Region filter does not affect stock.")

    with t3:
        res = state.cached_churn(version)
        if "error" in res:
            st.warning(res["error"])
        else:
            sc = res["scores"]
            if f.customer_types:
                sc = sc[sc["type"].isin(f.customer_types)]
            tiers = sc["risk_tier"].value_counts()
            m = res["metrics"].iloc[0]
            cols = st.columns(4)
            with cols[0]: ui.kpi_card("High-risk customers", num(int(tiers.get("High", 0))), None, None, "churn probability > 65%")
            with cols[1]: ui.kpi_card("Medium risk", num(int(tiers.get("Medium", 0))), None, None, "35% - 65%")
            with cols[2]: ui.kpi_card("Expected revenue at risk", money(sc["expected_revenue_at_risk"].sum()), None, None, f"next {res['horizon']} days, probability-weighted")
            with cols[3]: ui.kpi_card("Hold-out ROC-AUC", f"{m['roc_auc']:.3f}", None, None, f"recency-only baseline {res['metrics'].iloc[2]['roc_auc']:.3f}")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                ui.section("Risk tier distribution")
                tt = tiers.reindex(["Low", "Medium", "High"]).fillna(0)
                fig = go.Figure(go.Bar(x=tt.index.astype(str), y=tt.values, marker_color=ui.colors()[0], hovertemplate="%{x}: %{y:,} customers<extra></extra>"))
                ui.show(fig, "pred_tier", 280, legend=False)
            with c2:
                ui.section("Churn probability by customer type")
                g = sc.groupby("type")["churn_prob"].mean()
                fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=ui.colors()[0], hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
                ui.show(fig, "pred_type", 280, legend=False, yfmt=".0%")
            ui.note("Full model diagnostics (calibration, feature importance, validation design) are on Customer Analytics > Churn risk. 'Churn' here means no completed purchase in the next 90 days; seasonal customers (e.g. schools) can look at risk in quiet months.")

    with t4:
        ms = A.monthly_summary(ctx.dim_sales, f)
        tr = A.trend_analysis(ms)
        if not tr:
            ui.empty_state("Need at least 6 complete months", "Widen the date range to analyse the revenue trend.")
        else:
            cols = st.columns(4)
            with cols[0]: ui.kpi_card("Average monthly change", money(tr["slope_per_month"]), None, None, f"{pct(tr['pct_per_month'], 1)} of average month")
            with cols[1]: ui.kpi_card("Linear trend fit (R²)", f"{tr['r2']:.2f}", None, None, f"{tr['months']} complete months")
            with cols[2]: ui.kpi_card("Trend p-value", "<0.001" if tr["p_value"] < .001 else f"{tr['p_value']:.3f}", None, None, "H0: slope = 0")
            comp = ms[~ms["partial"]]
            last3 = comp["revenue"].tail(3).sum(); prev3 = comp["revenue"].iloc[-6:-3].sum() if len(comp) >= 6 else np.nan
            with cols[3]: ui.kpi_card("Last 3 months vs prior 3", pct(last3 / prev3 - 1, 1, signed=True) if prev3 and np.isfinite(prev3) else "n/a", None, None, "complete months only")
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=tr["actual"].index, y=tr["actual"].values, name="Monthly revenue", marker_color=ui.colors()[0], opacity=.85, hovertemplate="%{y:$,.0f}"))
            fig.add_trace(go.Scatter(x=tr["fitted"].index, y=tr["fitted"].values, name="Linear trend", mode="lines", line=dict(width=2.5, color=ui.colors()[1]), hovertemplate="%{y:$,.0f}"))
            ui.show(fig, "pred_trend", 340, yfmt="$.2s")
            ui.insight(f"Revenue has changed by about <b>{money(tr['slope_per_month'])} per month</b> on average ({pct(tr['pct_per_month'], 1)} of the average month). "
                       f"A straight line explains {pct(tr['r2'], 0)} of the variation; the rest is mostly seasonality, so the line should not be used alone to project the future.")
    with st.expander("Limitations of these predictions"):
        st.markdown(LIMITS)
