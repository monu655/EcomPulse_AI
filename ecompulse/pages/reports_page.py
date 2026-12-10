"""Module 8 - Automated reporting."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from .. import analytics as A
from .. import reports as R
from .. import state, ui
from ..config import EXPORT_DIR
from ..core import apply_filters, completed
from ..fmt import money, num, pct


def _monthly_summary_view(ctx):
    dim = ctx.dim_sales
    ms = A.monthly_summary(dim, ctx.f)
    if ms.empty:
        ui.empty_state(); return
    ui.section("Monthly performance summary", "Pick a month for a one-page summary")
    labels = [f"{m:%B %Y}" + (" (partial)" if p else "") for m, p in zip(ms["month"], ms["partial"])]
    i = st.selectbox("Month", range(len(ms)), index=len(ms) - 1, format_func=lambda k: labels[k], key="rep_month")
    row = ms.iloc[i]
    m0 = row["month"]
    cols = st.columns(4)
    with cols[0]: ui.kpi_card("Revenue", money(row["revenue"]), row["mom"] if np.isfinite(row["mom"]) else None, None, "vs previous month")
    with cols[1]: ui.kpi_card("Profit", money(row["profit"]), None, None, f"margin {pct(row['margin'])}")
    with cols[2]: ui.kpi_card("Orders", num(row["orders"]), None, None, f"AOV {money(row['aov'], 2)}")
    with cols[3]: ui.kpi_card("YoY revenue", pct(row["yoy"], 1, signed=True) if np.isfinite(row["yoy"]) else "n/a", row["yoy"] if np.isfinite(row["yoy"]) else None, None, "vs same month last year")
    mdf = dim[dim["month"] == m0]
    cs = A.category_summary(mdf)
    ps = A.product_summary(mdf, ctx.products_full, ctx.f.with_dates(m0, m0 + pd.offsets.MonthEnd(0)))
    if len(cs):
        top_c = cs.iloc[0]; top_p = ps.sort_values("revenue", ascending=False).iloc[0]
        rg = A.region_summary(mdf).iloc[0]
        ui.insight(f"Top category <b>{top_c['category']}</b> ({money(top_c['revenue'])}, {pct(top_c['share'], 0)}); top product <b>{top_p['product_name']}</b> ({money(top_p['revenue'])}); top region <b>{rg['region']}</b> ({money(rg['revenue'])}).")
        ui.df_show(cs[["category", "revenue", "profit", "margin", "units", "share"]], {"revenue": "usd", "profit": "usd", "margin": "pct", "units": "int", "share": "pct"})


def render(ctx, version):
    f = ctx.f
    ui.page_header("Reports & Exports", "Excel workbook, PDF business report, cleaned CSV datasets, chart images and Power BI-ready tables - all built from your current filters")
    if ctx.sales.empty:
        ui.empty_state()
        return
    t1, t2 = st.tabs(["Generate & download", "Monthly summary"])
    with t2:
        _monthly_summary_view(ctx)
    with t1:
        st.markdown(f"**Scope:** {f.describe()}")
        c1, c2 = st.columns(2)
        incl_fc = c1.checkbox("Include 30-day sales forecast", value=True, key="rep_fc")
        ai = st.session_state.get("latest_answer_text")
        incl_ai = c2.checkbox("Include the latest AI Assistant answer", value=bool(ai), disabled=not ai, key="rep_ai", help="Ask a question on the AI Assistant page first." if not ai else None)
        if st.button("Build reports", type="primary", key="rep_build"):
            try:
                with st.spinner("Computing report data..."):
                    fc = state.cached_forecast(version, f.key()) if incl_fc else None
                    b = R.build_bundle(ctx.fact, ctx.dims, f, fc, ai if incl_ai else None)
                with st.spinner("Rendering Excel, PDF, CSV and chart files..."):
                    out = dict(
                        xlsx=R.build_excel(b), pdf=R.build_pdf(b), csv=R.csv_bundle(b, ctx.fact), charts=R.charts_zip(b), lines=R.order_lines_csv(ctx.fact, f),
                    )
                    pdir = Path(EXPORT_DIR) / "powerbi"
                    files = R.export_powerbi(ctx.fact, ctx.dims, pdir)
                    zb = io.BytesIO()
                    with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as z:
                        for p in files:
                            z.write(p, p.name)
                    out["pbi"] = zb.getvalue()
                st.session_state["report_files"] = dict(out=out, scope=f.describe(), when=pd.Timestamp.now())
            except Exception as e:
                st.error(f"Report generation failed: {e}")
                with st.expander("Technical details"):
                    import traceback
                    st.code(traceback.format_exc())
        rf = st.session_state.get("report_files")
        if rf:
            if rf["scope"] != f.describe():
                st.warning("Filters changed since these files were built. Click **Build reports** to refresh them.")
            st.caption(f"Built {rf['when']:%d %b %Y %H:%M} for: {rf['scope']}")
            o = rf["out"]
            stamp = rf["when"].strftime("%Y%m%d")
            cols = st.columns(3)
            with cols[0]:
                st.markdown("**Excel workbook**"); ui.note("16 formatted sheets: summary, monthly, P&L, categories, products, customers, RFM, regions, marketing, inventory, data quality, forecast.")
                st.download_button("Download Excel (.xlsx)", o["xlsx"], f"EcomPulse_Report_{stamp}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_x")
                st.markdown("**Cleaned order lines (CSV)**"); ui.note("Filtered, cleaned, one row per order line.")
                st.download_button("Download order lines (.csv)", o["lines"], f"EcomPulse_order_lines_{stamp}.csv", "text/csv", key="dl_l")
            with cols[1]:
                st.markdown("**PDF business report**"); ui.note("KPIs, charts, findings, categories, products, customers, marketing, outlook.")
                st.download_button("Download PDF (.pdf)", o["pdf"], f"EcomPulse_Report_{stamp}.pdf", "application/pdf", key="dl_p")
                st.markdown("**CSV dataset bundle (zip)**"); ui.note("Clean order lines plus monthly, category, product, region, segment, channel, campaign and inventory tables.")
                st.download_button("Download CSV bundle (.zip)", o["csv"], f"EcomPulse_CSVs_{stamp}.zip", "application/zip", key="dl_c")
            with cols[2]:
                st.markdown("**Chart images (PNG)**"); ui.note("Revenue trend, category revenue, RFM segments, forecast.")
                st.download_button("Download charts (.zip)", o["charts"], f"EcomPulse_Charts_{stamp}.zip", "application/zip", key="dl_g")
                st.markdown("**Power BI dataset**"); ui.note("Star schema CSVs + DAX measures + relationship guide (full data, not filtered).")
                st.download_button("Download Power BI pack (.zip)", o["pbi"], f"EcomPulse_PowerBI_{stamp}.zip", "application/zip", key="dl_b")
            st.caption("Individual interactive charts can also be saved as PNG from the camera icon on each chart's toolbar.")
        else:
            ui.empty_state("No reports built yet", "Click Build reports to create the Excel, PDF, CSV, chart and Power BI files for the current filters.")
