"""Modules 2 and 10 - data pipeline, data quality, EDA, statistics, database and data loading."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import analytics as A
from .. import db, pipeline, ui
from ..config import DB_PATH, RAW_DIR
from ..fmt import money, num, pct


def _tab_pipeline(ctx, version):
    dims = ctx.dims
    meta = dict(zip(dims["meta"]["key"], dims["meta"]["value"]))
    log = dims["data_quality_log"]
    ui.section("Pipeline", "Collect -> validate -> detect missing values -> remove duplicates -> clean -> transform -> flag outliers -> load")
    steps = ["1 Collect", "2 Validate schema", "3 Missing values", "4 Duplicates", "5 Standardise", "6 Business rules", "7 Referential integrity", "8 Outliers", "9 Load + FK check"]
    st.markdown('<div class="ep-scroll-x" style="display:flex;gap:6px;flex-wrap:wrap">' + "".join(
        f'<div class="ep-card" style="padding:8px 12px;font-size:.8rem;font-weight:600">{s}</div>' for s in steps) + "</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    try:
        import json
        raw, clean = json.loads(meta.get("raw_rows", "{}")), json.loads(meta.get("clean_rows", "{}"))
    except Exception:
        raw, clean = {}, {}
    if raw:
        t = pd.DataFrame({"table": list(raw), "raw rows": list(raw.values()), "clean rows": [clean.get(k, np.nan) for k in raw]})
        t["rows removed"] = t["raw rows"] - t["clean rows"]
        t["removed %"] = t["rows removed"] / t["raw rows"]
        c1, c2 = st.columns([1, 1.2])
        with c1:
            ui.df_show(t, {"raw rows": "int", "clean rows": "int", "rows removed": "int", "removed %": "pct"}, height=330)
        with c2:
            big = t[t["rows removed"] > 0]
            if len(big):
                fig = go.Figure(go.Bar(x=big["table"], y=big["removed %"], marker_color=ui.colors()[1], hovertemplate="%{x}: %{y:.1%} of raw rows removed or quarantined<extra></extra>"))
                ui.show(fig, "dq_removed", 330, legend=False, yfmt=".1%")
    st.caption(f"Source: {meta.get('source', 'n/a')} · last run (UTC): {meta.get('pipeline_run_utc', 'n/a')[:19]}")
    ui.section("Data quality log", "Every issue found, how many rows it affected and what was done about it")
    if log.empty:
        ui.empty_state("No issues were logged", "The loaded data passed all checks.")
    else:
        ui.df_show(log, {"row_count": "int"}, height=400)
    qdir = pipeline.QUARANTINE_DIR
    qfiles = sorted(qdir.glob("*.csv")) if qdir.exists() else []
    if qfiles:
        with st.expander(f"Quarantined rows ({len(qfiles)} file(s) in data/quarantine)"):
            for p in qfiles:
                n = sum(1 for _ in open(p)) - 1
                st.markdown(f"- `{p.name}` - {n:,} rows (rows that could not be repaired safely; kept for review, excluded from analysis)")


def _tab_missing(ctx, version):
    ui.section("Missing values", "Detected in the RAW files before any cleaning (blank, NaN or whitespace-only cells)")
    p = RAW_DIR
    if not (p / "orders.csv").exists():
        st.info("Raw CSV files are not on disk (e.g. a custom upload was loaded). Missing-value profile unavailable; see the data quality log.")
        return
    rows = []
    for t in ["customers", "orders", "order_items", "products", "inventory", "campaigns"]:
        try:
            df = pd.read_csv(p / f"{t}.csv", dtype=str)
        except Exception:
            continue
        blank = df.replace(r"^\s*$", np.nan, regex=True)
        for c in df.columns:
            rows.append(dict(table=t, column=c, missing=int(blank[c].isna().sum()), pct=blank[c].isna().mean()))
    mv = pd.DataFrame(rows)
    has = mv[mv["missing"] > 0].sort_values("pct", ascending=True)
    if has.empty:
        st.success("No missing values in the raw files.")
        return
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = go.Figure(go.Bar(y=has["table"] + "." + has["column"], x=has["pct"], orientation="h", marker_color=ui.colors()[1], hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
        ui.show(fig, "dq_missing", max(240, 34 * len(has) + 60), legend=False, yfmt=None)
    with c2:
        ui.df_show(has.sort_values("pct", ascending=False), {"missing": "int", "pct": "pct"})
    ui.note("Treatment: missing customer state -> 'UNK'; missing ship state -> customer's state; missing discount -> 0 (assumption); missing price -> product-year median price. All counted in the quality log.")


def _tab_eda(ctx, version):
    sales = ctx.sales
    if sales.empty:
        ui.empty_state(); return
    o = A.order_level(sales)
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Order value distribution", "Right-skewed: a few large orders sit far above the typical order")
        log = st.toggle("Log scale (x)", value=True, key="eda_log")
        fig = go.Figure(go.Histogram(x=o["revenue"], nbinsx=60, marker_color=ui.colors()[0], hovertemplate="$%{x:,.0f}: %{y:,} orders<extra></extra>"))
        fig.update_xaxes(type="log" if log else "linear", title="Order value ($)")
        ui.show(fig, "eda_hist", 320, legend=False)
        med, mean = o["revenue"].median(), o["revenue"].mean()
        ui.insight(f"Median order <b>{money(med, 2)}</b> vs mean <b>{money(mean, 2)}</b> - the mean is {mean / med:.1f}x the median, so averages overstate a typical order.")
    with c2:
        ui.section("Order value by customer type", "Distribution (box plot, log scale)")
        ot = sales.groupby("order_id").agg(rev=("revenue", "sum"), t=("customer_type", "first")).reset_index()
        fig = go.Figure()
        for i, (k, g) in enumerate(ot.groupby("t")):
            fig.add_trace(go.Box(y=g["rev"], name=k, marker_color=ui.colors()[i], boxpoints=False, hovertemplate="%{y:$,.0f}"))
        fig.update_yaxes(type="log", title="Order value ($)")
        ui.show(fig, "eda_box", 320, legend=False)
        med = ot.groupby("t")["rev"].median()
        ui.insight("Median order value: " + ", ".join(f"<b>{k}</b> {money(v, 0)}" for k, v in med.items()) + ".")
    c3, c4 = st.columns(2)
    with c3:
        ui.section("Items per order")
        v = o["items"].value_counts().sort_index()
        fig = go.Figure(go.Bar(x=v.index, y=v.values, marker_color=ui.colors()[0], hovertemplate="%{x} items: %{y:,} orders<extra></extra>"))
        ui.show(fig, "eda_items", 280, legend=False)
    with c4:
        ui.section("Discount depth", "Share of order lines by discount level")
        v = sales["discount_pct"].round(2).value_counts(normalize=True).sort_index()
        fig = go.Figure(go.Bar(x=[f"{int(k * 100)}%" for k in v.index], y=v.values, marker_color=ui.colors()[0], hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        ui.show(fig, "eda_disc", 280, legend=False, yfmt=".0%")


def _tab_corr(ctx, version):
    sales = ctx.sales
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True, key="corr_m")
    cm = A.correlation_matrix(sales, method)
    if cm.empty:
        ui.empty_state(); return
    labels = {"quantity": "Quantity", "unit_price": "Unit price", "discount_pct": "Discount %", "line_revenue": "Line revenue", "line_profit": "Line profit", "margin_pct": "Margin %"}
    cm = cm.rename(index=labels, columns=labels)
    fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index), colorscale=ui.diverging_scale(), zmid=0, zmin=-1, zmax=1, text=np.round(cm.values, 2), texttemplate="%{text}",
                               hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>", colorbar=dict(thickness=10)))
    fig.update_yaxes(autorange="reversed")
    ui.show(fig, "eda_corr", 420, legend=False)
    pairs = []
    cols = list(cm.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], cm.iloc[i, j]))
    pairs.sort(key=lambda x: -abs(x[2]))
    # drop mechanically linked pairs from the narrative
    mech = {frozenset(x) for x in [("Line revenue", "Line profit"), ("Quantity", "Line revenue"), ("Quantity", "Line profit"), ("Unit price", "Line revenue"), ("Unit price", "Line profit")]}
    interesting = [p for p in pairs if frozenset(p[:2]) not in mech][:3]
    for a, b, r in interesting:
        ui.insight(f"<b>{a}</b> and <b>{b}</b>: {method} correlation {r:+.2f} ({'strong' if abs(r) > .6 else 'moderate' if abs(r) > .3 else 'weak'}).")
    ui.note("Revenue and profit are mechanically linked to quantity and price, so those pairs are not treated as findings. Correlation shows association only - it does not prove that one variable causes another. Spearman (rank) is robust to the skewed distributions here.")


def _tab_outliers(ctx, version):
    sales = ctx.sales
    rep = A.outlier_report(sales)
    if not rep:
        ui.empty_state("Not enough orders"); return
    cols = st.columns(4)
    with cols[0]: ui.kpi_card("IQR outlier orders", num(rep["n_iqr"]), None, None, f"{pct(rep['share_orders'])} of orders")
    with cols[1]: ui.kpi_card("Revenue in outlier orders", pct(rep["share_revenue"], 0), None, None, "share of period revenue")
    with cols[2]: ui.kpi_card("Upper fence", money(rep["upper_fence"]), None, None, f"Q3 {money(rep['q3'])} + 1.5 x IQR")
    with cols[3]: ui.kpi_card("Bulk-quantity lines flagged", num(rep["qty_flagged"]), None, None, "pipeline flag: qty > Q3 + 3 IQR")
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    o = rep["orders"].sort_values("order_date")
    samp = o if len(o) <= 6000 else o.sample(6000, random_state=1)
    fig = go.Figure()
    ok = samp[~samp["iqr_outlier"]]; out = samp[samp["iqr_outlier"]]
    fig.add_trace(go.Scatter(x=ok["order_date"], y=ok["revenue"], mode="markers", name="Within fences", marker=dict(size=4, color=ui.colors()[0], opacity=.35), hovertemplate="%{x|%d %b %Y}: %{y:$,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=out["order_date"], y=out["revenue"], mode="markers", name="Outlier (IQR)", marker=dict(size=6, color=ui.colors()[1]), hovertemplate="%{x|%d %b %Y}: %{y:$,.0f}<extra></extra>"))
    fig.add_hline(y=rep["upper_fence"], line_dash="dot", line_color=ui.theme()["text3"], annotation_text="upper fence", annotation_font_color=ui.theme()["text3"])
    fig.update_yaxes(type="log", title="Order value ($, log)")
    ui.show(fig, "eda_out", 360)
    ui.note("Outliers are reported, not deleted: large orders from Business customers are plausible and are real revenue. In the pipeline, only price typos (>3x or <1/3 of the product-year median) were corrected; unusually large quantities were flagged and kept. A robust z-score (MAD) flags "
            f"{rep['n_mad']:,} orders as a cross-check.")
    ui.section("Largest orders")
    top = o.sort_values("revenue", ascending=False).head(15)
    ui.df_show(top[["order_id", "order_date", "customer_id", "revenue", "profit", "items", "units", "robust_z"]], {"revenue": "usd", "profit": "usd", "items": "int", "units": "int", "robust_z": "num1"})


def _tab_stats(ctx, version):
    sales = ctx.sales
    if sales.empty:
        ui.empty_state(); return
    ui.section("Statistical summary", "Order- and line-level descriptive statistics for the selected scope")
    d = A.describe_table(sales)
    ui.df_show(d, {c: "num2" for c in d.columns if c not in ("variable",)} | {"count": "int"})
    ui.note("Skew > 1 indicates a long right tail; excess kurtosis > 3 indicates heavy tails (outliers matter).")
    ui.section("Hypothesis tests", "Significance level 5%. Effect sizes are shown because with thousands of rows tiny differences become 'significant'.")
    tests = A.hypothesis_tests(sales, ctx.fact_f)
    if not tests:
        ui.empty_state("Not enough data for tests"); return
    for t in tests:
        with st.expander(f"{t['test']} - p = {'<0.0001' if t['p_value'] < 1e-4 else f'{t['p_value']:.4f}'}", expanded=False):
            st.markdown(f"**Method:** {t['method']}  \n**H0:** {t['h0']}  \n**Statistic:** {t['statistic']:.2f} · **{t['effect_name']}:** {t['effect']:.2f}")
            st.markdown(t["reading"])


def _tab_db(ctx, version):
    ui.section("Database", f"SQLite file: {DB_PATH.name} - relational schema with primary keys, foreign keys and CHECK constraints (enforced on load)")
    counts = []
    with db.connect() as c:
        for t in ["regions", "categories", "campaigns", "products", "customers", "orders", "order_items", "inventory"]:
            counts.append((t, c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]))
        fk = c.execute("PRAGMA foreign_key_check").fetchall()
    cols = st.columns(4)
    for i, (t, n) in enumerate(counts):
        with cols[i % 4]:
            ui.kpi_card(t, num(n), None, None, None)
        if i % 4 == 3:
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown(f"Foreign-key violations: **{len(fk)}**")
    st.code("regions ─┬─< customers ─┬─< orders ─< order_items >─ products >─ categories\n"
            "         └─< orders (ship_state_code)     │\n"
            "campaigns ─< customers.acquisition_campaign_id    └─< inventory (1:1 with products)\n"
            "campaigns ─< orders.campaign_id", language="text")
    q = st.text_area("Run a read-only SQL query", value="SELECT category, ROUND(SUM(quantity*unit_price*(1-discount_pct)),0) AS revenue\nFROM vw_order_lines WHERE status='Completed'\nGROUP BY category ORDER BY revenue DESC;", height=110, key="sql_q")
    if st.button("Run query", key="sql_run"):
        qs = q.strip().rstrip(";")
        if not qs.lower().startswith(("select", "with")) or any(w in qs.lower().split() for w in ("insert", "update", "delete", "drop", "alter", "create", "attach", "pragma", "replace")):
            st.error("Only single SELECT / WITH queries are allowed.")
        elif ";" in qs:
            st.error("Run one statement at a time.")
        else:
            try:
                conn = db.connect()
                conn.execute("PRAGMA query_only = ON")
                df = pd.read_sql(f"SELECT * FROM ({qs}) LIMIT 1000", conn)
                conn.close()
                ui.df_show(df, height=300)
            except Exception as e:
                st.error(f"Query failed: {e}")


def _tab_load(ctx, version):
    ui.section("Load your own data", "Upload one CSV per table (named customers.csv, orders.csv, ...) or one Excel workbook with a sheet per table. The same cleaning pipeline runs on it.")
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(RAW_DIR.glob("*.csv")):
            z.write(p, p.name)
        z.writestr("README.txt", "SYNTHETIC sample files in the exact format the importer expects. Not from Amazon or any real company.")
    st.download_button("Download sample CSV set (raw synthetic files with injected defects)", zbuf.getvalue(), "ecompulse_sample_csvs.zip", "application/zip")
    files = st.file_uploader("Upload CSV or Excel files", type=["csv", "xlsx", "xlsm"], accept_multiple_files=True, key="upl")
    if files:
        try:
            frames = pipeline.frames_from_uploads([(f.name, f.getvalue()) for f in files])
            with st.spinner("Validating and cleaning (preview, nothing is saved yet)..."):
                res = pipeline.run_pipeline(frames, write_db=False, write_files=False, source="user upload")
            st.success(f"Validation passed: {sum(res.raw_rows.values()):,} raw rows -> {sum(res.clean_rows.values()):,} clean rows.")
            ui.df_show(res.log, {"row_count": "int"}, height=260)
            st.warning("Replacing the database overwrites the current data (a backup .db.bak is kept).")
            if st.button("Replace database with this data", type="primary", key="upl_go"):
                with st.spinner("Writing database..."):
                    pipeline.run_pipeline(frames, db_path=DB_PATH, source="user upload")
                st.cache_data.clear()
                st.rerun()
        except pipeline.PipelineError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not process the files: {e}")
    st.divider()
    ui.section("Regenerate synthetic data")
    c1, c2 = st.columns([1, 3])
    seed = c1.number_input("Random seed", value=42, step=1, key="gen_seed")
    if c2.button("Regenerate synthetic dataset and rebuild database (about 20-40 seconds)", key="gen_go"):
        from .. import generate_data
        with st.spinner("Generating data and running the pipeline..."):
            generate_data.generate(seed=int(seed))
            pipeline.build_database()
        st.cache_data.clear()
        st.rerun()


def render(ctx, version):
    ui.page_header("Data & Exploratory Analysis", "Pipeline, data quality, distributions, correlations, outliers, statistics and the database")
    tabs = st.tabs(["Pipeline & quality", "Missing values", "Exploration", "Correlation", "Outliers", "Statistics & tests", "Database", "Load data"])
    for tab, fn in zip(tabs, [_tab_pipeline, _tab_missing, _tab_eda, _tab_corr, _tab_outliers, _tab_stats, _tab_db, _tab_load]):
        with tab:
            fn(ctx, version)
