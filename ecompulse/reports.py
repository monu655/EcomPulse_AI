"""Automated reporting: Excel workbook, cleaned CSV bundle, PDF business report, Power BI star-schema export."""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import analytics as A
from .config import DATASET_LABEL, POWERBI_DIR
from .core import Filters, apply_filters, completed
from .fmt import money, num, pct

BRAND = "#4F46E5"
PALETTE = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#14B8A6", "#EC4899"]


# ======================================================================================
# Report data bundle - everything a report needs, computed once from the filtered data
# ======================================================================================
def build_bundle(fact: pd.DataFrame, dims: dict, f: Filters, forecast: dict | None = None, ai_text: str | None = None) -> dict:
    sales = completed(apply_filters(fact, f))
    dim = completed(apply_filters(fact, f, dates=False))
    products_full = dims["products"].merge(dims["categories"], on="category_id").rename(columns={"category_name": "category"})
    cd = A.campaign_daily(dims["campaigns"])
    b = dict(filters=f, sales=sales, kpis=A.kpis(fact, f), forecast=forecast, ai_text=ai_text)
    b["monthly"] = A.monthly_summary(dim, f)
    b["yearly"] = A.yearly_summary(dim, f)
    b["categories"] = A.category_summary(sales)
    b["products"] = A.product_summary(sales, products_full, f)
    b["top_customers"] = A.top_customers(sales, 25)
    b["regions"] = A.region_summary(sales)
    b["states"] = A.state_summary(sales)
    b["pnl"] = A.monthly_pnl(fact, f, cd)
    first = dim.groupby("customer_id")["order_date"].min()
    hist = dim[(dim["order_date"] <= f.end) & (dim["order_date"] > f.end - pd.Timedelta(days=365))]
    r = A.rfm(hist, first, f.end)
    b["rfm"] = r
    b["segments"] = A.segment_summary(r)
    b["churn_flags"] = A.churn_indicators(r, hist, f)
    cp = A.campaign_performance(fact, f, dims["campaigns"], dims["customers"], dims["regions"], cd)
    b["campaigns"] = cp
    b["channels"] = A.channel_performance(cp)
    b["marketing_totals"] = A.marketing_totals(cp, sales)
    b["inventory"] = A.inventory_performance(dims["inventory"], products_full, dims["categories"], completed(apply_filters(fact, f, dims=False)), f)
    b["dq_log"] = dims["data_quality_log"]
    return b


def _clean_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.tz_localize(None) if getattr(d[c].dt, "tz", None) is not None else d[c]
        if d[c].dtype == "object":
            d[c] = d[c].map(lambda v: v if not isinstance(v, (list, dict, set)) else str(v))
    return d.replace([np.inf, -np.inf], np.nan)


# ======================================================================================
# Excel
# ======================================================================================
def build_excel(b: dict) -> bytes:
    f: Filters = b["filters"]
    k = b["kpis"]["cur"]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as xw:
        wb = xw.book
        title = wb.add_format({"bold": True, "font_size": 16, "font_color": BRAND})
        note = wb.add_format({"italic": True, "font_color": "#B45309"})
        hdr = wb.add_format({"bold": True, "bg_color": BRAND, "font_color": "#FFFFFF", "border": 1})
        money_f = wb.add_format({"num_format": "$#,##0"}); money2 = wb.add_format({"num_format": "$#,##0.00"})
        pct_f = wb.add_format({"num_format": "0.0%"}); int_f = wb.add_format({"num_format": "#,##0"}); dec_f = wb.add_format({"num_format": "#,##0.00"})
        wrap = wb.add_format({"text_wrap": True, "valign": "top"})

        ws = wb.add_worksheet("Summary"); xw.sheets["Summary"] = ws
        ws.set_column("A:A", 34); ws.set_column("B:C", 18)
        ws.write("A1", "EcomPulse AI - Business Summary", title)
        ws.write("A2", DATASET_LABEL, note)
        ws.write("A3", "Scope: " + f.describe())
        ws.write("A4", f"Generated {datetime.now():%Y-%m-%d %H:%M}")
        rows = [("Total revenue", k["revenue"], money_f), ("Total orders", k["orders"], int_f), ("Total customers (active)", k["customers"], int_f),
                ("Average order value", k["aov"], money2), ("Total profit", k["profit"], money_f), ("Profit margin", k["margin"], pct_f),
                ("Units sold", k["units"], int_f), ("Discounts given", k["discounts"], money_f)]
        d = b["kpis"]["delta"]
        ws.write_row("A6", ["KPI", "Value", "vs previous period"], hdr)
        for i, (lab, val, fm) in enumerate(rows, start=6):
            ws.write(i, 0, lab); ws.write(i, 1, val, fm)
            key = {"Total revenue": "revenue", "Total orders": "orders", "Total customers (active)": "customers", "Average order value": "aov",
                   "Total profit": "profit", "Profit margin": "margin_pts", "Units sold": "units", "Discounts given": "discounts"}[lab]
            v = d.get(key, np.nan)
            if v is not None and np.isfinite(v):
                if key == "margin_pts":
                    ws.write(i, 2, f"{v:+.1f} pts")
                else:
                    ws.write(i, 2, v, pct_f)
            else:
                ws.write(i, 2, "n/a")
        r0 = 6 + len(rows) + 1
        ws.write(r0, 0, "Revenue growth = % change vs the immediately preceding period of equal length. Sales growth = same for units sold.")
        if b.get("ai_text"):
            ws.write(r0 + 2, 0, "AI assistant findings (current question)", title)
            ws.merge_range(r0 + 3, 0, r0 + 18, 5, b["ai_text"], wrap)

        def put(name, df, fmts=None, widths=None):
            df = _clean_for_excel(df)
            if df.empty:
                df = pd.DataFrame({"note": ["No data for the selected filters"]})
            df.to_excel(xw, sheet_name=name, index=False, startrow=1, header=False)
            sh = xw.sheets[name]
            for j, c in enumerate(df.columns):
                sh.write(0, j, str(c), hdr)
                sh.set_column(j, j, (widths or {}).get(c, max(12, min(34, len(str(c)) + 4))), (fmts or {}).get(c))
            sh.freeze_panes(1, 0); sh.autofilter(0, 0, max(len(df), 1), len(df.columns) - 1)

        mf = {c: money_f for c in ("revenue", "profit", "gross", "gross_sales", "discounts", "cogs", "marketing", "gross_profit", "contribution", "spend", "spend_alloc", "monetary", "stock_value_cost")}
        mf.update({c: pct_f for c in ("margin", "mom", "yoy", "share", "discount_rate", "customer_share", "revenue_share", "roas_pct", "profit_roi", "conv_rate_sim", "ctr_sim")})
        mf.update({c: int_f for c in ("orders", "units", "customers", "frequency", "stock_on_hand")}); mf.update({c: money2 for c in ("aov", "avg_price", "cac", "cpc_sim")})
        put("Monthly", b["monthly"], mf); put("P&L", b["pnl"], mf)
        put("Categories", b["categories"], mf)
        pr = b["products"].sort_values("revenue", ascending=False)
        put("Products", pr, mf, {"product_name": 34})
        put("Top Customers", b["top_customers"], mf, {"customer": 32})
        put("Regions", b["regions"], mf); put("States", b["states"], mf)
        put("RFM Customers", b["rfm"].drop(columns=["is_new"], errors="ignore"), mf, {"customer": 32})
        put("Segments", b["segments"], mf)
        put("Marketing Campaigns", b["campaigns"], mf, {"campaign_name": 38})
        put("Marketing Channels", b["channels"], mf)
        put("Inventory", b["inventory"][["sku", "product_name", "category", "stock_on_hand", "reorder_level", "lead_time_days", "daily_demand", "days_cover", "status", "stock_value_cost"]], mf, {"product_name": 34})
        put("Data Quality Log", b["dq_log"], None, {"issue": 60, "action": 50})
        fc = b.get("forecast")
        if fc and "forecast" in fc:
            put("Forecast 30d", fc["forecast"], {"forecast": money_f, "low": money_f, "high": money_f})
            put("Forecast Metrics", fc["metrics"])
    return buf.getvalue()


# ======================================================================================
# CSV bundle
# ======================================================================================
def csv_bundle(b: dict, fact: pd.DataFrame, filtered_only: bool = True) -> bytes:
    f: Filters = b["filters"]
    lines = apply_filters(fact, f) if filtered_only else fact
    cols = ["order_item_id", "order_id", "order_date", "status", "customer_id", "customer_name", "customer_type", "state_code", "region", "category",
            "product_id", "sku", "product_name", "channel", "campaign_name", "quantity", "unit_price", "discount_pct", "unit_cost", "gross_sales",
            "discount_amt", "revenue", "cogs", "profit", "qty_outlier"]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("order_lines_clean.csv", lines[cols].to_csv(index=False))
        for name in ("monthly", "categories", "products", "regions", "segments", "channels", "campaigns", "inventory"):
            z.writestr(f"{name}.csv", _clean_for_excel(b[name]).to_csv(index=False))
        z.writestr("README.txt", f"{DATASET_LABEL}\nScope: {f.describe()}\nGenerated {datetime.now():%Y-%m-%d %H:%M}\n"
                                 "order_lines_clean.csv contains all order statuses; filter status == 'Completed' for sales.\n")
    return out.getvalue()


def order_lines_csv(fact: pd.DataFrame, f: Filters) -> bytes:
    cols = ["order_item_id", "order_id", "order_date", "status", "customer_id", "customer_type", "state_code", "region", "category", "product_id",
            "sku", "product_name", "channel", "quantity", "unit_price", "discount_pct", "unit_cost", "revenue", "profit"]
    return apply_filters(fact, f)[cols].to_csv(index=False).encode()


# ======================================================================================
# Charts (matplotlib, for PDF and PNG export)
# ======================================================================================
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25); ax.tick_params(labelsize=8)


def _fig_bytes(fig) -> bytes:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()


def chart_revenue_trend(b: dict) -> bytes | None:
    m = b["monthly"]
    if m.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(m["month"], m["revenue"], width=20, color=BRAND, alpha=.9, label="Revenue")
    ax.plot(m["month"], m["profit"], color="#10B981", marker="o", ms=3, label="Profit")
    ax.yaxis.set_major_formatter(lambda x, _: money(x)); ax.set_title("Monthly revenue and profit", fontsize=10, loc="left"); ax.legend(fontsize=8, frameon=False)
    _style(ax); fig.autofmt_xdate()
    return _fig_bytes(fig)


def chart_categories(b: dict) -> bytes | None:
    c = b["categories"]
    if c.empty:
        return None
    c = c.sort_values("revenue")
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.barh(c["category"], c["revenue"], color=BRAND); ax.xaxis.set_major_formatter(lambda x, _: money(x))
    for y, (r, mg) in enumerate(zip(c["revenue"], c["margin"])):
        ax.text(r, y, f" {pct(mg, 0)} margin", va="center", fontsize=7, color="#475569")
    ax.set_title("Revenue by category", fontsize=10, loc="left"); _style(ax); ax.grid(axis="x", alpha=.25); ax.grid(axis="y", alpha=0)
    return _fig_bytes(fig)


def chart_segments(b: dict) -> bytes | None:
    s = b["segments"]
    if s.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.bar(s["segment"].astype(str), s["revenue"], color=PALETTE[:len(s)])
    for i, (n, r) in enumerate(zip(s["customers"], s["revenue"])):
        ax.text(i, r, f"{int(n):,}\ncustomers", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, float(s["revenue"].max()) * 1.25)
    ax.yaxis.set_major_formatter(lambda x, _: money(x)); ax.set_title("Trailing-12-month revenue by RFM segment", fontsize=10, loc="left", pad=10); _style(ax)
    ax.tick_params(axis="x", labelsize=7)
    return _fig_bytes(fig)


def chart_forecast(b: dict) -> bytes | None:
    fc = b.get("forecast")
    if not fc or "forecast" not in fc:
        return None
    from . import ml
    h = fc["history"].iloc[-90:]; sm = ml.smooth_forecast(fc)
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(h.index, h.rolling(7).mean(), color="#64748B", label="Actual (7-day avg)")
    ax.plot(sm["date"], sm["avg"], color=BRAND, label="Forecast (7-day avg)")
    ax.fill_between(sm["date"], sm["low"], sm["high"], color=BRAND, alpha=.18, label="Back-test range")
    ax.yaxis.set_major_formatter(lambda x, _: money(x)); ax.set_title("Daily revenue: recent actuals and 30-day estimate", fontsize=10, loc="left"); ax.legend(fontsize=8, frameon=False)
    _style(ax); fig.autofmt_xdate()
    return _fig_bytes(fig)


def export_charts(b: dict) -> dict[str, bytes]:
    out = {}
    for name, fn in (("revenue_trend", chart_revenue_trend), ("category_revenue", chart_categories), ("rfm_segments", chart_segments), ("forecast", chart_forecast)):
        png = fn(b)
        if png:
            out[f"{name}.png"] = png
    return out


def charts_zip(b: dict) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in export_charts(b).items():
            z.writestr(n, d)
        z.writestr("README.txt", f"{DATASET_LABEL}\nScope: {b['filters'].describe()}\n")
    return out.getvalue()


# ======================================================================================
# PDF
# ======================================================================================
def build_pdf(b: dict) -> bytes:
    f: Filters = b["filters"]
    k = b["kpis"]["cur"]; d = b["kpis"]["delta"]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=.7 * inch, rightMargin=.7 * inch, topMargin=.7 * inch, bottomMargin=.7 * inch,
                            title="EcomPulse AI - Business Report", author="EcomPulse AI")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Title"], textColor=colors.HexColor(BRAND), fontSize=22, alignment=0, spaceAfter=4)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#0F172A"), fontSize=13, spaceBefore=10, spaceAfter=4)
    P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.2, leading=12.5)
    SM = ParagraphStyle("SM", parent=P, fontSize=7.8, textColor=colors.HexColor("#64748B"))
    WARN = ParagraphStyle("WARN", parent=P, fontSize=8.2, textColor=colors.HexColor("#B45309"))

    def tbl(data, widths=None, align_right_from=1):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BRAND)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                               ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#CBD5E1")), ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        return t

    def img(png, w=6.9):
        from PIL import Image as PI
        im = PI.open(io.BytesIO(png)); ratio = im.height / im.width
        return Image(io.BytesIO(png), width=w * inch, height=w * ratio * inch)

    s = []
    s += [Paragraph("EcomPulse AI - Business Performance Report", H1),
          Paragraph(f"Scope: {f.describe()}", SM), Paragraph(f"Generated {datetime.now():%d %b %Y %H:%M}", SM),
          Paragraph("SYNTHETIC DEMO DATA - not from Amazon or any real company.", WARN), Spacer(1, 8)]

    def g(key, margin=False):
        v = d.get(key, np.nan)
        if v is None or not np.isfinite(v):
            return "n/a"
        return f"{v:+.1f} pts" if margin else pct(v, 1, signed=True)

    s.append(Paragraph("Key performance indicators", H2))
    kp = [["KPI", "Value", "vs previous period"],
          ["Total revenue", money(k["revenue"]), g("revenue")], ["Total orders", num(k["orders"]), g("orders")],
          ["Active customers", num(k["customers"]), g("customers")], ["Average order value", money(k["aov"], 2), g("aov")],
          ["Total profit", money(k["profit"]), g("profit")], ["Profit margin", pct(k["margin"]), g("margin_pts", True)],
          ["Units sold (sales growth basis)", num(k["units"]), g("units")]]
    s.append(tbl(kp, [2.6 * inch, 1.8 * inch, 1.8 * inch]))
    s.append(Paragraph("Revenue and sales growth compare with the immediately preceding period of equal length. Only Completed orders count as sales.", SM))
    for png in (chart_revenue_trend(b), chart_categories(b)):
        if png:
            s += [Spacer(1, 6), img(png)]

    s.append(Paragraph("Key findings", H2))
    cat = b["categories"]
    pts = []
    if not cat.empty:
        c0 = cat.iloc[0]
        pts.append(f"{c0['category']} is the largest category: {money(c0['revenue'])} ({pct(c0['share'])} of revenue, margin {pct(c0['margin'])}).")
    rg = b["regions"]
    if not rg.empty:
        pts.append(f"{rg.iloc[0]['region']} is the largest region: {money(rg.iloc[0]['revenue'])} ({pct(rg.iloc[0]['share'])}).")
    pr = b["products"].sort_values("profit", ascending=False)
    if len(pr) and pr.iloc[0]["revenue"] > 0:
        pts.append(f"Most profitable product: {pr.iloc[0]['product_name']} ({money(pr.iloc[0]['profit'])} profit).")
    seg = b["segments"]
    if not seg.empty:
        ar = seg[seg["segment"].astype(str) == "At-Risk Customers"]
        if len(ar):
            pts.append(f"{num(ar.iloc[0]['customers'])} customers are 'At-Risk' (frequent buyers gone quiet), worth {money(ar.iloc[0]['revenue'])} of trailing-12-month revenue.")
    mt = b["marketing_totals"]
    if mt["spend"] > 0:
        pts.append(f"Marketing spend {money(mt['spend'])} (synthetic ledger) -> attributed revenue {money(mt['attributed_revenue'])}; ROAS {mt['roas']:.2f}x, CAC {money(mt['cac'])}.")
    for x in pts:
        s.append(Paragraph("- " + x, P))
    if b.get("ai_text"):
        s += [Paragraph("AI assistant analysis", H2)] + [Paragraph(l.replace("&", "&amp;").replace("<", "&lt;"), P) for l in b["ai_text"].split("\n") if l.strip()]

    s.append(Paragraph("Category performance", H2))
    if not cat.empty:
        s.append(tbl([["Category", "Revenue", "Profit", "Margin", "Share"]] + [[r.category, money(r.revenue), money(r.profit), pct(r.margin), pct(r.share)] for r in cat.itertuples()],
                     [2.6 * inch, 1.1 * inch, 1.1 * inch, .9 * inch, .9 * inch]))
    s.append(Paragraph("Top 10 products by profit", H2))
    top = pr.head(10)
    s.append(tbl([["Product", "Category", "Revenue", "Profit", "Margin"]] + [[r.product_name[:30], r.category[:22], money(r.revenue), money(r.profit), pct(r.margin)] for r in top.itertuples()],
                 [2.1 * inch, 1.7 * inch, .95 * inch, .95 * inch, .8 * inch]))
    s.append(PageBreak())

    s.append(Paragraph("Customers", H2))
    png = chart_segments(b)
    if png:
        s.append(img(png))
        s.append(tbl([["Segment", "Customers", "Revenue", "Revenue share", "Avg recency (days)"]] + [[str(r.segment), num(r.customers), money(r.revenue), pct(r.revenue_share, 0), num(r.avg_recency)] for r in seg.itertuples()],
                     [1.7 * inch, 1 * inch, 1.1 * inch, 1.2 * inch, 1.4 * inch]))
    s.append(Paragraph("Marketing (spend and traffic are synthetic / simulated)", H2))
    ch = b["channels"]
    if not ch.empty:
        s.append(tbl([["Channel", "Spend", "Attributed revenue", "ROAS", "CAC", "Profit ROI"]] + [[r.channel, money(r.spend), money(r.revenue), f"{r.roas:.1f}x", money(r.cac) if np.isfinite(r.cac) else "n/a", pct(r.profit_roi, 0)] for r in ch.itertuples()],
                     [1.8 * inch, .9 * inch, 1.3 * inch, .7 * inch, .8 * inch, .9 * inch]))
    png = chart_forecast(b)
    if png:
        fc = b["forecast"]
        s += [KeepTogether([Paragraph("30-day outlook (model estimate, not a guarantee)", H2), img(png),
              Paragraph(f"Estimated revenue for the next {fc['horizon']} days: {money(fc['total'])} (rolling back-test range {money(fc['total_low'])} - {money(fc['total_high'])}). "
                        f"Best model: {fc['best']}; average back-test WAPE {pct(fc['metrics'].iloc[0]['wape'])}. The model assumes past patterns continue and ignores promotions, stock-outs and external events.", P)])]
    s.append(Paragraph("Method notes", H2))
    s.append(Paragraph("Revenue = quantity x unit price x (1 - discount). Profit = revenue - quantity x unit cost (before marketing). Returned and cancelled orders are excluded from sales. "
                       "RFM scores use quintiles over trailing-12-month purchases. Attribution is rule-based. Correlations shown are associations, not proof of causation.", SM))
    doc.build(s, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def _footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(.7 * inch, .45 * inch, "EcomPulse AI - synthetic demo data")
    canvas.drawRightString(letter[0] - .7 * inch, .45 * inch, f"Page {doc.page}")
    canvas.restoreState()


# ======================================================================================
# Power BI star schema
# ======================================================================================
DAX_MEASURES = """-- Paste into Power BI (Modeling > New measure). Relationships: see README_POWERBI.md
Revenue        = SUMX(FILTER(fact_order_lines, fact_order_lines[status] = "Completed"), fact_order_lines[revenue])
Profit         = SUMX(FILTER(fact_order_lines, fact_order_lines[status] = "Completed"), fact_order_lines[profit])
Orders         = CALCULATE(DISTINCTCOUNT(fact_order_lines[order_id]), fact_order_lines[status] = "Completed")
Customers      = CALCULATE(DISTINCTCOUNT(fact_order_lines[customer_id]), fact_order_lines[status] = "Completed")
Units          = CALCULATE(SUM(fact_order_lines[quantity]), fact_order_lines[status] = "Completed")
AOV            = DIVIDE([Revenue], [Orders])
Profit Margin  = DIVIDE([Profit], [Revenue])
Revenue PY     = CALCULATE([Revenue], SAMEPERIODLASTYEAR(dim_date[date]))
Revenue YoY %  = DIVIDE([Revenue] - [Revenue PY], [Revenue PY])
Revenue MoM %  = VAR prev = CALCULATE([Revenue], DATEADD(dim_date[date], -1, MONTH)) RETURN DIVIDE([Revenue] - prev, prev)
Return Rate    = DIVIDE(CALCULATE(DISTINCT COUNT(fact_order_lines[order_id]), fact_order_lines[status] = "Returned"), DISTINCTCOUNT(fact_order_lines[order_id]))
Marketing Spend = SUM(dim_campaign[spend])
ROAS           = DIVIDE(CALCULATE([Revenue], NOT ISBLANK(fact_order_lines[campaign_id])), [Marketing Spend])
"""


def export_powerbi(fact: pd.DataFrame, dims: dict, out_dir: Path | str = POWERBI_DIR) -> list[Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    files = []
    fl = fact[["order_item_id", "order_id", "order_date", "status", "customer_id", "product_id", "state_code", "campaign_id", "quantity", "unit_price",
               "discount_pct", "unit_cost", "gross_sales", "discount_amt", "revenue", "cogs", "profit", "qty_outlier"]].copy()
    fl["order_date"] = fl["order_date"].dt.strftime("%Y-%m-%d"); fl["campaign_id"] = fl["campaign_id"].astype("Int64")
    dd = pd.DataFrame({"date": pd.date_range(fact["order_date"].min().to_period("M").to_timestamp(), fact["order_date"].max().to_period("M").to_timestamp() + pd.offsets.MonthEnd(0))})
    dd["year"] = dd["date"].dt.year; dd["quarter"] = "Q" + dd["date"].dt.quarter.astype(str); dd["month_num"] = dd["date"].dt.month
    dd["month_name"] = dd["date"].dt.strftime("%b"); dd["year_month"] = dd["date"].dt.strftime("%Y-%m"); dd["weekday"] = dd["date"].dt.day_name()
    dd["is_weekend"] = dd["date"].dt.dayofweek >= 5; dd["date"] = dd["date"].dt.strftime("%Y-%m-%d")
    fl_path = {"fact_order_lines": fl, "dim_date": dd,
               "dim_customer": dims["customers"].assign(signup_date=lambda d: d["signup_date"].dt.strftime("%Y-%m-%d")),
               "dim_product": dims["products"].merge(dims["categories"], on="category_id").assign(launch_date=lambda d: d["launch_date"].dt.strftime("%Y-%m-%d")),
               "dim_region": dims["regions"],
               "dim_campaign": dims["campaigns"].assign(start_date=lambda d: d["start_date"].dt.strftime("%Y-%m-%d"), end_date=lambda d: d["end_date"].dt.strftime("%Y-%m-%d")),
               "fact_inventory": dims["inventory"].assign(snapshot_date=lambda d: d["snapshot_date"].dt.strftime("%Y-%m-%d"))}
    for n, df in fl_path.items():
        p = out / f"{n}.csv"; df.to_csv(p, index=False); files.append(p)
    (out / "measures.dax.txt").write_text(DAX_MEASURES); files.append(out / "measures.dax.txt")
    readme = f"""# Power BI dataset - EcomPulse AI
{DATASET_LABEL}

Load every CSV in this folder (Get Data > Folder or Text/CSV). Set date columns to Date type.

## Relationships (all many-to-one, single direction)
| From (many) | To (one) |
|---|---|
| fact_order_lines[order_date] | dim_date[date] |
| fact_order_lines[customer_id] | dim_customer[customer_id] |
| fact_order_lines[product_id] | dim_product[product_id] |
| fact_order_lines[state_code] | dim_region[state_code] |
| fact_order_lines[campaign_id] | dim_campaign[campaign_id] |
| fact_inventory[product_id] | dim_product[product_id] |

Sales = status "Completed" (the DAX measures filter this for you). Add measures from `measures.dax.txt`.
Marketing impressions/clicks in dim_campaign are SIMULATED; spend is from a synthetic ledger.
"""
    (out / "README_POWERBI.md").write_text(readme); files.append(out / "README_POWERBI.md")
    return files
