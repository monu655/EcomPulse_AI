import io
import zipfile

import openpyxl
import pandas as pd
import pytest

from ecompulse import reports as R
from ecompulse.core import Filters

F = Filters(pd.Timestamp("2025-06-01"), pd.Timestamp("2026-11-30"))


@pytest.fixture(scope="module")
def bundle(fact, dims):
    return R.build_bundle(fact, dims, F, None, "Test answer text")


def test_excel_report(bundle):
    wb = openpyxl.load_workbook(io.BytesIO(R.build_excel(bundle)))
    assert {"Summary", "Monthly", "Categories", "Products", "RFM Customers", "Marketing Channels", "Inventory", "Data Quality Log"} <= set(wb.sheetnames)
    ws = wb["Summary"]
    vals = {ws.cell(r, 1).value: ws.cell(r, 2).value for r in range(7, 15)}
    assert vals["Total revenue"] == pytest.approx(bundle["kpis"]["cur"]["revenue"])


def test_pdf_report(bundle):
    pdf = R.build_pdf(bundle)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 20000


def test_csv_and_chart_and_powerbi_exports(bundle, fact, dims, tmp_path):
    z = zipfile.ZipFile(io.BytesIO(R.csv_bundle(bundle, fact)))
    lines = pd.read_csv(z.open("order_lines_clean.csv"))
    assert lines["revenue"].isna().sum() == 0 and lines["order_date"].min() >= "2025-06-01"
    assert lines[lines["status"] == "Completed"]["revenue"].sum() == pytest.approx(bundle["kpis"]["cur"]["revenue"])
    assert "revenue_trend.png" in zipfile.ZipFile(io.BytesIO(R.charts_zip(bundle))).namelist()
    files = R.export_powerbi(fact, dims, tmp_path)
    assert {"fact_order_lines.csv", "dim_date.csv", "measures.dax.txt"} <= {p.name for p in files}
    fl = pd.read_csv(tmp_path / "fact_order_lines.csv")
    assert set(fl["customer_id"]) <= set(pd.read_csv(tmp_path / "dim_customer.csv")["customer_id"])


def test_fmt_helpers():
    from ecompulse.fmt import money, pct
    assert money(1234567) == "$1.23M" and money(float("nan")) == "n/a" and pct(0.1234) == "12.3%" and pct(-0.05, 1, True) == "-5.0%"
