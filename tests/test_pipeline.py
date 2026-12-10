import sqlite3

import pandas as pd
import pytest

from ecompulse import pipeline

MAP = {
    "customers_exact_duplicates": ("exact duplicate rows", "customers"),
    "customers_missing_state": ("missing state_code", "customers"),
    "customers_state_format_issue": ("state_code case/whitespace", "customers"),
    "orders_status_format_issue": ("status label inconsistent (case/space/synonym)", "orders"),
    "orders_invalid_date": ("invalid or missing order_date", "orders"),
    "orders_future_date": ("order_date outside valid range (future / before 2015)", "orders"),
    "orders_missing_ship_state": ("missing/unknown ship_state_code", "orders"),
    "orders_orphan_customer": ("customer_id not found in customers", "orders"),
    "orders_exact_duplicates": ("exact duplicate rows", "orders"),
    "items_nonpositive_quantity": ("quantity missing, zero, negative or fractional", "order_items"),
    "items_missing_discount": ("missing discount_pct", "order_items"),
    "items_discount_entered_as_percent": ("discount entered as whole percent (e.g. 15 instead of 0.15)", "order_items"),
    "items_exact_duplicates": ("exact duplicate rows", "order_items"),
}


@pytest.mark.parametrize("key", list(MAP))
def test_injected_defects_are_all_detected(built, key):
    issue, table = MAP[key]
    assert built["res"].count(issue, table) == built["injected"][key]


def test_price_typos_and_missing_prices_handled(built):
    inj, res = built["injected"], built["res"]
    typos = res.count("unit_price >3x or <1/3 of product-year median (likely typo)", "order_items")
    assert abs(typos - inj["items_price_typo_x10"]) <= max(3, 0.03 * inj["items_price_typo_x10"])
    assert res.count("missing unit_price", "order_items") >= inj["items_missing_price"] - 3


def test_database_integrity(built):
    c = sqlite3.connect(built["db"])
    c.execute("PRAGMA foreign_keys=ON")
    assert c.execute("PRAGMA foreign_key_check").fetchall() == []
    assert c.execute("SELECT count(*) FROM (SELECT order_id FROM orders GROUP BY order_id HAVING count(*)>1)").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM order_items WHERE quantity<=0 OR unit_price<=0 OR discount_pct<0 OR discount_pct>0.7").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM orders WHERE status NOT IN ('Completed','Returned','Cancelled')").fetchone()[0] == 0
    assert c.execute("SELECT count(*) FROM orders WHERE order_date > '2026-12-31' OR order_date < '2015-01-01'").fetchone()[0] == 0


def test_check_constraints_reject_bad_rows(built):
    c = sqlite3.connect(built["db"])
    c.execute("PRAGMA foreign_keys=ON")
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO order_items(order_item_id, order_id, product_id, quantity, unit_price, discount_pct, unit_cost) VALUES (9999999, 1, 1, 0, 5, 0, 3)")
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("INSERT INTO orders(order_id, customer_id, order_date, status, ship_state_code) VALUES (9999999, 1, '2026-01-01', 'Weird', 'CA')")
    c.close()


def test_missing_columns_raise_clear_error(built):
    frames = {k: v.copy() for k, v in built["frames"].items()}
    frames["orders"] = frames["orders"].drop(columns=["status"])
    with pytest.raises(pipeline.PipelineError, match="status"):
        pipeline.run_pipeline(frames, write_db=False, write_files=False)


def test_upload_requires_all_tables():
    with pytest.raises(pipeline.PipelineError, match="Missing tables"):
        pipeline.frames_from_uploads([("orders.csv", b"order_id\n1\n")])
    with pytest.raises(pipeline.PipelineError, match="Unsupported"):
        pipeline.frames_from_uploads([("x.txt", b"")])


def test_quantity_outliers_flagged_not_dropped(built):
    c = sqlite3.connect(built["db"])
    n_out = c.execute("SELECT sum(qty_outlier) FROM order_items").fetchone()[0]
    assert n_out > 0
