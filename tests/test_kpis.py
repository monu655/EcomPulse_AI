import sqlite3

import numpy as np
import pandas as pd
import pytest

from ecompulse import analytics as A
from ecompulse.core import Filters, apply_filters, completed


def sql_total(dbp, where="1=1", params=()):
    c = sqlite3.connect(dbp)
    r = c.execute(f"""SELECT sum(quantity*unit_price*(1-discount_pct)), sum(quantity*unit_price*(1-discount_pct) - quantity*unit_cost),
                             count(DISTINCT order_id), count(DISTINCT customer_id), sum(quantity)
                      FROM vw_order_lines WHERE status='Completed' AND {where}""", params).fetchone()
    c.close()
    return r


def test_kpis_match_independent_sql(built, fact):
    f = Filters(pd.Timestamp("2025-03-01"), pd.Timestamp("2026-02-28"))
    k = A.kpis(fact, f)["cur"]
    rev, prof, orders, cust, units = sql_total(built["db"], "order_date BETWEEN '2025-03-01' AND '2026-02-28'")
    assert k["revenue"] == pytest.approx(rev) and k["profit"] == pytest.approx(prof)
    assert k["orders"] == orders and k["customers"] == cust and k["units"] == units
    assert k["aov"] == pytest.approx(rev / orders) and k["margin"] == pytest.approx(prof / rev)


@pytest.mark.parametrize("flt, where", [
    (dict(categories=("Notebooks & Paper",)), "category='Notebooks & Paper'"),
    (dict(regions=("South",)), "region='South'"),
    (dict(customer_types=("Business",)), "customer_type='Business'"),
    (dict(channels=("Email",)), "channel='Email'"),
])
def test_every_filter_changes_and_matches_sql(built, fact, flt, where):
    base = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30"))
    all_rev = A.kpis(fact, base)["cur"]["revenue"]
    f = Filters(base.start, base.end, **flt)
    rev = A.kpis(fact, f)["cur"]["revenue"]
    assert 0 < rev < all_rev
    sql_rev = sql_total(built["db"], f"order_date BETWEEN '2025-01-01' AND '2026-11-30' AND {where.replace('channel=', 'COALESCE(channel,\"Organic / Direct\")=')}")[0]
    assert rev == pytest.approx(sql_rev)


def test_growth_uses_preceding_equal_window(fact):
    f = Filters(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-03-31"))
    ps, pe = f.prev_window()
    assert (pe - ps).days + 1 == f.days and pe == f.start - pd.Timedelta(days=1)
    k = A.kpis(fact, f)
    assert k["revenue_growth"] == pytest.approx(k["cur"]["revenue"] / k["prev"]["revenue"] - 1)
    assert k["sales_growth"] == pytest.approx(k["cur"]["units"] / k["prev"]["units"] - 1)


def test_growth_is_nan_without_prior_period(fact):
    f = Filters(fact["order_date"].min(), fact["order_date"].min() + pd.Timedelta(days=60))
    k = A.kpis(fact, f)
    assert not k["has_prev"] and np.isnan(k["revenue_growth"])


def test_returned_and_cancelled_excluded_from_sales(fact):
    f = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30"))
    allst = apply_filters(fact, f)
    assert allst["status"].nunique() == 3
    assert completed(allst)["revenue"].sum() < allst["revenue"].sum()


def test_empty_selection_is_safe(fact):
    f = Filters(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), categories=("Notebooks & Paper",), regions=("Unknown",), customer_types=("School",))
    s = completed(apply_filters(fact, f))
    k = A.kpi_block(s)
    assert k["revenue"] == 0 and k["orders"] == 0 and k["aov"] == 0
    assert A.category_summary(s).empty and A.timeseries(s).empty


def test_category_and_region_sums_reconcile(fact):
    f = Filters(pd.Timestamp("2025-06-01"), pd.Timestamp("2026-05-31"))
    s = completed(apply_filters(fact, f))
    assert A.category_summary(s)["revenue"].sum() == pytest.approx(s["revenue"].sum())
    assert A.region_summary(s)["revenue"].sum() == pytest.approx(s["revenue"].sum())
    assert A.timeseries(s, "Monthly")["revenue"].sum() == pytest.approx(s["revenue"].sum())


def test_pnl_reconciles(fact, dims):
    f = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30"))
    pm = A.monthly_pnl(fact, f, A.campaign_daily(dims["campaigns"]))
    s = A.pnl_summary(pm)
    assert s["gross_sales"] - s["discounts"] == pytest.approx(s["revenue"])
    assert s["revenue"] - s["cogs"] == pytest.approx(s["gross_profit"])
    assert s["gross_profit"] - s["marketing"] == pytest.approx(s["contribution"])
    k = A.kpi_block(completed(apply_filters(fact, f)))
    assert s["revenue"] == pytest.approx(k["revenue"])


def test_rfm_and_segments(fact):
    f = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30"))
    s = completed(apply_filters(fact, f, dates=False))
    hist = s[(s["order_date"] <= f.end) & (s["order_date"] > f.end - pd.Timedelta(days=365))]
    r = A.rfm(hist, s.groupby("customer_id")["order_date"].min(), f.end)
    assert r["R"].between(1, 5).all() and r["F"].between(1, 5).all() and r["M"].between(1, 5).all()
    assert set(r["segment"]) <= set(A.SEGMENT_ORDER)
    seg = A.segment_summary(r)
    assert seg["customers"].sum() == len(r) and seg["revenue"].sum() == pytest.approx(r["monetary"].sum())
    assert {"Champions", "At-Risk Customers", "Loyal Customers", "New Customers"} <= set(r["segment"])


def test_cohort_month0_is_100pct(fact):
    f = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30"))
    s = completed(apply_filters(fact, f, dates=False))
    ret, sizes = A.cohort_retention(s[s["order_date"] <= f.end], f)
    assert (ret[0].dropna() == 1.0).all() and (sizes > 0).all()
    assert ret.drop(columns=0).stack().dropna().between(0, 1).all()


def test_campaign_metrics_derive_from_orders(fact, dims):
    f = Filters(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
    cd = A.campaign_daily(dims["campaigns"])
    cp = A.campaign_performance(fact, f, dims["campaigns"], dims["customers"], dims["regions"], cd)
    s = completed(apply_filters(fact, f))
    att = s[s["campaign_id"].notna()]["revenue"].sum()
    assert cp["revenue"].sum() == pytest.approx(att)
    assert (cp["roas"] == cp["revenue"] / cp["spend_alloc"]).all()
    # total spend inside the window equals prorated ledger
    assert cp["spend_alloc"].sum() == pytest.approx(A.spend_in_window(cd, f))
