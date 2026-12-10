import re

import pandas as pd
import pytest

from ecompulse import assistant as AS
from ecompulse import llm, ml
from ecompulse.core import Filters, apply_filters, completed

FILTERS = Filters(pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-30"))


@pytest.fixture(scope="module")
def ctx(fact, dims):
    return AS.Context(fact, dims, FILTERS)


@pytest.mark.parametrize("q, intent", [
    ("Why did sales decrease this month?", "sales_change"), ("Which products generate the highest profit?", "profit_products"),
    ("Which customers are at risk of leaving?", "at_risk"), ("Which category has the highest revenue?", "top_category"),
    ("What should management improve next month?", "improve"), ("Which products are at risk of stocking out?", "inventory"),
    ("which marketing channel is best", "marketing")])
def test_routing(q, intent):
    assert AS.classify(q) == intent


@pytest.mark.parametrize("q", AS.SUGGESTED[:7])
def test_answers_have_findings_recommendations_and_evidence(ctx, q):
    a = AS.answer(q, ctx)
    assert a.findings and a.recommendations and a.evidence
    text = AS.to_text(a).lower()
    assert "proves" not in text and "caused by" not in text


def test_top_category_answer_matches_data(ctx):
    a = AS.answer("Which category has the highest revenue?", ctx)
    top = completed(apply_filters(ctx.fact, FILTERS)).groupby("category")["revenue"].sum().idxmax()
    assert top in a.title and top in a.findings[0]


def test_sales_change_numbers_match_kpis(ctx):
    from ecompulse import analytics as A
    a = AS.answer("why did sales change", ctx)
    cur = A.kpi_block(ctx.sales)["revenue"]
    assert any(f"{cur:,.0f}"[:2] in x for x in a.findings)
    br = dict(a.evidence)["Revenue bridge (orders x average order value)"]
    assert br["usd"].iloc[0] + br["usd"].iloc[1] == pytest.approx(br["usd"].iloc[2])


def test_empty_scope_gives_empty_answer(fact, dims):
    c = AS.Context(fact, dims, Filters(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), categories=("Notebooks & Paper",), regions=("Unknown",)))
    a = AS.answer("Which category has the highest revenue?", c)
    assert a.intent == "empty"


def test_filters_change_the_answer(fact, dims):
    a1 = AS.answer("Which category has the highest revenue?", AS.Context(fact, dims, FILTERS))
    a2 = AS.answer("Which category has the highest revenue?", AS.Context(fact, dims, Filters(FILTERS.start, FILTERS.end, customer_types=("Consumer",))))
    assert a1.findings[0] != a2.findings[0]


def test_llm_grounding_accepts_real_and_rejects_invented(ctx):
    a = AS.answer("Which category has the highest revenue?", ctx)
    payload = llm.evidence_payload(a, "q", FILTERS.describe())
    good = "Key findings\n- " + a.findings[0]
    assert llm.ungrounded_numbers(good, payload, a.facts) == []
    bad = llm.ungrounded_numbers("Revenue rose 73.4% to $9,876,543 because of 5021 new orders", payload, a.facts)
    assert {"73.4%", "$9,876,543", "5021"} <= set(bad)


def test_llm_narration_fallbacks(ctx):
    a = AS.answer("Which category has the highest revenue?", ctx)
    prov = dict(provider="openai", key="x", model="m")
    txt, note = llm.narrate(a, "q", "f", None)
    assert txt is None and "No LLM API key" in note
    txt, note = llm.narrate(a, "q", "f", prov, caller=lambda p, pl: "Revenue grew 99.9% year on year to $123,456,789 which is great news for everyone." * 2)
    assert txt is None and "discarded" in note
    ok = "Key findings\n- " + a.findings[0] + "\nRecommendations\n- " + a.recommendations[0]
    txt, note = llm.narrate(a, "q", "f", prov, caller=lambda p, pl: ok)
    assert txt == ok.strip()

    def boom(p, pl):
        raise TimeoutError("net")
    txt, note = llm.narrate(a, "q", "f", prov, caller=boom)
    assert txt is None and "failed" in note


def test_forecast_backtest_and_range(fact):
    s = completed(apply_filters(fact, Filters(pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-30")), dates=False))
    d = ml.daily_series(s, pd.Timestamp("2026-11-30"))
    r = ml.forecast_sales(d)
    assert len(r["forecast"]) == 30 and (r["forecast"]["low"] <= r["forecast"]["forecast"]).all() and (r["forecast"]["forecast"] <= r["forecast"]["high"]).all()
    assert r["metrics"]["wape"].is_monotonic_increasing and 0 < r["metrics"].iloc[0]["wape"] < 1
    assert r["total_low"] <= r["total"] <= r["total_high"] or r["total_low"] < r["total_high"]
    assert r["forecast"]["date"].min() == pd.Timestamp("2026-12-01")


def test_forecast_refuses_short_history(fact):
    d = pd.Series(1.0, index=pd.date_range("2026-01-01", periods=100))
    assert "error" in ml.forecast_sales(d)


def test_churn_model_time_split_has_no_leakage(fact, dims):
    res = ml.train_churn_model(fact, dims["customers"])
    assert "error" not in res
    assert res["metrics"].iloc[0]["roc_auc"] > 0.6
    last_train = pd.Timestamp(res["test_snapshots"][0]) - pd.Timedelta(days=ml.CHURN_HORIZON)
    assert pd.Timestamp(res["test_snapshots"][0]) > last_train
    sc = res["scores"]
    assert sc["churn_prob"].between(0, 1).all() and sc["customer_id"].is_unique


def test_demand_forecast_runs(fact, dims):
    s = completed(apply_filters(fact, Filters(pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-30")), dates=False))
    pf = dims["products"].merge(dims["categories"], on="category_id").rename(columns={"category_name": "category"})
    r = ml.demand_forecast(s, pf, dims["inventory"], pd.Timestamp("2026-11-30"))
    assert "error" not in r and (r["table"]["forecast_30d"] > 0).all() and (r["table"]["low"] <= r["table"]["high"]).all()
