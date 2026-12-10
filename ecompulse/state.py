"""Streamlit state: cached data loading, global filters, shared context."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import db, ml
from .assistant import Context
from .core import Filters, apply_filters, completed

PRESETS = ["Last 30 days", "Last 90 days", "Last 6 months", "Year to date", "Last 12 months", "All time", "Custom"]


@st.cache_data(show_spinner="Loading data from the database...")
def load_data(version: str):
    return db.load_fact(), db.load_dims()


@st.cache_data(show_spinner="Training churn model (time-based validation)...")
def cached_churn(version: str):
    fact, dims = load_data(version)
    return ml.train_churn_model(fact, dims["customers"])


@st.cache_data(show_spinner="Back-testing forecasting models...")
def cached_forecast(version: str, fkey: tuple):
    fact, _ = load_data(version)
    f = Filters.from_key(fkey)
    dim = completed(apply_filters(fact, f, dates=False))
    return ml.forecast_sales(ml.daily_series(dim, f.end))


@st.cache_data(show_spinner="Forecasting product demand...")
def cached_demand(version: str, fkey: tuple):
    fact, dims = load_data(version)
    f = Filters.from_key(fkey)
    dim = completed(apply_filters(fact, f, dates=False))
    pf = dims["products"].merge(dims["categories"], on="category_id").rename(columns={"category_name": "category"})
    return ml.demand_forecast(dim, pf, dims["inventory"], f.end)


def preset_range(preset: str, dmin: pd.Timestamp, dmax: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    if preset == "Last 30 days":
        return max(dmin, dmax - pd.Timedelta(days=29)), dmax
    if preset == "Last 90 days":
        return max(dmin, dmax - pd.Timedelta(days=89)), dmax
    if preset == "Last 6 months":
        return max(dmin, (dmax - pd.DateOffset(months=6) + pd.Timedelta(days=1))), dmax
    if preset == "Year to date":
        return max(dmin, pd.Timestamp(year=dmax.year, month=1, day=1)), dmax
    if preset == "Last 12 months":
        return max(dmin, (dmax - pd.DateOffset(years=1) + pd.Timedelta(days=1))), dmax
    return dmin, dmax


def sidebar_filters(fact: pd.DataFrame, dims: dict) -> Filters | None:
    dmin, dmax = fact["order_date"].min().normalize(), fact["order_date"].max().normalize()
    st.markdown('<div class="ep-side-h">Filters</div>', unsafe_allow_html=True)
    preset = st.selectbox("Period", PRESETS, index=PRESETS.index(st.session_state.get("preset", "Last 12 months")), key="preset")
    if preset == "Custom":
        d0 = st.session_state.get("custom_range", (dmax - pd.Timedelta(days=89), dmax))
        rng = st.date_input("Date range", value=d0, min_value=dmin.date(), max_value=dmax.date(), key="custom_range")
        if not isinstance(rng, (tuple, list)) or len(rng) != 2:
            st.warning("Pick both a start and an end date.")
            return None
        start, end = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
    else:
        start, end = preset_range(preset, dmin, dmax)
    cats = st.multiselect("Category", sorted(fact["category"].unique()), key="f_cat", placeholder="All categories")
    regs = st.multiselect("Region", [r for r in ["West", "Midwest", "South", "Northeast", "Unknown"] if r in set(fact["region"])], key="f_reg", placeholder="All regions")
    types = st.multiselect("Customer type", ["Consumer", "School", "Business"], key="f_type", placeholder="All customer types")
    chans = st.multiselect("Acquisition channel", sorted(fact["channel"].unique()), key="f_ch", placeholder="All channels")
    if st.button("Reset filters", width="stretch"):
        for k in ("f_cat", "f_reg", "f_type", "f_ch"):
            st.session_state[k] = []
        st.session_state["preset"] = "Last 12 months"
        st.rerun()
    return Filters(start, end, tuple(cats), tuple(regs), tuple(types), tuple(chans))


def make_context(fact, dims, f: Filters) -> Context:
    ctx = Context(fact, dims, f)
    return ctx
