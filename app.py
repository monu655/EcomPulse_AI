"""EcomPulse AI - Intelligent E-commerce Analytics Platform (Streamlit entry point).

Run:  streamlit run app.py
All data shown is SYNTHETIC demo data.
"""
from __future__ import annotations

import importlib
import traceback

import streamlit as st

st.set_page_config(page_title="EcomPulse AI", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

from ecompulse import db, state, ui  # noqa: E402
from ecompulse.config import DATASET_LABEL, DB_PATH  # noqa: E402

PAGES = {
    "Executive Dashboard": "executive",
    "Customer Analytics": "customers",
    "Product & Sales": "products",
    "Marketing": "marketing",
    "AI Assistant": "assistant_page",
    "Predictive Analytics": "predictive",
    "Data & EDA": "data_eda",
    "Reports & Exports": "reports_page",
    "Docs & Methods": "docs",
}


def bootstrap_database() -> bool:
    """First run: build raw data + database automatically so the app never starts empty."""
    if db.db_exists():
        return True
    st.markdown("### Setting up EcomPulse AI for the first time")
    with st.spinner("Generating synthetic data and building the database (about 30-60 seconds)..."):
        try:
            from ecompulse import generate_data, pipeline
            generate_data.generate()
            pipeline.build_database()
        except Exception as e:  # pragma: no cover
            st.error(f"Automatic setup failed: {e}")
            st.code("python -m ecompulse.generate_data\npython -m ecompulse.pipeline")
            return False
    st.rerun()
    return True


def main():
    st.session_state.setdefault("theme", "light")
    ui.inject_css()
    if not bootstrap_database():
        st.stop()
    version = db.db_version()
    try:
        fact, dims = state.load_data(version)
    except Exception as e:
        st.error("Could not load the database.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        st.stop()

    with st.sidebar:
        st.markdown('<div class="ep-brand"><div class="ep-logo">E</div><div><b>EcomPulse AI</b><small>E-commerce analytics</small></div></div>', unsafe_allow_html=True)
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
        f = state.sidebar_filters(fact, dims)
        st.markdown('<div class="ep-side-h">Appearance</div>', unsafe_allow_html=True)
        dark = st.toggle("Dark theme", value=st.session_state["theme"] == "dark", key="dark_toggle")
        new_theme = "dark" if dark else "light"
        if new_theme != st.session_state["theme"]:
            st.session_state["theme"] = new_theme
            st.rerun()
        st.markdown('<div class="ep-side-h">Data</div>', unsafe_allow_html=True)
        st.markdown('<span class="ep-badge syn">SYNTHETIC DATA</span>', unsafe_allow_html=True)
        st.caption(f"Data to {fact['order_date'].max():%d %b %Y} · {fact['order_id'].nunique():,} orders")

    st.markdown(f'<div style="margin-bottom:6px"><span class="ep-badge syn">SYNTHETIC DEMO DATA</span><span class="ep-sub">{ui.esc(DATASET_LABEL)}</span></div>', unsafe_allow_html=True)
    if f is None:
        st.stop()
    ctx = state.make_context(fact, dims, f)
    st.session_state["_version"] = version
    try:
        mod = importlib.import_module(f"ecompulse.pages.{PAGES[page]}")
        mod.render(ctx, version)
    except Exception as e:
        st.error(f"Something went wrong while rendering **{page}**. The rest of the app still works.")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


main()
