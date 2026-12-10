"""Module 6 - AI Business Intelligence Assistant."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import assistant as AS
from .. import llm, state, ui
from ..core import Filters


def _build_context(ctx, version, question: str) -> AS.Context:
    intent = AS.classify(question)
    c = AS.Context(ctx.fact, ctx.dims, ctx.f)
    if intent in ("forecast", "improve"):
        c.forecast = state.cached_forecast(version, ctx.f.key())
    if intent in ("at_risk",):
        c.churn = state.cached_churn(version)
    return c


def _render_answer(a: AS.Answer, narrative: str | None, status: str, key: str):
    if narrative:
        st.markdown(narrative)
        st.caption(status)
        with st.expander("Rule-based analysis (source of every figure)"):
            _structured(a, key)
    else:
        _structured(a, key)
        st.caption(status)


def _structured(a: AS.Answer, key: str):
    st.markdown(f"**{a.title}**")
    for head, items in (("Key findings", a.findings), ("Possible reasons (hypotheses, not proven causes)", a.reasons), ("Recommendations", a.recommendations)):
        if items:
            st.markdown(f"**{head}**")
            st.markdown("\n".join(f"- {x}" for x in items))
    if a.evidence:
        with st.expander(f"Supporting numerical evidence ({len(a.evidence)} table{'s' if len(a.evidence) != 1 else ''})", expanded=True):
            for i, (name, df) in enumerate(a.evidence):
                st.markdown(f"<div class='ep-cap'><b>{ui.esc(name)}</b></div>", unsafe_allow_html=True)
                fm = {}
                for c in df.columns:
                    lc = str(c).lower()
                    if any(w in lc for w in ("rate", "share", "margin", "roi", "pct", "prob")) and df[c].dtype.kind == "f" and df[c].abs().max() <= 5:
                        fm[c] = "pct"
                    elif any(w in lc for w in ("revenue", "profit", "spend", "usd", "value", "change", "current", "previous", "aov", "monthly_rev", "monetary", "at_risk")) and df[c].dtype.kind in "fi" and "pct" not in lc:
                        fm[c] = "usd"
                ui.df_show(df, fm)
    if a.caveats:
        st.caption(" · ".join(a.caveats))


def render(ctx, version):
    ui.page_header("AI Business Intelligence Assistant", "Ask a business question. Answers are computed from the data under your current filters - figures are never invented.")
    st.session_state.setdefault("chat", [])
    prov = None
    with st.expander("Language-model settings (optional)"):
        st.markdown("Without a key the assistant answers with its built-in analytics engine (always grounded in the data). With a key, an LLM rewrites the analysis in natural language; "
                    "**every number it writes is checked against the computed evidence** and the narrative is discarded if anything cannot be traced.")
        c1, c2 = st.columns([1, 2])
        provider = c1.selectbox("Provider", ["Auto (environment variables)", "anthropic", "openai"], key="llm_provider")
        key = c2.text_input("API key (kept only in this browser session)", type="password", key="llm_key", placeholder="sk-...")
        if provider == "Auto (environment variables)":
            prov = llm.available_provider()
        elif key:
            prov = llm.available_provider(key, provider)
        st.markdown("Status: " + (f"**LLM narration on** ({prov['provider']}, {prov['model']})" if prov else "**rule-based engine only** (no API key configured)"))

    st.markdown("<div class='ep-cap'>Try one of these:</div>", unsafe_allow_html=True)
    cols = st.columns(4)
    clicked = None
    for i, q in enumerate(AS.SUGGESTED):
        if cols[i % 4].button(q, key=f"sugg_{i}", width="stretch"):
            clicked = q
    typed = st.chat_input("Ask about sales, products, customers, categories, marketing, inventory or the outlook...")
    question = clicked or typed

    if st.session_state["chat"] and st.button("Clear conversation", key="chat_clear"):
        st.session_state["chat"] = []
        st.rerun()

    if question:
        with st.spinner("Analysing the filtered data..."):
            try:
                c = _build_context(ctx, version, question)
                a = AS.answer(question, c)
                narrative, status = llm.narrate(a, question, ctx.f.describe(), prov)
                st.session_state["chat"].append(dict(q=question, a=a, narrative=narrative, status=status, scope=ctx.f.describe()))
            except Exception as e:  # keep the chat usable
                st.session_state["chat"].append(dict(q=question, a=None, error=str(e)))

    if not st.session_state["chat"]:
        ui.empty_state("Ask your first question", "For example: \"Why did sales decrease this month?\" - the assistant compares your selected period with the previous one and explains what moved.")
    for i, m in enumerate(st.session_state["chat"]):
        with st.chat_message("user"):
            st.markdown(m["q"])
        with st.chat_message("assistant"):
            if m.get("a") is None:
                st.error(f"Sorry, I could not analyse that: {m.get('error')}")
            else:
                st.caption(f"Scope used: {m['scope']}")
                _render_answer(m["a"], m["narrative"], m["status"], f"c{i}")
    # remember the latest answer for the report page
    ok = [m for m in st.session_state["chat"] if m.get("a") is not None]
    st.session_state["latest_answer_text"] = AS.to_text(ok[-1]["a"]) if ok else None
