"""Optional LLM narration layer for the AI assistant.

The rule-based analytics engine ALWAYS produces the facts. An LLM (if an API key exists) may only rephrase those facts.
Its output is checked: every number it writes must exist in the evidence, otherwise the narrative is discarded and the
rule-based answer is shown. No key => the rule-based answer is shown on its own (and labelled as such).
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable

import pandas as pd

from .config import ANTHROPIC_MODEL, OPENAI_BASE_URL, OPENAI_MODEL

SYSTEM_PROMPT = """You are the analyst inside EcomPulse AI, an e-commerce analytics product (the data is SYNTHETIC demo data).
Rewrite the supplied analysis for a business manager.
Rules:
- Use ONLY the facts and numbers in the JSON. Never invent, estimate or round to a different figure. If something is missing, say so.
- Correlation is not causation: describe reasons as hypotheses ("consistent with", "may"), never as proven causes.
- Output four short sections with these exact headings: Key findings, Supporting evidence, Possible reasons, Recommendations.
- Max 220 words. Plain text, bullets with '-' only. Currency in US dollars."""


def available_provider(override_key: str | None = None, override_provider: str | None = None) -> dict | None:
    if override_key and override_provider in ("anthropic", "openai"):
        return dict(provider=override_provider, key=override_key, model=ANTHROPIC_MODEL if override_provider == "anthropic" else OPENAI_MODEL)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return dict(provider="anthropic", key=os.environ["ANTHROPIC_API_KEY"], model=ANTHROPIC_MODEL)
    if os.environ.get("OPENAI_API_KEY"):
        return dict(provider="openai", key=os.environ["OPENAI_API_KEY"], model=OPENAI_MODEL)
    return None


def evidence_payload(answer, question: str, filters_text: str, max_rows: int = 12) -> dict:
    ev = []
    for name, df in answer.evidence:
        d = df.head(max_rows).copy()
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                d[c] = d[c].dt.strftime("%Y-%m-%d")
        ev.append({"name": name, "rows": json.loads(d.round(4).to_json(orient="records", date_format="iso"))})
    return dict(question=question, filters=filters_text, title=answer.title, findings=answer.findings, evidence=ev,
                candidate_reasons=answer.reasons, candidate_recommendations=answer.recommendations, caveats=answer.caveats)


def _call_anthropic(p: dict, payload: dict) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=p["key"], timeout=45.0)
    msg = client.messages.create(model=p["model"], max_tokens=700, system=SYSTEM_PROMPT,
                                 messages=[{"role": "user", "content": json.dumps(payload, default=str)}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _call_openai(p: dict, payload: dict) -> str:
    import requests
    r = requests.post(f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions", timeout=45,
                      headers={"Authorization": f"Bearer {p['key']}", "Content-Type": "application/json"},
                      json={"model": p["model"], "max_tokens": 700, "temperature": 0.2,
                            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": json.dumps(payload, default=str)}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------------------
# Grounding check: every figure in the narrative must be traceable to the evidence
# ---------------------------------------------------------------------------------------
_NUM = re.compile(r"(?<![\w.])\$?-?\d[\d,]*(?:\.\d+)?\s?(?:%|[KkMmBb](?![a-z]))?")


def _collect_numbers(obj, out: list[float]):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)
    elif isinstance(obj, str):
        for tok in _NUM.findall(obj):
            v = parse_number(tok)
            if v is not None:
                out.append(v)


def parse_number(tok: str) -> float | None:
    t = tok.strip().replace("$", "").replace(",", "")
    mult = 1.0
    if t and t[-1] in "Kk":
        mult, t = 1e3, t[:-1]
    elif t and t[-1] in "Mm":
        mult, t = 1e6, t[:-1]
    elif t and t[-1] in "Bb":
        mult, t = 1e9, t[:-1]
    t = t.replace("%", "").strip()
    try:
        return float(t) * mult
    except ValueError:
        return None


def ungrounded_numbers(text: str, payload: dict, extra_facts: list[float] | None = None) -> list[str]:
    facts: list[float] = list(extra_facts or [])
    _collect_numbers(payload, facts)
    cands = set()
    for v in facts:
        for x in (v, v * 100, v / 100, abs(v), abs(v) * 100):
            cands.add(round(x, 6))
    bad = []
    for tok in _NUM.findall(text):
        raw = tok.strip()
        v = parse_number(raw)
        if v is None:
            continue
        is_plain_small_int = re.fullmatch(r"\d{1,2}", raw) is not None            # list numbering, "3 products", etc.
        if is_plain_small_int or (1900 <= v <= 2100 and re.fullmatch(r"\d{4}", raw)):
            continue
        # tolerance: reported figures are usually rounded to 1 decimal / 3 significant digits
        ok = any(abs(abs(v) - abs(c)) <= max(0.051, 0.006 * abs(c)) for c in cands)
        if not ok:
            bad.append(raw)
    return bad


def narrate(answer, question: str, filters_text: str, provider: dict | None, caller: Callable[[dict, dict], str] | None = None) -> tuple[str | None, str]:
    """Return (narrative or None, status note). `caller` is injectable for tests."""
    if provider is None:
        return None, "No LLM API key configured - showing the rule-based analytics answer (all figures computed directly from the data)."
    payload = evidence_payload(answer, question, filters_text)
    fn = caller or (_call_anthropic if provider["provider"] == "anthropic" else _call_openai)
    try:
        text = fn(provider, payload)
    except Exception as e:  # network, auth, quota ...
        return None, f"LLM call failed ({type(e).__name__}); showing the rule-based answer instead."
    if not text or len(text.strip()) < 40:
        return None, "LLM returned an empty answer; showing the rule-based answer instead."
    bad = ungrounded_numbers(text, payload, answer.facts)
    if bad:
        return None, ("LLM narrative discarded because it contained figures that are not in the data "
                      f"({', '.join(bad[:5])}); showing the rule-based answer instead.")
    return text.strip(), f"Narrative written by {provider['provider']} ({provider['model']}); every figure verified against the computed evidence."
