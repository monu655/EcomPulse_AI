"""UI building blocks: theme CSS (light / dark), KPI cards, Plotly styling, empty / error states."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Validated categorical palette (fixed order, never cycled) - light / dark steps of the same hues.
CAT = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
THEMES = {
    "light": dict(bg="#F4F6F9", surface="#FFFFFF", surface2="#F8FAFC", border="#E3E8EF", text="#0F172A", text2="#475569", text3="#64748B",
                  primary="#257de0", primary_soft="#E8F1FC", good="#0F7B3F", bad="#C2362E", warn="#B45309", grid="#E8ECF2", sidebar="#FFFFFF",
                  shadow="0 1px 2px rgba(15,23,42,.05), 0 4px 14px rgba(15,23,42,.04)", seq=["#E3EEFB", "#9CC4F2", "#257de0", "#0E4C94"]),
    "dark": dict(bg="#0E1116", surface="#191919", surface2="#202226", border="#2B2F36", text="#EFEFEF", text2="#B4BAC4", text3="#9C9C9C",
                 primary="#338ced", primary_soft="#16283B", good="#3DCB6B", bad="#F27B7C", warn="#E3A33B", grid="#2A2E35", sidebar="#13161B",
                 shadow="0 1px 2px rgba(0,0,0,.4)", seq=["#1B2A3C", "#245C99", "#338ced", "#A9D0F7"]),
}


def theme() -> dict:
    return THEMES[st.session_state.get("theme", "light")]


def theme_name() -> str:
    return st.session_state.get("theme", "light")


def colors() -> list[str]:
    return CAT[theme_name()]


def inject_css():
    t = theme()
    dark = theme_name() == "dark"
    # The dataframe grid is a canvas that ignores CSS colours, so in dark mode it is inverted (hue-preserving).
    dark_css = '[data-testid="stDataFrame"] { filter: invert(.92) hue-rotate(180deg); border-color: var(--border); }' if dark else ""
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {{ --bg:{t['bg']}; --surface:{t['surface']}; --surface2:{t['surface2']}; --border:{t['border']}; --text:{t['text']}; --text2:{t['text2']};
        --text3:{t['text3']}; --primary:{t['primary']}; --primary-soft:{t['primary_soft']}; --good:{t['good']}; --bad:{t['bad']}; --warn:{t['warn']};
        --shadow:{t['shadow']}; }}
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{ font-family:'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif !important; }}
.stApp {{ background: var(--bg); color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{ display:flex !important; visibility:visible !important; opacity:1 !important; }}
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], footer, #MainMenu {{ display:none !important; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1480px; }}
h1,h2,h3,h4,h5,p,li,span,label,div {{ color: inherit; }}
h1 {{ font-size: 1.55rem !important; font-weight: 700 !important; letter-spacing:-.02em; margin-bottom:.1rem; }}
h2, h3 {{ font-weight:600 !important; letter-spacing:-.01em; }}
[data-testid="stSidebar"] {{ background: {t['sidebar']}; border-right: 1px solid var(--border); }}
[data-testid="stSidebar"] * {{ color: var(--text); }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
[data-testid="stSidebarUserContent"] {{ padding-top: .6rem; }}
/* inputs */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stDateInput > div > div, .stTextInput > div > div, .stTextArea textarea, .stNumberInput > div > div {{
    background: var(--surface) !important; border-color: var(--border) !important; color: var(--text) !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] div, input, textarea {{ color: var(--text) !important; }}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, div[data-baseweb="menu"] {{ background: var(--surface) !important; color: var(--text) !important; }}
div[data-baseweb="popover"] li:hover {{ background: var(--primary-soft) !important; }}
span[data-baseweb="tag"] {{ background: var(--primary-soft) !important; }}
span[data-baseweb="tag"] span {{ color: var(--primary) !important; }}
[data-testid="stWidgetLabel"] p {{ color: var(--text2) !important; font-size:.74rem !important; font-weight:600 !important; text-transform: uppercase; letter-spacing:.05em; }}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {{ display:none; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{ padding: 8px 12px; border-radius: 9px; cursor:pointer; margin:0; width:100%; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: var(--primary-soft); }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display:none; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size:.9rem !important; font-weight:500 !important; text-transform:none !important; letter-spacing:0 !important; color: var(--text2) !important; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{ background: var(--primary-soft); }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color: var(--primary) !important; font-weight:600 !important; }}
/* buttons */
.stButton > button, .stDownloadButton > button {{ background: var(--surface); color: var(--text); border:1px solid var(--border); border-radius: 9px; font-weight:600; padding:.45rem .9rem; box-shadow: var(--shadow); }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--primary); color: var(--primary); }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{ background: var(--primary); color:#fff; border-color: var(--primary); }}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.08); color:#fff; }}
/* tabs */
[data-testid="stTabs"] [role="tablist"], .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--border); }}
[data-testid="stTab"], .stTabs [data-baseweb="tab"] {{ background: transparent !important; color: var(--text2) !important; font-weight:600; }}
[data-testid="stTab"] p {{ color: inherit !important; }}
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p, .stTabs [aria-selected="true"] {{ color: var(--primary) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--primary) !important; }}
/* react-aria form controls (selectbox / multiselect / inputs) */
[data-testid="stSelectbox"] [class*="ComboBox"] > div, [data-testid="stMultiSelect"] [class*="ComboBox"] > div,
[data-testid="stSelectbox"] [class*="ComboBox"] > div > div, [data-testid="stMultiSelect"] [class*="ComboBox"] > div > div,
[data-testid="stDateInput"] [class*="react-aria"] > div, [data-testid="stTextInput"] [class*="react-aria"] > div, [data-testid="stNumberInput"] [class*="react-aria"] > div,
[data-testid="stTextInput"] div:has(> input), [data-testid="stNumberInput"] div:has(> input), [data-testid="stDateInput"] div:has(> input) {{
    background-color: var(--surface) !important; border-color: var(--border) !important; color: var(--text) !important; }}
[data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input,
[data-testid="stSelectbox"] [class*="ComboBox"] *, [data-testid="stMultiSelect"] [class*="ComboBox"] * {{ color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }}
[data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg {{ fill: var(--text3) !important; }}
[data-testid="stElementToolbarButtonContainer"] {{ background: var(--surface) !important; }}
[data-testid="stTextArea"] textarea {{ background: var(--surface) !important; color: var(--text) !important; }}
/* tables / dataframes */
[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
[data-testid="stExpander"] {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }}
[data-testid="stExpander"] summary p {{ font-weight:600; }}
[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid var(--border); background: var(--surface); }}
[data-testid="stChatMessage"] {{ background: var(--surface); border:1px solid var(--border); border-radius: 12px; }}
[data-testid="stChatInput"] {{ background: var(--surface); }}
[data-testid="stMetric"] {{ background: var(--surface); border:1px solid var(--border); border-radius:12px; padding:12px 14px; }}
/* cards */
.ep-card {{ background: var(--surface); border:1px solid var(--border); border-radius: 14px; padding: 16px 18px; box-shadow: var(--shadow); }}
.ep-kpi {{ background: var(--surface); border:1px solid var(--border); border-radius: 14px; padding: 14px 16px 10px; box-shadow: var(--shadow); height:100%; }}
.ep-kpi .lab {{ font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; color: var(--text3); }}
.ep-kpi .val {{ font-size:1.65rem; font-weight:700; letter-spacing:-.02em; margin-top:2px; line-height:1.15; }}
.ep-kpi .row {{ display:flex; align-items:center; justify-content:space-between; gap:8px; margin-top:6px; min-height:24px; }}
.ep-chip {{ font-size:.74rem; font-weight:600; padding:2px 8px; border-radius:99px; white-space:nowrap; }}
.ep-chip.up {{ color: var(--good); background: color-mix(in srgb, var(--good) 13%, transparent); }}
.ep-chip.down {{ color: var(--bad); background: color-mix(in srgb, var(--bad) 13%, transparent); }}
.ep-chip.flat {{ color: var(--text3); background: var(--surface2); }}
.ep-sub {{ font-size:.72rem; color: var(--text3); }}
.ep-title {{ font-size:1.02rem; font-weight:600; margin: 4px 0 2px; }}
.ep-cap {{ font-size:.82rem; color: var(--text3); margin-bottom: 6px; }}
.ep-badge {{ display:inline-block; font-size:.7rem; font-weight:700; letter-spacing:.04em; padding:2px 8px; border-radius:6px; margin-right:6px; }}
.ep-badge.syn {{ color: var(--warn); background: color-mix(in srgb, var(--warn) 14%, transparent); }}
.ep-badge.real {{ color: var(--good); background: color-mix(in srgb, var(--good) 14%, transparent); }}
.ep-badge.sim {{ color: #8B5CF6; background: rgba(139,92,246,.14); }}
.ep-empty {{ text-align:center; padding: 46px 20px; background: var(--surface); border:1px dashed var(--border); border-radius:14px; }}
.ep-empty h3 {{ margin:.2rem 0 .3rem; }}
.ep-empty p {{ color: var(--text3); margin:0; }}
.ep-brand {{ display:flex; align-items:center; gap:11px; margin: -3.5rem 0 14px 0; padding: 0 2px; position:relative; z-index:1; width: calc(100% - 44px); }}
.ep-logo {{ width:40px; height:40px; flex:none; filter: drop-shadow(0 3px 8px rgba(80,90,230,.35)); }}
.ep-wm {{ line-height:1.1; min-width:0; }}
.ep-name {{ font-size:1.18rem; font-weight:800; letter-spacing:-.025em; color: var(--text); white-space:nowrap; }}
.ep-name em {{ font-style:normal; background: linear-gradient(90deg,#2f8cf0,#6a4ce2); -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent; }}
.ep-name i {{ font-style:normal; font-size:.6rem; font-weight:800; letter-spacing:.04em; color:#fff; -webkit-text-fill-color:#fff; background: linear-gradient(135deg,#2f8cf0,#6a4ce2); padding: 2px 5px; border-radius:5px; margin-left:5px; vertical-align: .22em; }}
.ep-wm small {{ display:block; color: var(--text3); font-size:.68rem; margin-top:3px; letter-spacing:.01em; }}
.ep-side-h {{ font-size:.68rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color: var(--text3); margin: 14px 0 4px 4px; }}
.ep-insight {{ border-left: 3px solid var(--primary); background: var(--surface); border-radius: 0 10px 10px 0; padding: 10px 14px; margin: 6px 0; border-top:1px solid var(--border); border-right:1px solid var(--border); border-bottom:1px solid var(--border); font-size:.9rem; }}
.ep-insight b {{ color: var(--text); }}
.ep-scroll-x {{ overflow-x:auto; }}
[data-testid="stRadio"] label[data-testid="stRadioOption"] p, [data-testid="stCheckbox"] label p, [data-testid="stToggle"] label p {{ color: var(--text) !important; }}
{dark_css}
@media (max-width: 900px) {{ .block-container {{ padding-left: .8rem; padding-right: .8rem; }} .ep-kpi .val {{ font-size:1.3rem; }} }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def spark_svg(vals: list[float], color: str, w: int = 92, h: int = 28) -> str:
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{i * (w - 2) / (len(v) - 1) + 1:.1f},{h - 3 - (x - lo) / rng * (h - 6):.1f}" for i, x in enumerate(v))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true"><polyline fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{pts}"/></svg>')


def kpi_card(label: str, value: str, delta: float | None = None, spark: list[float] | None = None, sub: str | None = None,
             invert: bool = False, delta_fmt: str = "pct", help_text: str | None = None):
    """delta: fractional change (0.12 = +12%) or points when delta_fmt == 'pts'. invert=True means 'down is good'."""
    if delta is None:
        chip = ""                      # not applicable: show no chip at all
    elif not np.isfinite(delta):
        chip = '<span class="ep-chip flat">no prior period</span>'
    else:
        good = (delta > 0) != invert
        cls = "flat" if abs(delta) < (0.0005 if delta_fmt == "pct" else 0.05) else ("up" if good else "down")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        txt = f"{delta * 100:+.1f}%" if delta_fmt == "pct" else f"{delta:+.1f} pts"
        chip = f'<span class="ep-chip {cls}">{arrow} {txt}</span>'
    sp = spark_svg(spark or [], colors()[0])
    title = f' title="{esc(help_text)}"' if help_text else ""
    st.markdown(f'<div class="ep-kpi"{title}><div class="lab">{esc(label)}</div><div class="val">{esc(value)}</div>'
                f'<div class="row">{chip}<span>{sp}</span></div>{f"<div class=ep-sub>{esc(sub)}</div>" if sub else ""}</div>', unsafe_allow_html=True)


def section(title: str, caption: str | None = None, badge: str | None = None):
    b = ""
    if badge:
        kind = {"synthetic": ("syn", "SYNTHETIC"), "simulated": ("sim", "SIMULATED"), "derived": ("real", "DERIVED FROM ORDERS")}.get(badge, ("syn", badge.upper()))
        b = f'<span class="ep-badge {kind[0]}">{kind[1]}</span>'
    st.markdown(f'<div class="ep-title">{b}{esc(title)}</div>' + (f'<div class="ep-cap">{esc(caption)}</div>' if caption else ""), unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    st.markdown(f"# {title}")
    st.markdown(f'<div class="ep-cap" style="margin-bottom:14px">{esc(subtitle)}</div>', unsafe_allow_html=True)


def empty_state(title: str = "No data for this selection", hint: str = "Widen the date range or clear some filters."):
    st.markdown(f'<div class="ep-empty"><div style="font-size:2rem">🗂️</div><h3>{esc(title)}</h3><p>{esc(hint)}</p></div>', unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="ep-insight">{text}</div>', unsafe_allow_html=True)


def note(text: str):
    st.markdown(f'<div class="ep-cap">{esc(text)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Plotly styling
# --------------------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 340, legend: bool | None = None, yfmt: str | None = None, xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    t = theme()
    n_traces = len(fig.data)
    show_leg = legend if legend is not None else n_traces > 1
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=t["text2"]), colorway=colors(), showlegend=show_leg,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=t["text2"])),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["border"], font=dict(color=t["text"], size=12)), hovermode="x unified" if n_traces > 1 else "closest",
        title=None, bargap=.28)
    fig.update_xaxes(showgrid=False, linecolor=t["border"], tickfont=dict(color=t["text3"]), title=xtitle, zeroline=False)
    fig.update_yaxes(gridcolor=t["grid"], gridwidth=1, zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=t["text3"]), title=ytitle,
                     tickformat=yfmt)
    return fig


def show(fig: go.Figure, key: str, height: int = 340, **kw):
    style_fig(fig, height=height, **kw)
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2, "filename": key}})


def seq_scale() -> list[list]:
    s = theme()["seq"]
    return [[i / (len(s) - 1), c] for i, c in enumerate(s)]


def diverging_scale() -> list[list]:
    dark = theme_name() == "dark"
    neutral = "#2A2E35" if dark else "#F1F3F6"
    return [[0, colors()[1]], [.5, neutral], [1, colors()[0]]]


def df_show(df: pd.DataFrame, formats: dict | None = None, height: int | None = None, key: str | None = None):
    d = df.copy()
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
    cfg = {}
    for col, kind in (formats or {}).items():
        if col not in d.columns:
            continue
        fm = {"usd": "$%,.0f", "usd2": "$%,.2f", "pct": "%.1f%%", "int": "%,d", "num1": "%.1f", "num2": "%.2f"}.get(kind, kind)
        if kind == "pct":
            d[col] = d[col] * 100
        if kind == "int":
            d[col] = d[col].round().astype("Int64")
        cfg[col] = st.column_config.NumberColumn(format=fm)
    kw = dict(width="stretch", hide_index=True, column_config=cfg, height=height if height else "auto")
    if key:
        kw["key"] = key
    st.dataframe(d, **kw)