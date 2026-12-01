"""Shared UI: CSS, header, cards, selectors and cached analysis loading."""
from __future__ import annotations
import html
import numpy as np
import pandas as pd
import streamlit as st
from . import database, data_loader, pipeline, config, ai_engine
from .config import (APP_NAME, TAGLINE, DISCLAIMER, NAVY, BLUE, GREEN, AMBER, RED, SLATE, STATUS_SYNTH, STATUS_REAL, STATUS_USER)
from .utils import isnan, fmt_num

COLOURS = {"green": GREEN, "blue": BLUE, "amber": AMBER, "red": RED, "slate": SLATE}
SOFT = {"green": "#DCFCE7", "blue": "#DBEAFE", "amber": "#FEF3C7", "red": "#FEE2E2", "slate": "#E2E8F0"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #0B1730; border-right: 1px solid #13244A; }
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebar"] label p { color: #94A3B8 !important; font-size: .78rem; font-weight: 500; }
[data-testid="stSidebarNavLink"] { border-radius: 8px; margin: 1px 0; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #1D4ED8; }
[data-testid="stSidebarNavLink"]:hover { background: #13244A; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #13244A; border-color: #264070; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color: #F1F5F9 !important; }
.cp-brand { font-weight: 700; font-size: 1.25rem; letter-spacing: -.01em; color: #fff; }
.cp-brand b { color: #60A5FA; }
.cp-tag { color: #94A3B8; font-size: .74rem; margin-top: -2px; }
.cp-top { background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 14px 18px; display: flex; flex-wrap: wrap; gap: 8px 28px; align-items: center; margin-bottom: 14px; }
.cp-top .logo { font-weight: 700; font-size: 1.15rem; color: #0B1730; }
.cp-top .logo b { color: #1D4ED8; }
.cp-top .kv { display: flex; flex-direction: column; }
.cp-top .kv span { font-size: .68rem; color: #64748B; }
.cp-top .kv strong { font-size: .92rem; color: #0F172A; font-weight: 600; }
.cp-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .72rem; font-weight: 600; }
.cp-card { background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 14px 16px; height: 100%; }
.cp-kpi .lab { font-size: .74rem; color: #64748B; font-weight: 500; }
.cp-kpi .val { font-size: 1.55rem; font-weight: 700; color: #0F172A; line-height: 1.25; font-family: 'IBM Plex Sans'; }
.cp-kpi .sub { font-size: .74rem; margin-top: 2px; }
.cp-h { font-size: 1.05rem; font-weight: 600; color: #0B1730; margin: 6px 0 8px 0; }
.cp-title { font-size: 1.5rem; font-weight: 700; color: #0B1730; margin: 0 0 2px 0; }
.cp-sub { color: #64748B; font-size: .86rem; margin-bottom: 12px; }
.cp-alert { border: 1px solid #E2E8F0; border-left: 5px solid #94A3B8; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; background: #fff; }
.cp-alert .t { font-weight: 600; font-size: .9rem; color: #0F172A; }
.cp-alert .d { font-size: .82rem; color: #475569; margin-top: 2px; }
.cp-alert .i { font-size: .8rem; color: #1E3A8A; margin-top: 4px; }
.cp-action { border-radius: 12px; padding: 16px 18px; border: 1px solid; }
.cp-action .a { font-size: 1.15rem; font-weight: 700; }
.cp-banner { border-radius: 10px; padding: 8px 14px; font-size: .84rem; margin-bottom: 10px; border: 1px solid; }
.cp-disc { color: #64748B; font-size: .74rem; margin-top: 18px; border-top: 1px solid #E2E8F0; padding-top: 8px; }
.cp-mono { font-family: 'IBM Plex Mono', monospace; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text, colour="slate"):
    return f"<span class='cp-pill' style='background:{SOFT[colour]};color:{COLOURS[colour]}'>{html.escape(str(text))}</span>"


def status_pill(status: str) -> str:
    colour = {STATUS_SYNTH: "amber", STATUS_USER: "blue", STATUS_REAL: "green"}.get(status.split(",")[0].strip(), "slate")
    return pill(status, colour)


# ----------------------------------------------------------------------------- data access
@st.cache_resource(show_spinner=False)
def _bootstrap():
    data_loader.ensure_seeded()
    return True


def bootstrap():
    _bootstrap()
    # make sure DB exists even if cache_resource survived a deleted DB file during dev
    database.init_db()


@st.cache_data(show_spinner="Running financial engines...")
def _analyses(version: str, basis: str, unit: str | None):
    return pipeline.analyze_universe(database.load_financials(), basis, unit)


def companies() -> pd.DataFrame:
    return database.list_companies()


def selection() -> dict:
    """Current sidebar selection (with safe defaults so pages also run standalone)."""
    bootstrap()
    cl = companies()
    with_data = cl[cl["n_rows"] > 0]["name"].tolist()
    default = "Demo Industrial Cement Ltd" if "Demo Industrial Cement Ltd" in with_data else (with_data[0] if with_data else None)
    comp = st.session_state.get("company") or default
    if comp not in cl["name"].values:
        comp = default
    return dict(company=comp, year=st.session_state.get("year"), basis=st.session_state.get("basis"))


def get_context():
    """Returns dict(a, analyses, year, view, peers) or None if the selected company has no data."""
    sel = selection()
    comp = sel["company"]
    if comp is None:
        return None
    fin = database.load_financials(comp)
    if fin.empty:
        return dict(empty=True, company=comp)
    bases = sorted(fin["statement_basis"].unique())
    basis = sel["basis"] if sel["basis"] in bases else bases[0]
    unit = fin[fin["statement_basis"] == basis]["unit"].dropna().iloc[0] if fin["unit"].notna().any() else None
    analyses = _analyses(database.data_version(), basis, unit)
    a = analyses.get(comp)
    if a is None:
        return dict(empty=True, company=comp)
    years = a["years"]
    year = sel["year"] if sel["year"] in years else years[-1]
    view = pipeline.year_view(a, year)
    peers = pipeline.peer_table(analyses, year)
    return dict(empty=False, a=a, analyses=analyses, year=year, view=view, peers=peers, basis=basis)


def sidebar_selectors():
    bootstrap()
    cl = companies()
    st.sidebar.markdown(f"<div class='cp-brand'>Credit<b>Pulse</b> AI</div><div class='cp-tag'>{TAGLINE}</div>", unsafe_allow_html=True)
    st.sidebar.markdown("&nbsp;", unsafe_allow_html=True)
    names = cl["name"].tolist()
    labels = {r["name"]: (r["name"] + ("  (no data)" if r["n_rows"] == 0 else "")) for _, r in cl.iterrows()}
    if "company" not in st.session_state or st.session_state["company"] not in names:
        st.session_state["company"] = "Demo Industrial Cement Ltd" if "Demo Industrial Cement Ltd" in names else names[0]
    st.sidebar.selectbox("Company", names, key="company", format_func=lambda n: labels[n])
    comp = st.session_state["company"]
    fin = database.load_financials(comp)
    if not fin.empty:
        bases = sorted(fin["statement_basis"].unique())
        if len(bases) > 1:
            st.sidebar.selectbox("Statement basis", bases, key="basis")
        else:
            st.session_state["basis"] = bases[0]
        b = st.session_state.get("basis", bases[0])
        yrs = sorted(fin[fin["statement_basis"] == b]["fiscal_year"].unique().tolist())
        if st.session_state.get("year") not in yrs:
            st.session_state["year"] = yrs[-1]
        st.sidebar.selectbox("Financial year", yrs, key="year", format_func=lambda y: f"FY{str(y)[-2:]}")
        st.session_state["last_company"] = comp
    st.sidebar.markdown("---")
    st.sidebar.caption("AI engine: " + ("Gemini connected" if ai_engine.is_configured() else "no API key - rule-based mode"))


# ----------------------------------------------------------------------------- shared components
def header(ctx):
    a, y = ctx["a"], ctx["year"]
    upd = str(a.get("last_updated") or "n.a.")[:10]
    st.markdown(
        f"""<div class='cp-top'><div class='logo'>Credit<b>Pulse</b> AI</div>
        <div class='kv'><span>Company</span><strong>{html.escape(a['company'])}</strong></div>
        <div class='kv'><span>Financial year</span><strong>FY{str(y)[-2:]} ({a['basis']})</strong></div>
        <div class='kv'><span>Industry</span><strong>{html.escape(a['sector'])}</strong></div>
        <div class='kv'><span>Last updated</span><strong>{upd}</strong></div>
        <div class='kv'><span>Unit</span><strong>{html.escape(str(a['unit']))}</strong></div>
        <div class='kv'><span>Data source / status</span><strong>{status_pill(a['data_status'])}</strong></div></div>""",
        unsafe_allow_html=True)
    if STATUS_SYNTH in a["data_status"]:
        st.markdown(f"<div class='cp-banner' style='background:#FEF3C7;border-color:#F59E0B;color:#92400E'>"
                    f"<b>SYNTHETIC DEMO DATA</b> - fictional companies for demonstration. Not real financial information. "
                    f"Upload real statements in <i>Data Management</i>.</div>", unsafe_allow_html=True)


def page_title(title, sub=""):
    st.markdown(f"<div class='cp-title'>{title}</div><div class='cp-sub'>{sub}</div>", unsafe_allow_html=True)


def section(title):
    st.markdown(f"<div class='cp-h'>{title}</div>", unsafe_allow_html=True)


def kpi(label, value, sub="", colour="slate"):
    return (f"<div class='cp-card cp-kpi'><div class='lab'>{html.escape(label)}</div><div class='val'>{value}</div>"
            f"<div class='sub' style='color:{COLOURS[colour]}'>{sub}</div></div>")


def alert_card(row) -> str:
    c = {"High": RED, "Medium": AMBER, "Low": "#60A5FA"}[row["severity"]]
    cur = "" if isnan(row["current"]) else f" current {row['current']:.3g}"
    prev = "" if isnan(row["previous"]) else f", previous {row['previous']:.3g}"
    return (f"<div class='cp-alert' style='border-left-color:{c}'><div class='t'>{html.escape(row['alert'])} "
            f"<span class='cp-pill' style='background:{c}1A;color:{c}'>{row['severity']}</span> "
            f"<span class='cp-pill' style='background:#E2E8F0;color:#334155'>FY{str(row['fiscal_year'])[-2:]}</span></div>"
            f"<div class='d'>{html.escape(str(row['why']))}</div>"
            f"<div class='d'><b>Metric:</b> {html.escape(str(row['metric']))}{cur}{prev}</div>"
            f"<div class='i'><b>Suggested investigation:</b> {html.escape(str(row['investigation']))}</div></div>")


def disclaimer():
    st.markdown(f"<div class='cp-disc'>{DISCLAIMER}</div>", unsafe_allow_html=True)


def require_data():
    """Return a ready context or render an empty state and stop."""
    inject_css()
    ctx = get_context()
    if ctx is None or ctx.get("empty"):
        comp = (ctx or {}).get("company", "this company")
        st.markdown(f"<div class='cp-card'><div class='cp-h'>No financial data for {html.escape(str(comp))} yet</div>"
                    "<div class='cp-sub'>CreditPulse AI never invents figures for real companies. Upload their statements in "
                    "<b>Data Management</b> (CSV / Excel template provided), or switch to the synthetic demo company in the sidebar.</div></div>",
                    unsafe_allow_html=True)
        if st.button("Go to Data Management"):
            st.switch_page("pages/8_Data_Management.py")
        st.stop()
    header(ctx)
    return ctx


def fmt_ratio(v, kind):
    return fmt_num(v, kind)


def chart(fig, key=None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def table(df, **kw):
    st.dataframe(df, hide_index=True, width="stretch", **kw)


def tone(v, good, bad, higher=True):
    """Return a colour name for a value given 'good' and 'bad' anchors."""
    if isnan(v):
        return "slate"
    if higher:
        return "green" if v >= good else "red" if v <= bad else "amber"
    return "green" if v <= good else "red" if v >= bad else "amber"


def _rule_text(kind, a, y, view, peers):
    if kind == "summary":
        return ai_engine.rule_based_summary(a, y, view, peers)
    if kind == "multi_signal":
        sig = view["eq_signals"]
        return (f"**Multi-signal view FY{str(y)[-2:]} (rule-based)**\n\n" +
                ("\n".join(f"- {s}" for s in sig) if sig else "- No earnings-quality warnings triggered this year.") +
                "\n\nWhen several of these appear together (profit up, cash flow down, receivables and debt up) the combination is more "
                "concerning than any single signal. Possible explanations (to verify): looser credit terms, aggressive revenue timing, "
                "or working-capital build funded by borrowing.")
    if kind == "due_diligence":
        return ai_engine.rule_based_questions(a, y, view, peers)
    return ai_engine.rule_based_peer(a, y, view, peers)


def ai_block(kind: str, ctx: dict, title: str, button_label: str = "Generate with Gemini"):
    """Shows rule-based text instantly; if a Gemini key exists, offers an AI-written version (cached per company/year)."""
    a, y, view, peers = ctx["a"], ctx["year"], ctx["view"], ctx["peers"]
    key = f"ai::{kind}::{a['company']}::{y}::{abs(hash(database.data_version())) % 99999}"
    cfg = ai_engine.is_configured()
    if cfg and key in st.session_state:
        text, src = st.session_state[key]
    else:
        text, src = _rule_text(kind, a, y, view, peers), "rule-based"
    cols = st.columns([3.2, 1.6])
    cols[0].markdown(f"<div class='cp-h'>{title}</div>", unsafe_allow_html=True)
    if cfg and cols[1].button(button_label, key=key + "::btn"):
        with st.spinner("Asking Gemini with the structured evidence pack..."):
            st.session_state[key] = ai_engine.ai_or_fallback(kind, a, y, view, peers)
        st.rerun()
    st.markdown(pill("Gemini AI" if src == "gemini" else "Rule-based (no AI call)", "blue" if src == "gemini" else "slate"), unsafe_allow_html=True)
    st.markdown(text)
    if not cfg:
        st.caption("Add GEMINI_API_KEY to .env to enable AI-written interpretation. All numbers are computed by Python either way.")
