import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, visualizations as viz
from modules.altman_model import MODELS, zone
from modules.utils import fmt_num, isnan

ctx = ui.require_data()
a, y, view = ctx["a"], ctx["year"], ctx["view"]
z, r, eq = a["altman"], a["ratios"], a["eq"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("Financial Distress & Credit Risk", f"Altman Z-score, credit indicators and historical deterioration - {a['company']} - {fy}.")

t1, t2, t3 = st.tabs(["Altman Z-Score", "Credit indicators", "Deterioration & trend"])
with t1:
    mk = z.at[y, "model"]
    zv, zn = z.at[y, "Z"], z.at[y, "zone"]
    colour = {"Safe": "green", "Grey": "amber", "Distress": "red"}.get(zn, "slate")
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.markdown(ui.kpi(f"Z-score {fy}", fmt_num(zv, "ratio"), zn + " zone", colour), unsafe_allow_html=True)
    c2.markdown(ui.kpi("Thresholds", f"{z.at[y, 'distress_threshold']} / {z.at[y, 'safe_threshold']}", "distress below / safe above", "slate"), unsafe_allow_html=True)
    c3.markdown(f"<div class='cp-card'><b>Model used:</b> {z.at[y, 'model_name']}<br><span style='font-size:.84rem;color:#475569'>"
                f"Chosen from the company's classification (<i>{a['sector_type'].replace('_', ' ')}</i>) and data availability: the original public-company model needs market "
                f"capitalisation; Z' is used for manufacturers without market data; Z'' (emerging-market form) for non-manufacturers. "
                f"The same model is used for every year so the trend is like-for-like.</span></div>", unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.altman_chart(z), key="alt1")
    with g2:
        tbl = z[["X1", "X2", "X3", "X4", "X5", "Z", "zone"]].copy()
        tbl.index = [f"FY{str(i)[-2:]}" for i in tbl.index]
        st.dataframe(tbl.round(3), width="stretch")
        st.caption("X1 working capital/TA - X2 retained earnings/TA - X3 EBIT/TA - X4 equity value/total liabilities - X5 sales/TA.")
    st.warning("Altman Z-scores were calibrated on US firms of a specific era. A 'Safe' reading does not offset deteriorating cash flow - "
               "read it together with the other pages.")
with t2:
    ci = view["credit_indicators"]
    show = pd.DataFrame({"Indicator": ci["indicator"], "Value": [fmt_num(v, k, 2) for v, k in zip(ci["value"], ci["kind"])],
                         "Status": ci["status"], "Rule": ci["rule"]})
    def paint(v):
        return {"Green": "background-color:#DCFCE7;color:#166534", "Amber": "background-color:#FEF3C7;color:#92400E", "Red": "background-color:#FEE2E2;color:#991B1B"}.get(v, "")
    st.dataframe(show.style.map(paint, subset=["Status"]), hide_index=True, width="stretch")
    k = st.columns(3)
    k[0].markdown(ui.kpi("Free cash flow", fmt_num(a["raw"].at[y, "fcf"], "amt", 0), a["unit"], ui.tone(a["raw"].at[y, "fcf"], 0.0001, -0.0001)), unsafe_allow_html=True)
    k[1].markdown(ui.kpi("Net debt", fmt_num(r.at[y, "net_debt"], "amt", 0), "debt minus cash", "slate"), unsafe_allow_html=True)
    k[2].markdown(ui.kpi("Short-term debt share", fmt_num(r.at[y, "short_term_debt_share"], "pct"), "refinancing exposure", ui.tone(r.at[y, "short_term_debt_share"], 0.30, 0.45, higher=False)), unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.debt_vs_cash(a["raw"]), key="cr1")
    with g2: ui.chart(viz.line_chart(r, {"cash_to_debt": "Cash / debt"}, "Cash cover of debt", pct=True), key="cr2")
with t3:
    ui.section(f"Deterioration signals (FY{str(max(a['years'][0], y - 2))[-2:]} to {fy})")
    sigs = view["deterioration"]
    n = sum(1 for s in sigs if s["flag"])
    st.markdown(ui.pill(f"{n} of {len(sigs)} signals flagged", "red" if n >= 3 else "amber" if n >= 1 else "green"), unsafe_allow_html=True)
    for s in sigs:
        c = "#B91C1C" if s["flag"] else "#15803D"
        st.markdown(f"<div class='cp-alert' style='border-left-color:{c}'><div class='t'>{s['signal']} - "
                    f"<span style='color:{c}'>{'Deteriorating' if s['flag'] else 'Stable / improving'}</span></div><div class='d'>{s['evidence']}</div></div>", unsafe_allow_html=True)
    tr = a["fics_trend"]
    cs = (0.6 * tr["Financial Stability"] + 0.4 * tr["Cash Flow Sustainability"]).rename("credit_strength")
    d = pd.DataFrame({"credit_strength": cs, "Financial Stability": tr["Financial Stability"], "Cash Flow Sustainability": tr["Cash Flow Sustainability"]})
    ui.chart(viz.line_chart(d, {"credit_strength": "Credit strength (0.6 stability + 0.4 cash-flow)", "Financial Stability": "Financial stability", "Cash Flow Sustainability": "Cash-flow sustainability"},
                            "Historical credit-risk trend (higher = stronger)", height=320), key="cr3")
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.line_chart(r, {"interest_coverage": "Interest coverage"}, "Interest coverage (x)"), key="cr4")
    with g2: ui.chart(viz.line_chart(eq, {"cfo_to_debt": "CFO / total debt"}, "CFO / total debt"), key="cr5")
    st.caption("Credit strength = 0.6 x Financial Stability + 0.4 x Cash-Flow Sustainability (both FICS components). It is an illustrative composite, not a rating.")
ui.disclaimer()
