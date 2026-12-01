import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from modules import ui, visualizations as viz
from modules.earnings_quality import EQ_SPEC
from modules.utils import fmt_num, isnan

ctx = ui.require_data()
a, y = ctx["a"], ctx["year"]
eq, raw, r = a["eq"], a["raw"], a["ratios"]
fy = f"FY{str(y)[-2:]}"
res = a["eq_scores"][y]
ui.page_title("Cash Flow & Earnings Quality", f"Are reported profits backed by cash? {a['company']} - {fy}.")

score = res["score"]
colour = "slate" if isnan(score) else "green" if score >= 70 else "blue" if score >= 55 else "amber" if score >= 40 else "red"
c1, c2 = st.columns([1, 2])
with c1:
    st.markdown("<div class='cp-card'>", unsafe_allow_html=True)
    ui.section("Earnings Quality Score")
    ui.chart(viz.fics_gauge(score, colour, height=220), key="eq_g")
    st.markdown(f"{ui.pill('Completeness ' + format(res['completeness'], '.0%'), 'slate')}", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
with c2:
    trend = pd.DataFrame({"eq": {yy: v["score"] for yy, v in a["eq_scores"].items()}})
    trend["fics"] = trend["eq"]
    trend["completeness"] = pd.Series({yy: v["completeness"] for yy, v in a["eq_scores"].items()})
    ui.chart(viz.fics_trend(trend.assign(fics=trend["eq"])).update_layout(title="Earnings Quality Score trend"), key="eq_t")

k = st.columns(6)
tiles = [("Cash conversion (CFO/NP)", fmt_num(eq.at[y, "cash_conversion"], "x"), ui.tone(eq.at[y, "cash_conversion"], 1.0, 0.7)),
         ("Free cash flow", fmt_num(eq.at[y, "fcf"], "amt", 0), ui.tone(eq.at[y, "fcf"], 0.0001, -0.0001)),
         ("Accrual ratio", fmt_num(eq.at[y, "accrual_ratio"], "ratio"), ui.tone(eq.at[y, "accrual_ratio"], 0.0, 0.05, higher=False)),
         ("CFO / total debt", fmt_num(eq.at[y, "cfo_to_debt"], "ratio"), ui.tone(eq.at[y, "cfo_to_debt"], 0.25, 0.10)),
         ("Receivables vs revenue growth", fmt_num(eq.at[y, "recv_divergence"], "pct"), ui.tone(eq.at[y, "recv_divergence"], 0.0, 0.12, higher=False)),
         ("Cash conversion cycle", fmt_num(eq.at[y, "ccc"], "days"), ui.tone(eq.at[y, "ccc_change"], 0, 10, higher=False))]
for col, (lab, val, tn) in zip(k, tiles):
    col.markdown(ui.kpi(lab, val, "", tn), unsafe_allow_html=True)

st.markdown("")
t1, t2, t3 = st.tabs(["Charts", "Scoring methodology", "Metric history"])
with t1:
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.profit_vs_cfo(raw), key="c1")
    with g2: ui.chart(viz.line_chart(eq, {"cash_conversion": "CFO / net profit"}, "Cash conversion ratio (x)", thresholds={"1.0x": (1.0, "#15803D")}), key="c2")
    g3, g4 = st.columns(2)
    with g3: ui.chart(viz.line_chart(eq, {"net_profit_growth": "Net profit growth", "cfo_growth": "CFO growth"}, "Profit growth vs cash-flow growth", pct=True), key="c3")
    with g4: ui.chart(viz.line_chart(eq, {"receivables_growth": "Receivables growth", "inventories_growth": "Inventory growth", "revenue_growth": "Revenue growth"}, "Working-capital growth vs revenue", pct=True), key="c4")
    g5, g6 = st.columns(2)
    with g5: ui.chart(viz.line_chart(eq, {"accrual_ratio": "Accrual ratio"}, "Accrual ratio"), key="c5")
    with g6: ui.chart(viz.line_chart(r, {"ccc": "Cash conversion cycle"}, "Cash conversion cycle (days)"), key="c6")
with t2:
    st.markdown("Each sub-metric is scored **linearly** between a *bad* anchor (0 points) and a *good* anchor (100 points). "
                "Missing metrics are excluded and remaining weights re-normalised, so missing data neither helps nor hurts the score.")
    det = pd.DataFrame(res["details"])
    show = pd.DataFrame({
        "Metric": det["name"], "Value": [fmt_num(v, "ratio", 3) for v in det["value"]],
        "0 pts at": det["bad"], "100 pts at": det["good"], "Weight": det["weight"],
        "Sub-score": [fmt_num(v, "score") for v in det["score"]],
        "Points contributed": [fmt_num(v, "score") for v in det["contribution"]],
        "Why it matters": det["note"]})
    ui.table(show)
    fig = go.Figure(go.Bar(x=det["name"], y=det["contribution"].fillna(0), marker_color="#1D4ED8"))
    fig.update_layout(title="Points contributed to the Earnings Quality Score", height=300, template="plotly_white", margin=dict(l=10, r=10, t=44, b=10))
    ui.chart(fig, key="eq_contrib")
with t3:
    h = eq[["cash_conversion", "fcf", "accrual_ratio", "cfo_to_debt", "recv_divergence", "inv_divergence", "ccc", "profit_cfo_gap"]].T
    h.columns = [f"FY{str(c)[-2:]}" for c in h.columns]
    st.dataframe(h.round(3), width="stretch")

st.markdown("")
l, rr = st.columns([1, 1.2])
with l:
    ui.section(f"Earnings-quality signals detected ({fy})")
    sig = ctx["view"]["eq_signals"]
    if sig:
        for s in sig:
            st.markdown(f"<div class='cp-alert' style='border-left-color:#D97706'><div class='d' style='color:#0F172A'>{s}</div></div>", unsafe_allow_html=True)
    else:
        st.success("No earnings-quality warnings triggered this year.")
with rr:
    ui.ai_block("multi_signal", ctx, "Interpretation of combined signals")
ui.disclaimer()
