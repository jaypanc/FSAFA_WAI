import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from modules import ui, visualizations as viz
from modules.utils import fmt_num, isnan

ctx = ui.require_data()
a, y, view, peers = ctx["a"], ctx["year"], ctx["view"], ctx["peers"]
r, eq, raw, f = a["ratios"], a["eq"], a["raw"], view["fics"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("Executive Overview", f"{a['company']} - {a['sector']} - {fy}. Financial health at a glance.")

# ---- Row 1: FICS + suggested action
c1, c2 = st.columns([1.1, 1.5])
with c1:
    st.markdown("<div class='cp-card'>", unsafe_allow_html=True)
    ui.section("Financial Integrity & Creditworthiness Score (FICS)")
    ui.chart(viz.fics_gauge(f["fics"], f["colour"]), key="gauge")
    prev = a["fics_trend"]["fics"].shift(1).get(y)
    delta = "" if isnan(prev) or isnan(f["fics"]) else f" ({f['fics'] - prev:+.1f} vs previous year)"
    st.markdown(f"{ui.pill(f['band'], f['colour'])} &nbsp; <span style='color:#64748B;font-size:.85rem'>"
                f"Score completeness {f['completeness']:.0%}{delta}</span>", unsafe_allow_html=True)
    st.caption("Experimental decision-support score; not a validated default probability.")
    st.markdown("</div>", unsafe_allow_html=True)
with c2:
    act = view["action"]
    col = ui.COLOURS[act["colour"]]
    st.markdown(f"<div class='cp-action' style='background:{ui.SOFT[act['colour']]};border-color:{col}'>"
                f"<div style='font-size:.75rem;color:{col};font-weight:600'>Suggested credit action</div>"
                f"<div class='a' style='color:{col}'>{act['action']}</div>"
                + "".join(f"<div style='font-size:.84rem;color:#334155;margin-top:5px'>- {x}</div>" for x in act["reasons"]) + "</div>",
                unsafe_allow_html=True)
    st.markdown("")
    comp_txt = " &nbsp; ".join(f"{ui.pill(f'{k.split()[0]} {v['score']:.0f}', 'green' if v['score'] >= 65 else 'amber' if v['score'] >= 50 else 'red')}"
                               for k, v in f["components"].items() if not isnan(v["score"]))
    st.markdown(f"<div class='cp-card'><div class='cp-h'>FICS components</div>{comp_txt}</div>", unsafe_allow_html=True)

# ---- Row 2: KPI cards
st.markdown("")
k = st.columns(6)
rg, cg = r.at[y, "revenue_growth"], eq.at[y, "cfo_growth"]
cards = [
    ("Revenue growth", fmt_num(rg, "pct"), "vs previous year", ui.tone(rg, 0.10, 0.0)),
    ("EBITDA margin", fmt_num(r.at[y, "ebitda_margin"], "pct"), f"prev {fmt_num(r['ebitda_margin'].shift(1).get(y), 'pct')}", ui.tone(r.at[y, "ebitda_margin"], 0.20, 0.10)),
    ("Net profit growth", fmt_num(r.at[y, "net_profit_growth"], "pct"), "vs previous year", ui.tone(r.at[y, "net_profit_growth"], 0.10, 0.0)),
    ("Operating cash flow", fmt_num(raw.at[y, "cfo"], "amt", 0), f"{fmt_num(cg, 'pct')} YoY ({a['unit']})", ui.tone(cg, 0.05, 0.0)),
    ("Debt / EBITDA", fmt_num(r.at[y, "debt_to_ebitda"], "x"), f"prev {fmt_num(r['debt_to_ebitda'].shift(1).get(y), 'x')}", ui.tone(r.at[y, "debt_to_ebitda"], 3.0, 4.5, higher=False)),
    ("Interest coverage", fmt_num(r.at[y, "interest_coverage"], "x"), f"prev {fmt_num(r['interest_coverage'].shift(1).get(y), 'x')}", ui.tone(r.at[y, "interest_coverage"], 4.0, 2.5)),
]
for col, (lab, val, sub, tn) in zip(k, cards):
    col.markdown(ui.kpi(lab, val, sub, tn), unsafe_allow_html=True)

# ---- Row 3: charts
st.markdown("")
ui.section("Financial health charts")
g1, g2 = st.columns(2)
with g1:
    ui.chart(viz.revenue_ebitda(r, raw), key="ch_rev")
with g2:
    ui.chart(viz.profit_vs_cfo(raw), key="ch_cfo")
g3, g4 = st.columns(2)
with g3:
    ui.chart(viz.debt_vs_cash(raw), key="ch_debt")
with g4:
    ui.chart(viz.fics_trend(a["fics_trend"]), key="ch_fics")

# ---- Row 4: alerts + AI summary
l, rr = st.columns([1.15, 1])
with l:
    ui.section(f"Priority risk alerts - top 5 ({fy})")
    top = view["alerts"].copy()
    if top.empty:
        st.success("No red flags triggered for this year.")
    else:
        from modules.red_flags import SEV_RANK
        top["_r"] = top["severity"].map(SEV_RANK)
        for _, row in top.sort_values("_r", ascending=False).head(5).iterrows():
            st.markdown(ui.alert_card(row), unsafe_allow_html=True)
        if len(top) > 5:
            st.caption(f"{len(top) - 5} more alert(s) on the Forensic Investigation page.")
with rr:
    ui.ai_block("summary", ctx, "AI credit analyst summary")
ui.disclaimer()
