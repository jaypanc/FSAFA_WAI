import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, visualizations as viz
from modules.utils import fmt_num

ctx = ui.require_data()
a, y, peers, analyses = ctx["a"], ctx["year"], ctx["peers"], ctx["analyses"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("Peer Benchmarking", f"{a['company']} vs sector peers - same fiscal year ({fy}), same statement basis ({a['basis']}) and same unit ({a['unit']}).")

excl = analyses.get("_excluded", {})
if excl:
    st.caption("Excluded from comparison: " + "; ".join(f"{k} ({v})" for k, v in excl.items()))
if len(peers) < 2:
    st.warning("Peer comparison needs at least one other company with data for this year on the same basis and unit. Add peers in Data Management.")
    st.stop()
mixed = set(s.split(",")[0].strip() for s in peers["data_status"])
if len(mixed) > 1:
    st.warning("Peers mix data statuses (" + ", ".join(sorted(mixed)) + "). Treat comparisons with care.")

cols = {"revenue_growth": "Revenue growth", "ebitda_margin": "EBITDA margin", "roce": "ROCE", "debt_to_equity": "Debt / equity",
        "interest_coverage": "Interest coverage (x, capped 50)", "cfo_to_np": "CFO / net profit", "receivable_days": "Receivable days",
        "inventory_days": "Inventory days", "fics": "FICS"}
lower = {"debt_to_equity", "receivable_days", "inventory_days"}
t1, t2, t3 = st.tabs(["Ranking table", "Comparison charts", "Trends & AI commentary"])
with t1:
    rk = peers.copy()
    for c in cols:
        asc = c in lower
        rk[f"rank_{c}"] = rk[c].rank(ascending=asc, method="min")
    tbl = pd.DataFrame({"Company": rk["company"]})
    for c, lab in cols.items():
        kind = "pct" if c in ("revenue_growth", "ebitda_margin", "roce") else "days" if "days" in c else "ratio"
        tbl[lab] = [f"{fmt_num(v, kind)}  (#{int(rnk)})" if not pd.isna(v) else "n.a." for v, rnk in zip(rk[c], rk[f'rank_{c}'])]
    tbl["Overall rank (avg)"] = rk[[f"rank_{c}" for c in cols]].mean(axis=1).round(2)
    tbl = tbl.sort_values("Overall rank (avg)")
    ui.table(tbl)
    st.caption("Rank 1 = best on that metric (lower is better for debt/equity and working-capital days). Overall rank is the simple average of metric ranks.")
    ui.chart(viz.peer_heatmap(peers, cols, lower), key="p_heat")
with t2:
    sel = st.multiselect("Metrics to chart", list(cols), default=["ebitda_margin", "debt_to_equity", "cfo_to_np", "fics"], format_func=lambda k: cols[k])
    cc = st.columns(2)
    for i, k in enumerate(sel):
        with cc[i % 2]:
            ui.chart(viz.peer_bar(peers, k, cols[k], a["company"], pct=k in ("revenue_growth", "ebitda_margin", "roce"), lower_better=k in lower), key=f"pb_{k}")
with t3:
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.peer_trend(analyses, lambda x: x["fics_trend"]["fics"], "FICS trend vs peers", a["company"]), key="pt1")
    with g2: ui.chart(viz.peer_trend(analyses, lambda x: x["eq"]["cash_conversion"], "CFO / net profit vs peers (x)", a["company"]), key="pt2")
    g3, g4 = st.columns(2)
    with g3: ui.chart(viz.peer_trend(analyses, lambda x: x["ratios"]["ebitda_margin"], "EBITDA margin vs peers", a["company"], pct=True), key="pt3")
    with g4: ui.chart(viz.peer_trend(analyses, lambda x: x["ratios"]["receivable_days"], "Receivable days vs peers", a["company"]), key="pt4")
    ui.ai_block("peer", ctx, "Peer commentary")
ui.disclaimer()
