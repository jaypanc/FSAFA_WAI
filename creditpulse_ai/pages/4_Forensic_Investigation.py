import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, visualizations as viz
from modules.beneish_model import MEANING, ORDER, COEF, interpret
from modules.config import BENEISH_THRESHOLD
from modules.anomaly_detection import LABELS
from modules.utils import fmt_num, isnan

ctx = ui.require_data()
a, y = ctx["a"], ctx["year"]
bn = a["beneish"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("Forensic Investigation", f"Manipulation screening, red-flag rules and anomaly detection - {a['company']}. Screening signals, not proof of fraud.")
st.info("Indicators on this page are **screening signals**. A high M-Score, red flag or anomaly means 'look closer', never 'fraud'.")

t1, t2, t3 = st.tabs(["Beneish M-Score", "Red-flag alerts", "Anomaly detection"])
with t1:
    m = bn.at[y, "M_score"]
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.markdown(ui.kpi(f"M-Score {fy}", fmt_num(m, "ratio"), f"Threshold {BENEISH_THRESHOLD}", "slate" if isnan(m) else "red" if m > BENEISH_THRESHOLD else "green"), unsafe_allow_html=True)
    c2.markdown(ui.kpi("Screening result", "n.a." if isnan(m) else ("Flagged" if m > BENEISH_THRESHOLD else "Not flagged"),
                       f"Inputs imputed: {bn.at[y, 'n_imputed'] if not isnan(bn.at[y, 'n_imputed']) else 'n.a.'}",
                       "slate" if isnan(m) else "red" if m > BENEISH_THRESHOLD else "green"), unsafe_allow_html=True)
    c3.markdown(f"<div class='cp-card'>{interpret(m, bn.at[y, 'n_imputed'])}</div>", unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1: ui.chart(viz.beneish_chart(bn), key="bn1")
    with g2:
        if not isnan(m):
            ui.chart(viz.beneish_components(bn, y), key="bn2")
    rows = []
    for k in ORDER:
        v = bn.at[y, k]
        rows.append({"Component": k, "Value": fmt_num(v, "ratio", 3), "Coefficient": COEF[k], "Contribution to M": fmt_num(COEF[k] * v if not isnan(v) else float("nan"), "ratio", 3), "Meaning": MEANING[k]})
    ui.table(pd.DataFrame(rows))
    st.caption("M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI. "
               "Missing components are set to the neutral value (1.0; TATA 0) and counted as 'imputed'. M-Scores with 3+ imputed inputs are treated as unreliable.")
with t2:
    alerts = a["alerts"]
    f1, f2, f3 = st.columns([1.2, 1, 1])
    sev = f1.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    years = sorted(alerts["fiscal_year"].unique().tolist(), reverse=True) if not alerts.empty else []
    yr = f2.selectbox("Financial year", ["All years"] + years, index=(years.index(y) + 1) if y in years else 0, format_func=lambda v: v if isinstance(v, str) else f"FY{str(v)[-2:]}")
    kind = f3.selectbox("Source", ["All", "Rule-based / Beneish", "Anomaly model"])
    sel = alerts[alerts["severity"].isin(sev)] if not alerts.empty else alerts
    if yr != "All years" and not sel.empty:
        sel = sel[sel["fiscal_year"] == yr]
    if kind == "Rule-based / Beneish" and not sel.empty:
        sel = sel[sel["alert"] != "Statistical anomaly in financial profile"]
    elif kind == "Anomaly model" and not sel.empty:
        sel = sel[sel["alert"] == "Statistical anomaly in financial profile"]
    cnt = alerts.groupby(["fiscal_year", "severity"]).size().unstack(fill_value=0) if not alerts.empty else pd.DataFrame()
    st.caption(f"{len(sel)} alert(s) shown.")
    for _, row in sel.iterrows():
        st.markdown(ui.alert_card(row), unsafe_allow_html=True)
    if sel.empty:
        st.success("No alerts match the selected filters.")
    if not cnt.empty:
        import plotly.graph_objects as go
        fig = go.Figure()
        for s_, c_ in (("High", "#B91C1C"), ("Medium", "#D97706"), ("Low", "#60A5FA")):
            if s_ in cnt:
                fig.add_bar(x=[f"FY{str(i)[-2:]}" for i in cnt.index], y=cnt[s_], name=s_, marker_color=c_)
        fig.update_layout(barmode="stack", title="Alerts by year and severity", height=280, template="plotly_white", margin=dict(l=10, r=10, t=44, b=10))
        ui.chart(fig, key="alert_hist")
    with st.expander("Table view / export"):
        ui.table(sel)
        st.download_button("Download alerts (CSV)", sel.to_csv(index=False).encode(), f"{a['company']}_alerts.csv", "text/csv")
with t3:
    sc = a["anomaly_scores"]
    if sc["anomaly_score"].isna().all():
        st.warning("Not enough company-years in the peer panel to fit the Isolation Forest (needs at least 8). Own-history robust z-scores are shown below if 4+ years exist.")
    else:
        ui.chart(viz.anomaly_chart(sc), key="an1")
        st.caption("Isolation Forest is fitted on all companies sharing the same statement basis and unit (peer panel), then each company-year is scored. "
                   "Score 1.0 = most unusual observation in the panel. An anomaly is a statistical outlier, not evidence of wrongdoing.")
        tbl = sc.copy()
        tbl.index = [f"FY{str(i)[-2:]}" for i in tbl.index]
        tbl["top_driver"] = tbl["top_driver"].map(lambda k: LABELS.get(k, k))
        ui.table(tbl.reset_index().rename(columns={"index": "Year", "anomaly_score": "Score", "is_anomaly": "Flagged", "top_driver": "Most atypical indicator", "driver_z": "Robust z vs panel"}))
    z = a["anomaly_z"]
    st.markdown("**Unusual movements versus the company's own history (robust z-score >= 2)**")
    if z.empty:
        st.write("None detected, or fewer than 4 years of history.")
    else:
        z = z.copy(); z["metric"] = z["metric"].map(lambda k: LABELS.get(k, k)); z["fiscal_year"] = z["fiscal_year"].map(lambda v: f"FY{str(v)[-2:]}")
        ui.table(z.round(3))
ui.disclaimer()
