import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, visualizations as viz
from modules.financial_ratios import change_table, METRICS
from modules.utils import fmt_num, isnan

ctx = ui.require_data()
a, y = ctx["a"], ctx["year"]
r, raw = a["ratios"], a["raw"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("Financial Analysis", f"Profitability, liquidity, leverage and efficiency for {a['company']} - {fy} vs previous year. All ratios are computed in Python.")

ct = change_table(r, y)
ct = ct[ct["metric"].notna()]
groups = ["Profitability", "Liquidity", "Leverage", "Efficiency"]
tabs = st.tabs(groups + ["Raw statements"])
for tab, grp in zip(tabs[:4], groups):
    with tab:
        sub = ct[ct["group"] == grp]
        view = pd.DataFrame({
            "Metric": sub["metric"],
            f"{fy} (current)": [fmt_num(v, k) for v, k in zip(sub["current"], sub["kind"])],
            "Previous year": [fmt_num(v, k) for v, k in zip(sub["previous"], sub["kind"])],
            "Absolute change": [fmt_num(v, "pct" if k == "pct" else k if k != "x" else "ratio") if not isnan(v) else "n.a." for v, k in zip(sub["abs_change"], sub["kind"])],
            "% change": [fmt_num(v, "pct") for v in sub["pct_change"]],
            "5-year trend": [[None if isnan(x) else float(x) for x in t] for t in sub["trend"]],
        })
        ui.table(view, column_config={"5-year trend": st.column_config.LineChartColumn("Historical trend", width="medium")})
        c1, c2 = st.columns(2)
        if grp == "Profitability":
            with c1: ui.chart(viz.revenue_ebitda(r, raw), key="fa1")
            with c2: ui.chart(viz.line_chart(r, {"ebitda_margin": "EBITDA margin", "ebit_margin": "EBIT margin", "net_margin": "Net margin"}, "Margins", pct=True), key="fa2")
            c3, c4 = st.columns(2)
            with c3: ui.chart(viz.line_chart(r, {"roe": "ROE", "roce": "ROCE"}, "Returns on equity and capital", pct=True), key="fa3")
            with c4: ui.chart(viz.line_chart(r, {"revenue_growth": "Revenue growth", "net_profit_growth": "Net profit growth"}, "Growth", pct=True), key="fa4")
        elif grp == "Liquidity":
            with c1: ui.chart(viz.line_chart(r, {"current_ratio": "Current ratio", "quick_ratio": "Quick ratio"}, "Liquidity ratios (x)", thresholds={"Current ratio 1.0": (1.0, "#B91C1C")}), key="fa5")
            with c2: ui.chart(viz.bar_chart(r, {"working_capital": "Working capital"}, "Working capital"), key="fa6")
        elif grp == "Leverage":
            with c1: ui.chart(viz.line_chart(r, {"debt_to_equity": "Debt / equity", "debt_to_ebitda": "Debt / EBITDA"}, "Leverage (x)"), key="fa7")
            with c2: ui.chart(viz.line_chart(r, {"interest_coverage": "Interest coverage"}, "Interest coverage (x)", thresholds={"1.5x floor": (1.5, "#B91C1C")}), key="fa8")
            c3, c4 = st.columns(2)
            with c3: ui.chart(viz.bar_chart(r, {"total_debt": "Total debt", "net_debt": "Net debt"}, "Total debt vs net debt"), key="fa9")
        else:
            with c1: ui.chart(viz.line_chart(r, {"receivable_days": "Receivable days", "inventory_days": "Inventory days", "payable_days": "Payable days"}, "Working-capital days"), key="fa10")
            with c2: ui.chart(viz.line_chart(r, {"ccc": "Cash conversion cycle"}, "Cash conversion cycle (days)"), key="fa11")
        if grp == "Efficiency":
            st.caption("Working-capital days use the average of opening and closing balances; the first year uses the closing balance only (no opening balance available).")
        if grp == "Leverage":
            st.caption("Debt-to-EBITDA is not meaningful (n.a.) when EBITDA <= 0; debt-free companies show interest coverage capped at 99x.")
with tabs[4]:
    show = raw.drop(columns=["auditor_qualification", "accounting_policy_change"]).T
    show.columns = [f"FY{str(c)[-2:]}" for c in show.columns]
    st.caption("Missing values appear as blank cells - they are never silently treated as zero.")
    st.dataframe(show, width="stretch")
ui.disclaimer()
