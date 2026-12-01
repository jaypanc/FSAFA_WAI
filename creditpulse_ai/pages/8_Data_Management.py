import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, database, data_loader, data_validation as dv, config
from modules.config import STATUS_USER, STATUS_REAL, STATUS_SYNTH

ui.inject_css()
ui.bootstrap()
ui.page_title("Data Management", "Upload, validate and inspect the financial statements behind every analysis. CreditPulse never invents figures for real companies.")

t1, t2, t3, t4, t5 = st.tabs(["Companies & status", "Upload data", "Templates", "Records & sources", "Completeness & validation"])
cl = database.list_companies()

with t1:
    show = cl.rename(columns={"name": "Company", "ticker": "Ticker", "sector": "Sector", "n_rows": "Rows", "first_year": "From", "last_year": "To",
                              "data_status": "Data status", "bases": "Statement basis", "updated_at": "Last updated"})
    ui.table(show[["Company", "Ticker", "Sector", "Rows", "From", "To", "Data status", "Statement basis", "Last updated"]])
    st.caption("Companies marked NO DATA are in the universe but need an upload. Every dataset is labelled REAL, USER UPLOADED or SYNTHETIC DEMO DATA.")
    with st.expander("Add a company to the universe"):
        c = st.columns(4)
        nm = c[0].text_input("Company name")
        tk = c[1].text_input("Ticker")
        sc = c[2].text_input("Sector", value="Cement")
        stp = c[3].selectbox("Sector type", ["manufacturing", "non_manufacturing"])
        if st.button("Add company") and nm.strip():
            database.register_company(nm.strip(), tk.strip(), sc.strip(), stp)
            st.success(f"Added {nm}. Now upload its statements.")
            st.rerun()
    with st.expander("Refresh / replace / remove data"):
        names = cl["name"].tolist()
        tgt = st.selectbox("Company", names, key="dm_tgt")
        c1, c2, c3 = st.columns(3)
        if c1.button("Delete this company's financial data"):
            database.delete_company_data(tgt); st.success("Deleted. Upload fresh statements to replace it."); st.rerun()
        if c2.button("Remove company from universe"):
            database.remove_company(tgt); st.success("Removed."); st.rerun()
        if c3.button("Reload synthetic demo dataset"):
            with database.conn() as cx:
                cx.execute("DELETE FROM financials WHERE data_status=?", (STATUS_SYNTH,))
            data_loader.ensure_seeded(); st.success("Demo data reloaded."); st.rerun()

with t2:
    st.markdown("Upload a CSV or Excel file that follows the template. Statements are validated before import; blank cells stay **missing** (never zero).")
    up = st.file_uploader("Financial statements (.csv / .xlsx)", type=["csv", "xlsx"], key="dm_up")
    if up is not None:
        try:
            raw = data_loader.read_upload(up, up.name)
            df = data_loader.clean_frame(raw, default_status=STATUS_USER)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            df = None
        if df is not None:
            label = st.radio("Label this upload as", [STATUS_USER, STATUS_REAL], horizontal=True,
                             help="Choose REAL only if the figures were taken from the company's published filings.")
            if label == STATUS_REAL:
                st.checkbox("I confirm these figures come from the company's published filings and the 'source' column cites them.", key="dm_confirm")
            df["data_status"] = label
            issues = dv.validate(df)
            st.markdown(f"**Preview** - {len(df)} rows, {df['company'].nunique() if 'company' in df else 0} company(ies)")
            st.dataframe(df.head(50), width="stretch")
            st.markdown("**Validation**")
            if issues.empty:
                st.success("No issues found.")
            else:
                ui.table(issues)
            blocked = dv.has_errors(issues) or (label == STATUS_REAL and not st.session_state.get("dm_confirm"))
            mode = st.radio("Import mode", ["Add / update these periods", "Replace all existing data for these companies"], horizontal=True)
            if st.button("Import into database", type="primary", disabled=blocked):
                d2 = df.drop_duplicates(["company", "fiscal_year", "statement_basis"], keep="last")
                n = data_loader.import_frame(d2, "replace_company" if mode.startswith("Replace") else "upsert")
                for comp, g in d2.groupby("company"):
                    database.log_upload(up.name, comp, len(g), label)
                st.success(f"Imported {n} row(s). Select the company in the sidebar to analyse it.")
                st.session_state["company"] = d2["company"].iloc[0]
                st.rerun()
            if blocked:
                st.caption("Import is disabled until errors are fixed (and REAL data is confirmed).")
    hist = database.upload_history()
    if not hist.empty:
        with st.expander("Upload history"):
            ui.table(hist)

with t3:
    st.markdown("Download a template, fill one row per company per fiscal year per statement basis, and upload it on the previous tab.")
    c1, c2 = st.columns(2)
    c1.download_button("Download Excel template (.xlsx)", data_loader.build_template_xlsx(), "creditpulse_company_data_template.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("Download CSV template (.csv)", data_loader.template_csv_bytes(), "creditpulse_company_data_template.csv", "text/csv")
    with st.expander("Field dictionary"):
        ui.table(pd.DataFrame([{"field": k, "description": v} for k, v in {**config.NUMERIC_FIELDS, **config.TEXT_FIELDS}.items()]))
    st.info("Rules: same unit throughout (e.g. INR crore) - do not mix Standalone and Consolidated - capex as a positive number - "
            "EBITDA/EBIT exclude other income - leave unknown cells blank.")

with t4:
    have = cl[cl["n_rows"] > 0]["name"].tolist()
    if not have:
        st.info("No financial data stored yet.")
    else:
        c1, c2 = st.columns(2)
        comp = c1.selectbox("Company", have, key="rec_c")
        fin = database.load_financials(comp)
        basis = c2.selectbox("Statement basis", sorted(fin["statement_basis"].unique()), key="rec_b")
        d = fin[fin["statement_basis"] == basis]
        src = d[["fiscal_year", "data_status", "unit", "source", "source_url", "updated_at"]]
        st.markdown("**Source information**")
        ui.table(src)
        st.markdown("**Imported records**")
        t = d.set_index("fiscal_year").drop(columns=["company", "statement_basis", "unit", "data_status", "source", "source_url", "updated_at"]).T
        t.columns = [f"FY{str(c)[-2:]}" for c in t.columns]
        t = t.astype(object).where(t.notna(), "").astype(str)  # mixed numeric/text rows; blanks stay blank (= missing)
        st.dataframe(t, width="stretch", height=520)
        st.download_button("Download these records (CSV)", d.to_csv(index=False).encode(), f"{comp}_{basis}.csv", "text/csv")

with t5:
    have = cl[cl["n_rows"] > 0]["name"].tolist()
    if have:
        comp = st.selectbox("Company", have, key="cmp_c")
        fin = database.load_financials(comp)
        basis = st.selectbox("Statement basis", sorted(fin["statement_basis"].unique()), key="cmp_b")
        d = fin[fin["statement_basis"] == basis]
        pct = dv.completeness_pct(d)
        st.markdown(ui.kpi("Core-field completeness", f"{pct:.0%}", "share of core statement fields present", "green" if pct >= 0.9 else "amber" if pct >= 0.7 else "red"), unsafe_allow_html=True)
        mat = dv.completeness_matrix(d)
        st.dataframe(mat.map(lambda v: "present" if v else "MISSING").style.map(
            lambda v: "background-color:#DCFCE7" if v == "present" else "background-color:#FEE2E2;color:#991B1B"), width="stretch", height=420)
        st.markdown("**Validation checks on stored data**")
        iss = dv.validate(d)
        if iss.empty:
            st.success("No issues found.")
        else:
            ui.table(iss)
    else:
        st.info("No data to check yet.")
ui.disclaimer()
