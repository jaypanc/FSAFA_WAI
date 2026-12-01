"""CreditPulse AI - entry point. Run with:  streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from modules import ui

st.set_page_config(page_title="CreditPulse AI", page_icon=":material/monitoring:", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()
ui.sidebar_selectors()

pages = [
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Financial_Analysis.py", title="Financial Analysis", icon=":material/analytics:"),
    st.Page("pages/3_Cash_Flow_Earnings.py", title="Cash Flow & Earnings Quality", icon=":material/payments:"),
    st.Page("pages/4_Forensic_Investigation.py", title="Forensic Investigation", icon=":material/search:"),
    st.Page("pages/5_Credit_Risk.py", title="Financial Distress & Credit Risk", icon=":material/shield:"),
    st.Page("pages/6_Peer_Benchmarking.py", title="Peer Benchmarking", icon=":material/compare_arrows:"),
    st.Page("pages/7_AI_Analyst.py", title="AI Financial Analyst", icon=":material/smart_toy:"),
    st.Page("pages/8_Data_Management.py", title="Data Management", icon=":material/database:"),
]
st.navigation(pages).run()
