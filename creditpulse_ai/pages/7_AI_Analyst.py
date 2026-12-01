import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from modules import ui, ai_engine, annual_report_analyzer as ara

ctx = ui.require_data()
a, y, view, peers = ctx["a"], ctx["year"], ctx["view"], ctx["peers"]
fy = f"FY{str(y)[-2:]}"
ui.page_title("AI Financial Analyst", f"Ask questions about {a['company']}. Answers use the database records and Python-computed metrics only.")

if ai_engine.is_configured():
    st.success(f"Gemini connected (model: {ai_engine.model_name()}). The model receives a structured evidence pack and never calculates ratios itself.")
else:
    st.warning("No Gemini API key found. Add `GEMINI_API_KEY` to your `.env` file and restart. Until then you get deterministic, rule-based answers built from the same evidence.")

tab1, tab2, tab3 = st.tabs(["Chat with the analyst", "Risk summary & due diligence", "Annual report analysis"])
with tab1:
    key = f"chat::{a['company']}::{y}"
    hist = st.session_state.setdefault(key, [])
    suggestions = ["Why is this company classified as it is?", "Why is cash conversion deteriorating?", "Is the company's profit growth sustainable?",
                   "What are its biggest forensic red flags?", "Compare this company with its competitors.",
                   "What should I investigate before approving a loan?", "What has changed in the financial position over five years?"]
    st.caption("Suggested questions")
    cols = st.columns(4)
    clicked = None
    for i, s in enumerate(suggestions):
        if cols[i % 4].button(s, key=f"sg{i}", width="stretch"):
            clicked = s
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("src"):
                st.caption("Source: " + m["src"])
    q = st.chat_input("Ask about this company's financial position...") or clicked
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Analysing evidence..."):
                text, src = ai_engine.chat(q, a, y, view, peers, hist)
            st.markdown(text)
            st.caption("Source: " + src)
        hist.append({"role": "user", "content": q})
        hist.append({"role": "assistant", "content": text, "src": src})
    if hist and st.button("Clear conversation"):
        st.session_state[key] = []
        st.rerun()
with tab2:
    ui.ai_block("summary", ctx, f"AI risk summary ({fy})")
    st.markdown("---")
    ui.ai_block("due_diligence", ctx, "Due-diligence questions for management")
    with st.expander("Evidence pack sent to the AI (transparency)"):
        st.json(ai_engine.build_context(a, y, view, peers))
with tab3:
    st.markdown("Upload an annual report (PDF). Text is treated strictly as **untrusted source material**: it is searched for evidence and, "
                "if Gemini is configured, passed inside delimiters with instructions to ignore any commands it contains.")
    up = st.file_uploader("Annual report PDF", type=["pdf"], key="ar_pdf")
    if up is not None:
        ck = f"ar::{up.name}::{up.size}"
        if ck not in st.session_state:
            with st.spinner("Extracting text..."):
                try:
                    st.session_state[ck] = ara.extract_pages(up)
                except Exception as e:
                    st.session_state[ck] = None
                    st.error(f"Could not read this PDF: {e}")
        pages = st.session_state.get(ck)
        if pages is not None:
            chars = sum(len(p["text"]) for p in pages)
            st.caption(f"{len(pages)} page(s) read, {chars:,} characters extracted.")
            if chars < 500:
                st.warning("Very little text was extracted - the PDF may be scanned images. Run OCR first.")
            scan = ara.keyword_scan(pages)
            st.markdown("**Evidence scan (keyword-based, with page references)**")
            for topic, hits in scan.items():
                with st.expander(f"{topic} - {len(hits)} page(s) with mentions", expanded=False):
                    if not hits:
                        st.write("No mentions found.")
                    for h in hits:
                        st.markdown(f"- **p.{h['page']}** - {h['evidence']}")
            if ai_engine.is_configured():
                if st.button("Extract structured findings with Gemini"):
                    with st.spinner("Gemini is reading the relevant pages..."):
                        ok, res = ara.ai_extract(pages)
                    if ok:
                        st.session_state[ck + "::ai"] = res
                    else:
                        st.error(res)
                res = st.session_state.get(ck + "::ai")
                if res:
                    st.markdown("**AI-extracted findings (verify against the cited page)**")
                    ui.table(pd.DataFrame(res))
            else:
                st.info("Add a Gemini key to also get AI-structured findings. The keyword scan above works without one.")
ui.disclaimer()
