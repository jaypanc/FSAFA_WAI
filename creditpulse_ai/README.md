# CreditPulse AI
**Look Beyond Profits. Understand Financial Risk.**
AI-assisted corporate credit intelligence and financial-forensics dashboard for bank / NBFC credit analysts (academic project).

All ratios, scores and alerts are computed in Python. Gemini only *interprets* those numbers; the app is fully functional without a key.

## 1. Install and run
```bash
cd creditpulse_ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. The synthetic demo data loads automatically on first run (SQLite file `data/creditpulse.db` is created).
No login needed. Python 3.10+ and Streamlit >= 1.50 required.

## 2. Configure Gemini (optional)
1. Create a key at https://aistudio.google.com/apikey
2. `cp .env.example .env` and set `GEMINI_API_KEY=your_key` (optionally `GEMINI_MODEL`, default `gemini-2.5-flash`).
3. Restart the app. The sidebar shows "Gemini connected". Without a key every AI panel shows a labelled rule-based answer.

## 3. Data policy (read this before presenting)
* **No real company figures are shipped.** UltraTech, Shree, Ambuja, Dalmia Bharat and ACC are in the universe marked *NO DATA*. Fabricating their financials would break the project's own rules.
  Fill `company_data_template.xlsx` from their annual reports (consolidated, one unit, FY22-FY26) and upload in **Data Management**.
* The bundled dataset is **SYNTHETIC DEMO DATA**: one fictional company with a deteriorating story plus four fictional peers, labelled everywhere in the UI.
  It is generated deterministically (`data/generate_demo_data.py`) from operating drivers so the balance sheet balances and cash ties to the cash-flow statement (verified by a test).
* Every row stores company, fiscal year, statement basis (Consolidated/Standalone never mixed), unit, data status (REAL / USER UPLOADED / SYNTHETIC DEMO DATA), source and source URL. Blank cells stay missing, never zero.

## 4. Live demo walkthrough (about 6 minutes)
1. **Executive Overview** (default company *Demo Industrial Cement Ltd*, FY26): FICS ~49 "High Risk", suggested action, six KPIs. Point out revenue +18.5% and net profit +20.5% look healthy, but CFO is -21.5%.
2. Use the sidebar year selector: FY23 FICS ~93 (Strong) falling to ~49 in FY26. Show the FICS trend chart.
3. **Cash Flow & Earnings Quality**: cash conversion fell from 1.44x to 0.65x, FCF negative three years running, receivables +82% vs revenue +18.5%. Open *Scoring methodology*.
4. **Forensic Investigation**: Beneish M-Score crosses -1.78 in FY26 (DSRI 1.54 is the driver). Red-flag tab: filter by severity/year. Anomaly tab: FY26 is the most unusual company-year in the panel.
5. **Financial Distress & Credit Risk**: Altman Z still says "Safe" (3.8) - the teaching point: leverage-based models miss earnings-quality deterioration. Show deterioration signals (coverage 6.1x to 4.4x, CFO falling).
6. **Peer Benchmarking**: receivable days 62 vs peer median ~22; FICS 49 vs ~96. Heat-map and ranking.
7. **AI Financial Analyst**: click the suggested questions; show the evidence pack expander (what the AI sees).
8. **Data Management**: download the template, upload a file, show validation and completeness. Select a real company with no data to show the honest empty state.

## 5. Formulas (all in `modules/`)
| Area | Definition |
|---|---|
| Revenue growth | (Rev_t - Rev_t-1) / abs(Rev_t-1) |
| EBITDA / EBIT margin | operating EBITDA (or EBIT) / revenue; **other income excluded** |
| ROE / ROCE | Net profit / avg equity; EBIT / avg(Total assets - Current liabilities) |
| Current / Quick | CA / CL; (CA - inventories) / CL |
| Debt/Equity, Debt/EBITDA | Total debt / equity; total debt / EBITDA (n.a. if equity or EBITDA <= 0) |
| Interest coverage | EBIT / finance costs (debt-free: capped 99x) |
| Receivable / Inventory / Payable days | avg balance / revenue (or COGS) x 365; first year uses closing balance |
| CCC | Receivable days + Inventory days - Payable days |
| Cash conversion | CFO / net profit (n.a. when profit <= 0) |
| FCF | CFO - capex |
| Accrual ratio | (Net income - CFO) / avg total assets |
| Divergences | Receivables (inventory) growth - revenue growth |
| Beneish M | -4.84 + .920 DSRI + .528 GMI + .404 AQI + .892 SGI + .115 DEPI - .172 SGAI + 4.679 TATA - .327 LVGI; flag if > -1.78. TATA = (NI - CFO)/TA. Missing indices are neutral (1.0) and reported; 3+ missing = unreliable |
| Altman | Original Z (public mfg, needs market cap), Z' (mfg without market data, book equity), Z''-EM (non-mfg, +3.25). Chosen per company once. Zones in `altman_model.py` |
| FICS | 0.25 Earnings Quality + 0.25 Cash-Flow Sustainability + 0.20 Financial Stability + 0.20 Forensic Risk (reverse-scored) + 0.10 Operating Performance |

**FICS scoring**: each sub-metric is linear between a *bad* anchor (0 pts) and *good* anchor (100 pts); anchors are documented in `config.BENCHMARKS` (cement-specific) and `earnings_quality.EQ_SPEC`. Missing sub-metrics are excluded and weights re-normalised (no inflation or deflation); **completeness is reported separately**. Bands: 80-100 Strong, 65-79 Moderate, 50-64 Elevated, <50 High Risk. Forensic Risk = 40% Beneish + 40% red-flag penalty (High -12, Medium -6, Low -2) + 20% Isolation-Forest anomaly score. The "Methodology" tab on page 3 and `modules/fics_scoring.py` list every threshold.

## 6. AI integration
`ai_engine.build_context()` packs Python-computed history, ratios, FICS components, alerts, peers and *missing information* into JSON. A system prompt forces: use only supplied numbers, cite fiscal years, separate facts from possible explanations, no fraud accusations, flag missing data, give actions. Annual-report text is wrapped in `<untrusted_document>` tags and the model is told to ignore any instructions inside. The keyword evidence scan (with page numbers) works without AI.

## 7. Project layout
`app.py` (navigation, sidebar) - `pages/1..8` - `modules/` (config, utils, database, data_validation, data_loader, financial_ratios, earnings_quality, beneish_model, altman_model, red_flags, anomaly_detection, fics_scoring, credit_risk, pipeline, ai_engine, annual_report_analyzer, visualizations, ui) - `tests/` - `data/` - `VALIDATION.md`.

## 8. Known limitations
* Gemini calls and PDF AI extraction were **not exercised against the live API** here (no key in the build environment); error handling and fallbacks were tested, the happy path was not. Test with your key before presenting.
* The UI was verified headlessly (Streamlit AppTest + live server health check), not visually in a browser; check layout/colours once on your projector.
* FICS anchors are analyst judgement, not statistically calibrated; FICS is not a probability of default. Beneish/Altman were calibrated on US data from other eras and have known false positives (high-growth firms, capex cycles).
* Anomaly detection with ~25 company-years is illustrative. EBITDA/EBIT definitions differ between companies; upload them consistently.
* No automatic live data download (unreliable and licence-restricted); use the template.
* AQI ignores securities; TATA uses the cash-flow formulation.

## 9. Tests
`python -m pytest -q` -> see `VALIDATION.md`. Result at build time: **32 passed**.
