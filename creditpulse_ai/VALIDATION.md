# Validation report

## Automated tests (`python -m pytest -q`): 32 passed
| File | What is covered |
|---|---|
| test_ratios.py | Every ratio on a hand-built 2-year company; zero denominators; negative equity/EBITDA/profit; debt-free cap; missing values stay NaN; bad number formats; cash-flow metrics (cash conversion, FCF, accrual, CFO/debt, divergences); score re-normalisation |
| test_beneish.py | All 8 indices recomputed independently in the test; M formula and coefficients; first-year behaviour; neutral imputation and reliability flag |
| test_altman.py | Z, Z' and Z''-EM recomputed by hand; model selection; zones; missing input gives NaN |
| test_fics.py | Weights sum to 1; FICS equals weighted component sum; bands; reverse-scored forensic component (30.0 hand-checked); missing-data handling; incomplete company does not crash; Isolation Forest finds a planted outlier and refuses tiny panels; credit action never rejects on score alone; validation catches unit mix, duplicates, missing columns, year gaps; fiscal-year parsing; demo data accounting identities (P&L arithmetic, balance sheet balances, cash roll-forward ties) |

## Manually verified
* Formula definitions compared against: Beneish (1999) "The Detection of Earnings Manipulation" (coefficients and indices), Altman (1968) Z, Altman (1983/1993) Z' and Z'' and EM constant, standard textbook ratio definitions.
* Test expectations are computed from raw inputs in the test file, independent of module code. (Two initial test failures were errors in my test expectations, not in the engines; corrected and documented in the commit history of this build.)
* Demo storyline checked numerically: FY23->FY26 revenue +15.5%/+18.0%/+19.3%/+18.5%, net profit about +20% p.a., CFO 861 -> 836 -> 656, receivables +82% in FY26, M-Score -1.75 (> -1.78) in FY26, Altman "Safe", FICS 93 -> 81 -> 67 -> 49.
* App: all 8 pages executed headlessly with no exceptions; company/year switching; empty state for a company without data; upload round-trip with 'FY22'/'2023-24' labels, renamed columns and blank cells.

## How AI conclusions are checked
1. The model sees only a JSON evidence pack built from engine outputs and is instructed not to compute numbers.
2. The pack is shown in the UI (AI Analyst, "Evidence pack" expander) so any number in an answer can be traced.
3. Rule-based fallbacks generate the same facts deterministically; compare them with the AI text.
4. Fraud accusations are prohibited by the prompt; screening language is enforced by design. This was **not** verified against live model output in the build environment.

## Limitations of the models
* Beneish: US sample, 1982-1992, designed for manufacturers; false-positive rate is high; AQI here omits securities; TATA uses the cash-flow version.
* Altman: calibrated on US firms; emerging-market variant is an adaptation; "Safe" does not mean cash-flow healthy (shown deliberately in the demo).
* FICS: judgement-based anchors, no default-outcome calibration, not a PD model; weights are proposed, not estimated.
* Anomaly detection: tiny sample; outliers can be legitimate (M&A, capex, price cycles).
* Data: quality depends on the uploaded statements; consolidated vs standalone and units must be consistent (validated, but cannot detect every error).
