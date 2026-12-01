"""Rule-based financial red-flag engine. Every alert carries: name, severity, fiscal year, metric,
current value, previous value, why it was flagged and a suggested investigation.
Alerts are SCREENING SIGNALS, not accusations."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import BENEISH_THRESHOLD
from .financial_ratios import prepare, compute_ratios
from .utils import isnan

NONE_TEXT = {"", "none", "nil", "n/a", "na", "no", "-", "not disclosed", "not available", "nan", "null"}
SEV_RANK = {"High": 3, "Medium": 2, "Low": 1}
COLUMNS = ["alert", "severity", "fiscal_year", "metric", "current", "previous", "why", "investigation"]


def disclosed(text) -> bool:
    if text is None or isnan(text):
        return False
    return str(text).strip().lower() not in NONE_TEXT


def _sev(v, high, med, low):
    if isnan(v):
        return None
    return "High" if v >= high else "Medium" if v >= med else "Low" if v >= low else None


def _alert(alert, sev, year, metric, cur, prev, why, inv):
    return dict(alert=alert, severity=sev, fiscal_year=year, metric=metric, current=cur,
                previous=prev, why=why, investigation=inv)


def detect_red_flags(df: pd.DataFrame, ratios: pd.DataFrame | None = None, beneish: pd.DataFrame | None = None) -> pd.DataFrame:
    d = prepare(df)
    r = ratios if ratios is not None else compute_ratios(df)
    years = list(d.index)
    out = []
    for i, y in enumerate(years):
        p = years[i - 1] if i > 0 else None
        fy = f"FY{str(y)[-2:]}"
        g = lambda k: r.at[y, k] if k in r.columns else np.nan
        gp = lambda k: r.at[p, k] if (p is not None and k in r.columns) else np.nan

        # 1. Receivables growing faster than revenue
        div = g("receivables_growth") - g("revenue_growth")
        s = _sev(div, 0.25, 0.12, 0.05)
        if s:
            out.append(_alert("Receivables growing faster than revenue", s, y, "Receivables growth vs revenue growth",
                              g("receivables_growth"), g("revenue_growth"),
                              f"{fy}: receivables grew {g('receivables_growth'):.1%} while revenue grew {g('revenue_growth'):.1%} "
                              f"(gap {div:.1%} points).",
                              "Obtain receivables ageing, top-10 debtor concentration, credit-term changes, provisioning policy and subsequent collections."))
        # 2. Inventory growing faster than revenue
        div = g("inventories_growth") - g("revenue_growth")
        s = _sev(div, 0.30, 0.15, 0.07)
        if s:
            out.append(_alert("Inventory growing faster than revenue", s, y, "Inventory growth vs revenue growth",
                              g("inventories_growth"), g("revenue_growth"),
                              f"{fy}: inventories grew {g('inventories_growth'):.1%} vs revenue {g('revenue_growth'):.1%}.",
                              "Review inventory ageing, obsolescence provisions, plant utilisation and any stock build ahead of price moves."))
        # 3. Profit up while CFO down
        npg, cg = g("net_profit_growth"), g("cfo_growth")
        if not isnan(npg) and not isnan(cg) and npg > 0 and cg < 0:
            gap = npg - cg
            s = "High" if gap >= 0.5 else "Medium" if gap >= 0.2 else "Low"
            out.append(_alert("Net profit rising while operating cash flow falls", s, y, "Net profit growth vs CFO growth",
                              npg, cg, f"{fy}: net profit {npg:+.1%} but CFO {cg:+.1%}.",
                              "Reconcile profit to CFO line by line; identify non-cash income and working-capital absorption."))
        # 4. Other income dependence
        oi, oip = g("other_income_to_pbt"), gp("other_income_to_pbt")
        if not isnan(oi) and (isnan(oip) or oi - oip >= 0.05) and oi >= 0.10:
            s = "High" if oi >= 0.35 else "Medium" if oi >= 0.20 else "Low"
            out.append(_alert("Rising reliance on other income", s, y, "Other income / PBT", oi, oip,
                              f"{fy}: other income is {oi:.1%} of pre-tax profit (previous {oip:.1%})." if not isnan(oip)
                              else f"{fy}: other income is {oi:.1%} of pre-tax profit.",
                              "Break down other income (interest, dividends, asset sales, write-backs) and assess recurrence."))
        # 5. Persistent negative FCF
        lookback = [yy for yy in years if yy <= y][-3:]
        negs = [yy for yy in lookback if not isnan(d.at[yy, "fcf"]) and d.at[yy, "fcf"] < 0]
        if d.at[y, "fcf"] < 0 and len(negs) >= 2:
            s = "High" if len(negs) >= 3 else "Medium"
            out.append(_alert("Persistent negative free cash flow", s, y, "Free cash flow", d.at[y, "fcf"],
                              d.at[p, "fcf"] if p is not None else np.nan,
                              f"{fy}: free cash flow negative in {len(negs)} of the last {len(lookback)} years.",
                              "Separate growth capex from maintenance capex; confirm funding plan and capex commitments."))
        # 6. Interest coverage deterioration
        ic, icp = g("interest_coverage"), gp("interest_coverage")
        if not isnan(ic):
            sev = None
            why = ""
            if ic < 1.5:
                sev, why = "High", f"{fy}: interest coverage {ic:.2f}x is below 1.5x."
            elif ic < 2.5:
                sev, why = "Medium", f"{fy}: interest coverage {ic:.2f}x is thin (<2.5x)."
            if not isnan(icp) and icp > 0 and (icp - ic) / icp >= 0.30 and ic < 99:
                drop = (icp - ic) / icp
                s2 = "High" if drop >= 0.5 else "Medium"
                if sev is None or SEV_RANK[s2] > SEV_RANK[sev]:
                    sev = s2
                why = f"{fy}: interest coverage fell {drop:.0%} to {ic:.2f}x from {icp:.2f}x."
            if sev:
                out.append(_alert("Deterioration in interest coverage", sev, y, "Interest coverage (x)", ic, icp, why,
                                  "Review debt maturity profile, floating vs fixed rate exposure and covenant headroom."))
        # 7. Debt up despite weak cash generation
        dg = g("debt_growth")
        cc = g("cfo_growth")
        cfo_np = (d.at[y, "cfo"] / d.at[y, "net_profit"]) if (not isnan(d.at[y, "net_profit"]) and d.at[y, "net_profit"] > 0 and not isnan(d.at[y, "cfo"])) else np.nan
        weak = (not isnan(cfo_np) and cfo_np < 0.7) or (not isnan(cc) and cc < 0)
        if not isnan(dg) and dg > 0.10 and weak:
            s = "High" if (dg > 0.25 and not isnan(cc) and cc < 0) else "Medium"
            out.append(_alert("Debt increasing despite weak cash generation", s, y, "Debt growth vs CFO growth", dg, cc,
                              f"{fy}: total debt {dg:+.1%}; CFO growth {cc:+.1%}; CFO/net profit "
                              f"{'n.a.' if isnan(cfo_np) else f'{cfo_np:.2f}x'}.",
                              "Understand the use of proceeds, repayment schedule, security package and whether borrowing funds working capital."))
        # 8. Contingent liabilities change
        cl, clp = d.at[y, "contingent_liabilities"], (d.at[p, "contingent_liabilities"] if p is not None else np.nan)
        if not isnan(cl) and not isnan(clp) and clp > 0:
            ch = (cl - clp) / clp
            s = "High" if ch >= 0.50 else "Medium" if ch >= 0.25 else None  # no Low band for this rule
            if s:
                out.append(_alert("Large change in contingent liabilities", s, y, "Contingent liabilities", cl, clp,
                                  f"{fy}: contingent liabilities moved {ch:+.0%} to {cl:,.0f} from {clp:,.0f}.",
                                  "Obtain the contingent-liability note: tax disputes, litigation, guarantees; assess probability and cash impact."))
        # 9. Related-party transactions
        rpt = d.at[y, "related_party_txn"]
        rev = d.at[y, "revenue"]
        if not isnan(rpt) and not isnan(rev) and rev > 0:
            share = rpt / rev
            s = _sev(share, 0.10, 0.05, 0.02)
            if s:
                out.append(_alert("Significant related-party transactions", s, y, "Related-party txns / revenue", share,
                                  (d.at[p, "related_party_txn"] / d.at[p, "revenue"]) if p is not None and not isnan(d.at[p, "related_party_txn"]) and d.at[p, "revenue"] else np.nan,
                                  f"{fy}: related-party transactions are {share:.1%} of revenue.",
                                  "Check arm's-length pricing, nature of counterparties, outstanding balances and audit-committee approvals."))
        # 10. Auditor observations
        aq = d.at[y, "auditor_qualification"]
        if disclosed(aq):
            txt = str(aq).lower()
            s = "High" if any(k in txt for k in ("qualif", "adverse", "disclaimer", "going concern")) else "Medium"
            out.append(_alert("Auditor observation disclosed", s, y, "Auditor report", np.nan, np.nan,
                              f"{fy}: {str(aq)[:220]}",
                              "Read the full audit report and CARO annexure; ask management and the auditor about the matter and its financial impact."))
        # 11. Accounting policy change
        ap = d.at[y, "accounting_policy_change"]
        if disclosed(ap):
            out.append(_alert("Change in accounting policy", "Medium", y, "Accounting policy", np.nan, np.nan,
                              f"{fy}: {str(ap)[:220]}",
                              "Quantify the effect on revenue, profit and balance sheet; request pro-forma comparatives under the old policy."))
        # 12. Beneish screen
        if beneish is not None and y in beneish.index:
            mval = beneish.at[y, "M_score"]
            if not isnan(mval) and mval > BENEISH_THRESHOLD:
                s = "High" if mval > -1.2 else "Medium"
                mp = beneish.at[p, "M_score"] if p is not None else np.nan
                out.append(_alert("Beneish M-Score above screening threshold", s, y, "Beneish M-Score", mval, mp,
                                  f"{fy}: M-Score {mval:.2f} exceeds the -1.78 screening cut-off (screening signal only).",
                                  "Review the drivers (DSRI, TATA, AQI) and corroborate with receivable ageing and cash-flow reconciliation."))
    res = pd.DataFrame(out, columns=COLUMNS)
    if not res.empty:
        res["_r"] = res["severity"].map(SEV_RANK)
        res = res.sort_values(["fiscal_year", "_r"], ascending=[False, False]).drop(columns="_r").reset_index(drop=True)
    return res


def top_alerts(alerts: pd.DataFrame, year: int, n: int = 5) -> pd.DataFrame:
    a = alerts[alerts["fiscal_year"] == year].copy()
    if a.empty:
        return a
    a["_r"] = a["severity"].map(SEV_RANK)
    return a.sort_values("_r", ascending=False).head(n).drop(columns="_r")
