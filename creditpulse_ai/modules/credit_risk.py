"""Credit-risk indicators, deterioration signals and the suggested credit action."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .utils import isnan

# indicator key, label, kind, (green_if, amber_if) lambdas expressed as thresholds, direction
IND = [
    ("debt_to_equity", "Debt-to-equity", "x", 1.0, 2.0, "lower"),
    ("debt_to_ebitda", "Debt-to-EBITDA", "x", 3.0, 4.5, "lower"),
    ("interest_coverage", "Interest coverage", "x", 4.0, 2.5, "higher"),
    ("current_ratio", "Current ratio", "x", 1.2, 1.0, "higher"),
    ("cfo_to_debt", "CFO / total debt", "ratio", 0.25, 0.10, "higher"),
    ("fcf_margin", "Free cash flow margin", "pct", 0.0, -0.05, "higher"),
    ("short_term_debt_share", "Short-term debt share of total debt", "pct", 0.30, 0.45, "lower"),
    ("cash_to_debt", "Cash / total debt", "pct", 0.50, 0.25, "higher"),
]


def _rag(v, g, a, direction):
    if isnan(v):
        return "n.a."
    if direction == "lower":
        return "Green" if v <= g else "Amber" if v <= a else "Red"
    return "Green" if v >= g else "Amber" if v >= a else "Red"


def credit_indicators(r_row: pd.Series, z_row: pd.Series | None) -> pd.DataFrame:
    rows = []
    for k, label, kind, g, a, direction in IND:
        v = r_row.get(k, np.nan)
        rows.append(dict(key=k, indicator=label, kind=kind, value=v, status=_rag(v, g, a, direction),
                         rule=(f"Green {'<=' if direction == 'lower' else '>='} {g}; Amber {'<=' if direction == 'lower' else '>='} {a}")))
    if z_row is not None:
        zone = z_row.get("zone", "n.a.")
        rows.append(dict(key="altman", indicator=f"Altman Z ({z_row.get('model', '')})", kind="score", value=z_row.get("Z", np.nan),
                         status={"Safe": "Green", "Grey": "Amber", "Distress": "Red"}.get(zone, "n.a."),
                         rule=f"Safe > {z_row.get('safe_threshold')}; Distress < {z_row.get('distress_threshold')}"))
    return pd.DataFrame(rows)


def deterioration_signals(ratios: pd.DataFrame, eq: pd.DataFrame, year: int, lookback: int = 2) -> list[dict]:
    """Compare `year` with `lookback` years earlier (or the earliest available)."""
    years = [y for y in ratios.index if y <= year]
    if len(years) < 2:
        return []
    ref = years[max(0, len(years) - 1 - lookback)]
    cur = year
    g = lambda df, k, y: df.at[y, k] if k in df.columns else np.nan
    out = []

    def rel_drop(k, pct):
        a, b = g(ratios, k, ref), g(ratios, k, cur)
        return (not isnan(a) and not isnan(b) and a > 0 and (a - b) / a >= pct), a, b

    flag, a, b = rel_drop("interest_coverage", 0.15)
    out.append(dict(signal="Interest coverage declining", flag=flag, evidence=f"{a:.2f}x (FY{str(ref)[-2:]}) -> {b:.2f}x (FY{str(cur)[-2:]})" if not (isnan(a) or isnan(b)) else "n.a."))
    a, b = g(ratios, "debt_to_ebitda", ref), g(ratios, "debt_to_ebitda", cur)
    de_a, de_b = g(ratios, "debt_to_equity", ref), g(ratios, "debt_to_equity", cur)
    flag = (not isnan(a) and not isnan(b) and b > a * 1.15) or (not isnan(de_a) and not isnan(de_b) and de_b > de_a * 1.15)
    out.append(dict(signal="Leverage increasing", flag=bool(flag),
                    evidence=(f"Debt/EBITDA {a:.2f}x -> {b:.2f}x; Debt/Equity {de_a:.2f}x -> {de_b:.2f}x" if not any(isnan(v) for v in (a, b, de_a, de_b)) else "n.a.")))
    a, b = g(eq, "cfo", ref), g(eq, "cfo", cur)
    cg = g(eq, "cfo_growth", cur)
    flag = (not isnan(cg) and cg < 0) or (not isnan(a) and not isnan(b) and b < a)
    out.append(dict(signal="Operating cash flow deteriorating", flag=bool(flag),
                    evidence=(f"CFO {a:,.0f} (FY{str(ref)[-2:]}) -> {b:,.0f} (FY{str(cur)[-2:]})" if not (isnan(a) or isnan(b)) else "n.a.")))
    flag, a, b = rel_drop("current_ratio", 0.10)
    out.append(dict(signal="Liquidity weakening", flag=flag, evidence=f"Current ratio {a:.2f}x -> {b:.2f}x" if not (isnan(a) or isnan(b)) else "n.a."))
    a, b = g(ratios, "ebitda_margin", ref), g(ratios, "ebitda_margin", cur)
    na, nb = g(ratios, "net_margin", ref), g(ratios, "net_margin", cur)
    flag = (not isnan(a) and not isnan(b) and (a - b) >= 0.02) or (not isnan(na) and not isnan(nb) and (na - nb) >= 0.01)
    out.append(dict(signal="Profitability declining", flag=bool(flag),
                    evidence=(f"EBITDA margin {a:.1%} -> {b:.1%}; net margin {na:.1%} -> {nb:.1%}" if not any(isnan(v) for v in (a, b, na, nb)) else "n.a.")))
    return out


def suggested_action(fics, completeness, alerts_year: pd.DataFrame, beneish_flagged: bool, band: str) -> dict:
    """Decision-support only. Never rejects on score alone."""
    high = int((alerts_year["severity"] == "High").sum()) if not alerts_year.empty else 0
    med = int((alerts_year["severity"] == "Medium").sum()) if not alerts_year.empty else 0
    reasons = []
    if isnan(fics):
        return dict(action="Defer credit decision pending investigation", level=4, colour="red",
                    reasons=["FICS cannot be computed from the available data - obtain missing financial statements first."])
    reasons.append(f"FICS {fics:.0f}/100 ({band}); data completeness {completeness:.0%}.")
    if high:
        reasons.append(f"{high} High-severity red flag(s) and {med} Medium-severity flag(s) in the selected year.")
    elif med:
        reasons.append(f"{med} Medium-severity flag(s) in the selected year; no High-severity flags.")
    if beneish_flagged:
        reasons.append("Beneish M-Score exceeds the -1.78 screening threshold (screening signal, not proof).")
    if completeness < 0.5:
        reasons.append("Score is based on limited data (<50% of weight available); treat with caution.")
        level = 3
    elif fics < 50 and high >= 2:
        level = 4
    elif fics < 50 or high >= 2 or beneish_flagged:
        level = 3
    elif fics < 65 or high >= 1 or med >= 3:
        level = 2
    else:
        level = 1
    action = {1: "Proceed to standard credit assessment", 2: "Proceed with additional safeguards",
              3: "Enhanced due diligence required", 4: "Defer credit decision pending investigation"}[level]
    colour = {1: "green", 2: "blue", 3: "amber", 4: "red"}[level]
    reasons.append("This is decision support: the score alone never rejects a borrower; the analyst decides.")
    return dict(action=action, level=level, colour=colour, reasons=reasons)
