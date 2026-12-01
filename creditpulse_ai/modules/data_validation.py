"""Data-quality checks: missing values, duplicate periods, inconsistent units/bases, arithmetic consistency."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import NUMERIC_FIELDS, CORE_FIELDS, REQUIRED_META, DATA_STATUSES
from .utils import safe_div

COLS = ["level", "check", "company", "fiscal_year", "detail"]


def _i(level, check, company="", year="", detail=""):
    return dict(level=level, check=check, company=company, fiscal_year=year, detail=detail)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of issues; level is 'error' (blocks import), 'warning' or 'info'."""
    issues = []
    if df is None or df.empty:
        return pd.DataFrame([_i("error", "Empty file", detail="No rows found.")], columns=COLS)
    miss = [c for c in REQUIRED_META if c not in df.columns]
    if miss:
        issues.append(_i("error", "Missing required columns", detail=", ".join(miss)))
        return pd.DataFrame(issues, columns=COLS)
    if df["fiscal_year"].isna().any():
        issues.append(_i("error", "Unparseable fiscal year", detail=f"{int(df['fiscal_year'].isna().sum())} row(s) have a fiscal_year that could not be read."))
    for c in REQUIRED_META:
        n = int(df[c].isna().sum()) if c != "fiscal_year" else 0
        if n:
            issues.append(_i("error", f"Blank required field '{c}'", detail=f"{n} row(s)."))
    if "data_status" in df.columns:
        bad = set(df["data_status"].dropna().unique()) - set(DATA_STATUSES)
        if bad:
            issues.append(_i("error", "Invalid data_status", detail=f"Allowed: {', '.join(DATA_STATUSES)}. Found: {', '.join(map(str, bad))}"))
    dup = df[df.duplicated(["company", "fiscal_year", "statement_basis"], keep=False)]
    for (c, y, b), g in dup.groupby(["company", "fiscal_year", "statement_basis"]):
        issues.append(_i("warning", "Duplicate period", c, y, f"{len(g)} rows for {b} FY{y}; the last one is kept."))
    for c, g in df.groupby("company"):
        units = g["unit"].dropna().unique()
        if len(units) > 1:
            issues.append(_i("error", "Inconsistent units", c, "", f"Multiple units in one company: {', '.join(map(str, units))}"))
        bases = g["statement_basis"].dropna().unique()
        if len(bases) > 1:
            issues.append(_i("info", "Multiple statement bases", c, "", f"{', '.join(map(str, bases))} are stored separately and never mixed in analysis."))
        yrs = sorted(g["fiscal_year"].dropna().astype(int).unique())
        if yrs:
            gaps = sorted(set(range(yrs[0], yrs[-1] + 1)) - set(yrs))
            if gaps:
                issues.append(_i("warning", "Gap in fiscal years", c, "", f"Missing: {', '.join('FY' + str(x)[-2:] for x in gaps)}. Growth and average-balance ratios will be unreliable."))
            if len(yrs) < 3:
                issues.append(_i("warning", "Short history", c, "", f"Only {len(yrs)} year(s); trend, Beneish and anomaly analysis need 3-5."))
    for f in NUMERIC_FIELDS:
        if f in df.columns:
            raw = df[f]
            coerced = pd.to_numeric(raw, errors="coerce")
            bad = raw.notna() & coerced.isna() & (raw.astype(str).str.strip() != "")
            if bad.any():
                issues.append(_i("warning", "Non-numeric values", "", "", f"Column '{f}': {int(bad.sum())} value(s) could not be read and are treated as MISSING (not zero)."))
    num = df.copy()
    for f in NUMERIC_FIELDS:
        num[f] = pd.to_numeric(num[f], errors="coerce") if f in num.columns else np.nan
    for _, r in num.iterrows():
        c, y = r["company"], r["fiscal_year"]
        mf = [f for f in CORE_FIELDS if pd.isna(r[f])]
        if mf:
            issues.append(_i("warning" if len(mf) > 5 else "info", "Missing values (treated as missing, not zero)", c, y,
                             f"{len(mf)} core field(s) blank: {', '.join(mf[:8])}{'...' if len(mf) > 8 else ''}"))
        for f in ("revenue", "total_assets", "cash", "receivables", "inventories", "payables", "current_assets", "current_liabilities"):
            if not pd.isna(r[f]) and r[f] < 0:
                issues.append(_i("warning", "Negative value where non-negative expected", c, y, f"{f} = {r[f]:,.1f}"))
        if not pd.isna(r["capex"]) and r["capex"] < 0:
            issues.append(_i("info", "Capex entered as negative", c, y, "Capex is converted to a positive outflow in analysis."))
        td = r["short_term_borrowings"] + r["long_term_borrowings"]
        if not pd.isna(td) and not pd.isna(r["total_debt"]) and abs(td - r["total_debt"]) > 0.02 * max(abs(td), 1):
            issues.append(_i("warning", "Debt components do not sum to total debt", c, y, f"ST+LT = {td:,.1f} vs total_debt = {r['total_debt']:,.1f}"))
        if not pd.isna(r["cfo"]) and not pd.isna(r["capex"]) and not pd.isna(r["fcf"]) and abs(r["cfo"] - abs(r["capex"]) - r["fcf"]) > 0.02 * max(abs(r["fcf"]), 1) + 1:
            issues.append(_i("warning", "FCF != CFO - capex", c, y, f"CFO {r['cfo']:,.1f}, capex {r['capex']:,.1f}, FCF {r['fcf']:,.1f}"))
        if not pd.isna(r["pbt"]) and not pd.isna(r["tax"]) and not pd.isna(r["net_profit"]) and abs(r["pbt"] - r["tax"] - r["net_profit"]) > 0.03 * max(abs(r["pbt"]), 1) + 1:
            issues.append(_i("info", "Net profit != PBT - tax", c, y, "May reflect exceptional items, minority interest or associates."))
        ratio = safe_div(r["revenue"], r["total_assets"])
        if not pd.isna(ratio) and (ratio > 15 or ratio < 0.02):
            issues.append(_i("warning", "Possible unit inconsistency", c, y, f"Revenue / total assets = {ratio:.2f}; check that both are in the same unit."))
    out = pd.DataFrame(issues, columns=COLS)
    if not out.empty:
        out["_o"] = out["level"].map({"error": 0, "warning": 1, "info": 2})
        out = out.sort_values(["_o", "company"]).drop(columns="_o").reset_index(drop=True)
    return out


def has_errors(issues: pd.DataFrame) -> bool:
    return (not issues.empty) and bool((issues["level"] == "error").any())


def completeness_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Rows = core fields, columns = fiscal years; True where a value is present."""
    d = df.sort_values("fiscal_year").set_index("fiscal_year")
    mat = pd.DataFrame({f: d[f].notna() if f in d.columns else False for f in CORE_FIELDS}).T
    mat.columns = [f"FY{str(c)[-2:]}" for c in mat.columns]
    return mat


def completeness_pct(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    m = completeness_matrix(df)
    return float(m.values.mean())
