"""Programmatic financial ratio engine (no LLM involvement).

Conventions
-----------
* Input: DataFrame of ONE company / ONE statement basis, one row per fiscal_year.
* All monetary values are in the same unit (validated elsewhere).
* EBITDA / EBIT are operating measures that EXCLUDE other income (see README).
* Working-capital days use AVERAGE opening+closing balances; the first year falls back to the
  closing balance because no opening balance exists.
* Missing inputs give NaN (never zero). Zero denominators give NaN.
* Debt-free companies (finance costs == 0 with positive EBIT) get interest coverage capped at 99x.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import NUMERIC_FIELDS
from .utils import safe_div, growth, avg_balance, isnan

DAYS = 365.0
COVERAGE_CAP = 99.0

# key -> (label, kind, higher_is_better, group)
METRICS = {
    "revenue_growth": ("Revenue growth", "pct", True, "Profitability"),
    "ebitda_margin": ("EBITDA margin", "pct", True, "Profitability"),
    "ebit_margin": ("EBIT margin", "pct", True, "Profitability"),
    "net_margin": ("Net profit margin", "pct", True, "Profitability"),
    "net_profit_growth": ("Net profit growth", "pct", True, "Profitability"),
    "roe": ("Return on equity", "pct", True, "Profitability"),
    "roce": ("Return on capital employed", "pct", True, "Profitability"),
    "current_ratio": ("Current ratio", "x", True, "Liquidity"),
    "quick_ratio": ("Quick ratio", "x", True, "Liquidity"),
    "working_capital": ("Working capital", "amt", True, "Liquidity"),
    "debt_to_equity": ("Debt-to-equity", "x", False, "Leverage"),
    "debt_to_ebitda": ("Debt-to-EBITDA", "x", False, "Leverage"),
    "interest_coverage": ("Interest coverage (EBIT/finance cost)", "x", True, "Leverage"),
    "total_debt": ("Total debt", "amt", False, "Leverage"),
    "net_debt": ("Net debt", "amt", False, "Leverage"),
    "receivable_days": ("Receivable days", "days", False, "Efficiency"),
    "inventory_days": ("Inventory days", "days", False, "Efficiency"),
    "payable_days": ("Payable days", "days", None, "Efficiency"),
    "ccc": ("Cash conversion cycle", "days", False, "Efficiency"),
}


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype(float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return numeric frame indexed by fiscal_year with derived fields filled ONLY from
    components that are actually present."""
    d = df.copy()
    if "fiscal_year" in d.columns:
        d = d.sort_values("fiscal_year").set_index("fiscal_year")
    d = d[~d.index.duplicated(keep="last")]
    out = pd.DataFrame(index=d.index)
    for f in NUMERIC_FIELDS:
        out[f] = _col(d, f)
    for t in ("auditor_qualification", "accounting_policy_change"):
        out[t] = d[t] if t in d.columns else None
    # derive missing totals only where components exist
    td = out["short_term_borrowings"] + out["long_term_borrowings"]
    out["total_debt"] = out["total_debt"].fillna(td)
    out["ebit"] = out["ebit"].fillna(out["ebitda"] - out["depreciation"])
    out["ebitda"] = out["ebitda"].fillna(out["ebit"] + out["depreciation"])
    out["fcf"] = out["fcf"].fillna(out["cfo"] - out["capex"])
    out["capex"] = out["capex"].abs()
    return out


def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    r = pd.DataFrame(index=d.index)
    r["revenue"] = d["revenue"]
    r["revenue_growth"] = growth(d["revenue"])
    r["ebitda_margin"] = safe_div(d["ebitda"], d["revenue"])
    r["ebit_margin"] = safe_div(d["ebit"], d["revenue"])
    r["net_margin"] = safe_div(d["net_profit"], d["revenue"])
    r["net_profit_growth"] = growth(d["net_profit"])
    r["ebitda_growth"] = growth(d["ebitda"])
    r["cfo_growth"] = growth(d["cfo"])
    r["roe"] = safe_div(d["net_profit"], avg_balance(d["equity"]))
    capital_employed = d["total_assets"] - d["current_liabilities"]
    r["capital_employed"] = capital_employed
    r["roce"] = safe_div(d["ebit"], avg_balance(capital_employed))
    # liquidity
    r["current_ratio"] = safe_div(d["current_assets"], d["current_liabilities"])
    r["quick_ratio"] = safe_div(d["current_assets"] - d["inventories"], d["current_liabilities"])
    r["working_capital"] = d["current_assets"] - d["current_liabilities"]
    # leverage
    r["total_debt"] = d["total_debt"]
    r["net_debt"] = d["total_debt"] - d["cash"]
    r["debt_to_equity"] = safe_div(d["total_debt"], d["equity"].where(d["equity"] > 0))
    r["debt_to_ebitda"] = safe_div(d["total_debt"], d["ebitda"].where(d["ebitda"] > 0))
    cov = safe_div(d["ebit"], d["finance_costs"].where(d["finance_costs"] > 0))
    debt_free = (d["finance_costs"] == 0) & (d["ebit"] > 0)
    r["interest_coverage"] = np.where(debt_free, COVERAGE_CAP, cov)
    r["debt_growth"] = growth(d["total_debt"])
    r["short_term_debt_share"] = safe_div(d["short_term_borrowings"], d["total_debt"])
    r["cash_to_debt"] = safe_div(d["cash"], d["total_debt"])
    # efficiency (average balances)
    cost_base = d["cogs"].where(d["cogs"] > 0, d["revenue"] - d["ebitda"])  # fallback: operating cost
    r["receivable_days"] = safe_div(avg_balance(d["receivables"]), d["revenue"]) * DAYS
    r["inventory_days"] = safe_div(avg_balance(d["inventories"]), cost_base) * DAYS
    r["payable_days"] = safe_div(avg_balance(d["payables"]), cost_base) * DAYS
    r["ccc"] = r["receivable_days"] + r["inventory_days"] - r["payable_days"]
    # growth of balances (used by earnings-quality / forensic modules)
    r["receivables_growth"] = growth(d["receivables"])
    r["inventories_growth"] = growth(d["inventories"])
    r["other_income_to_pbt"] = safe_div(d["other_income"], d["pbt"].where(d["pbt"] > 0))
    r["fcf_margin"] = safe_div(d["fcf"], d["revenue"])
    r["cfo_to_debt"] = safe_div(d["cfo"], d["total_debt"])
    r.index.name = "fiscal_year"
    return r


def change_table(ratios: pd.DataFrame, year: int, keys=None) -> pd.DataFrame:
    """Current vs previous year with absolute and percentage change."""
    keys = keys or list(METRICS)
    years = list(ratios.index)
    if year not in years:
        return pd.DataFrame()
    i = years.index(year)
    prev_year = years[i - 1] if i > 0 else None
    rows = []
    for k in keys:
        if k not in ratios.columns:
            continue
        label, kind, hib, group = METRICS.get(k, (k, "ratio", None, "Other"))
        cur = ratios.at[year, k]
        prev = ratios.at[prev_year, k] if prev_year is not None else np.nan
        absch = cur - prev if not (isnan(cur) or isnan(prev)) else np.nan
        pct = safe_div(cur - prev, abs(prev)) if not (isnan(cur) or isnan(prev)) else np.nan
        rows.append(dict(key=k, group=group, metric=label, kind=kind, higher_is_better=hib,
                         current=cur, previous=prev, abs_change=absch, pct_change=pct,
                         trend=ratios[k].tolist()))
    return pd.DataFrame(rows)
