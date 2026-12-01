"""Cash-flow & earnings-quality engine.

Metrics (all programmatic):
  Cash conversion ratio     = CFO / Net profit                (NaN when net profit <= 0)
  Free cash flow            = CFO - Capex
  Accrual ratio             = (Net income - CFO) / Average total assets
  CFO / Total debt
  Receivables divergence    = Receivables growth - Revenue growth
  Inventory divergence      = Inventory growth  - Revenue growth
  Cash conversion cycle     = Receivable days + Inventory days - Payable days

Earnings Quality Score (0-100) = weighted sum of 7 transparent sub-scores (see EQ_SPEC).
Each sub-score is linear between a 'bad' anchor (0 points) and a 'good' anchor (100 points).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .financial_ratios import prepare, compute_ratios
from .utils import safe_div, growth, avg_balance, weighted_score, isnan

# name, metric key, bad anchor, good anchor, weight, explanation
EQ_SPEC = [
    ("Cash conversion (CFO / net profit)", "cash_conversion", 0.30, 1.00, 25,
     "Profits should convert into operating cash. 1.0x or better scores 100; 0.3x or worse scores 0."),
    ("Accrual ratio", "accrual_ratio", 0.10, 0.00, 20,
     "High positive accruals mean profit is running ahead of cash. <=0 scores 100; >=0.10 scores 0."),
    ("Receivables vs revenue growth", "recv_divergence", 0.30, 0.00, 15,
     "Receivables growing faster than revenue can signal aggressive recognition or weak collections."),
    ("Inventory vs revenue growth", "inv_divergence", 0.30, 0.00, 10,
     "Inventory outgrowing sales can signal demand weakness or valuation risk."),
    ("Change in cash conversion cycle", "ccc_change", 30.0, 0.0, 10,
     "A lengthening cycle (days) ties up cash. Unchanged/shorter scores 100; +30 days or more scores 0."),
    ("Free cash flow margin", "fcf_margin", -0.10, 0.05, 10,
     "FCF / revenue. >=5% scores 100; <=-10% scores 0."),
    ("Profit growth minus CFO growth", "profit_cfo_gap", 0.50, 0.00, 10,
     "Profit growing much faster than operating cash flow is a classic quality warning."),
]


def compute_eq_metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    r = compute_ratios(df)
    m = pd.DataFrame(index=d.index)
    m["cash_conversion"] = safe_div(d["cfo"], d["net_profit"].where(d["net_profit"] > 0))
    m["fcf"] = d["fcf"]
    m["fcf_margin"] = r["fcf_margin"]
    m["accrual_ratio"] = safe_div(d["net_profit"] - d["cfo"], avg_balance(d["total_assets"]))
    m["cfo_to_debt"] = r["cfo_to_debt"]
    m["recv_divergence"] = r["receivables_growth"] - r["revenue_growth"]
    m["inv_divergence"] = r["inventories_growth"] - r["revenue_growth"]
    m["ccc"] = r["ccc"]
    m["ccc_change"] = r["ccc"].diff()
    m["profit_cfo_gap"] = r["net_profit_growth"] - r["cfo_growth"]
    m["net_profit_growth"] = r["net_profit_growth"]
    m["cfo_growth"] = r["cfo_growth"]
    m["revenue_growth"] = r["revenue_growth"]
    m["receivables_growth"] = r["receivables_growth"]
    m["inventories_growth"] = r["inventories_growth"]
    m["debt_growth"] = r["debt_growth"]
    m["cfo"] = d["cfo"]
    m["net_profit"] = d["net_profit"]
    m.index.name = "fiscal_year"
    return m


def earnings_quality_score(row: pd.Series) -> dict:
    items = []
    for name, key, bad, good, w, why in EQ_SPEC:
        items.append(dict(name=name, key=key, value=row.get(key, np.nan), bad=bad, good=good,
                          weight=w, note=why))
    return weighted_score(items)


def eq_scores(metrics: pd.DataFrame) -> dict:
    """Per-year Earnings Quality Score -> {year: result dict}."""
    return {y: earnings_quality_score(metrics.loc[y]) for y in metrics.index}


def eq_signals(metrics: pd.DataFrame, year: int) -> list[str]:
    """Plain-language list of earnings-quality observations for a year (rule based)."""
    out = []
    if year not in metrics.index:
        return out
    m = metrics.loc[year]
    g = lambda k: m.get(k, np.nan)
    if not isnan(g("net_profit_growth")) and not isnan(g("cfo_growth")) and g("net_profit_growth") > 0 and g("cfo_growth") < 0:
        out.append(f"Profit growth without cash flow growth: net profit {g('net_profit_growth'):+.1%} vs CFO {g('cfo_growth'):+.1%}.")
    if not isnan(g("cash_conversion")) and g("cash_conversion") < 0.8:
        out.append(f"Low cash conversion: CFO is {g('cash_conversion'):.2f}x net profit.")
    if not isnan(g("recv_divergence")) and g("recv_divergence") > 0.10:
        out.append(f"Receivables growing faster than revenue by {g('recv_divergence'):.0%} points.")
    if not isnan(g("inv_divergence")) and g("inv_divergence") > 0.10:
        out.append(f"Inventory accumulation: inventory growth exceeds revenue growth by {g('inv_divergence'):.0%} points.")
    ys = [y for y in metrics.index if y <= year][-3:]
    neg = [y for y in ys if not isnan(metrics.at[y, "fcf"]) and metrics.at[y, "fcf"] < 0]
    if len(neg) >= 2:
        out.append(f"Persistent negative free cash flow in FY{str(neg[0])[-2:]}-FY{str(neg[-1])[-2:]}.")
    if not isnan(g("debt_growth")) and not isnan(g("cfo_growth")) and g("debt_growth") > 0.10 and g("cfo_growth") < 0.05:
        out.append(f"Heavy reliance on external debt: debt {g('debt_growth'):+.0%} while CFO {g('cfo_growth'):+.0%}.")
    if not isnan(g("ccc_change")) and g("ccc_change") > 10:
        out.append(f"Unusual working-capital build: cash conversion cycle lengthened by {g('ccc_change'):.0f} days.")
    if not isnan(g("accrual_ratio")) and g("accrual_ratio") > 0.05:
        out.append(f"High accrual ratio of {g('accrual_ratio'):.3f} (profit well ahead of cash).")
    return out
