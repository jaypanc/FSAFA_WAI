"""Beneish (1999) 8-variable M-Score - an earnings-manipulation SCREENING model, not proof of fraud.

M = -4.84 + 0.920*DSRI + 0.528*GMI + 0.404*AQI + 0.892*SGI + 0.115*DEPI
         - 0.172*SGAI + 4.679*TATA - 0.327*LVGI
Screening threshold used here: M > -1.78 (commonly cited cut-off) => flagged for review.

Variable definitions (t = current year, t-1 = prior year):
  DSRI = (Rec_t/Sales_t) / (Rec_{t-1}/Sales_{t-1})
  GMI  = GM_{t-1} / GM_t,              GM = (Sales - COGS)/Sales
  AQI  = [1-(CA_t+PPE_t)/TA_t] / [1-(CA_{t-1}+PPE_{t-1})/TA_{t-1}]       (securities not separately available)
  SGI  = Sales_t / Sales_{t-1}
  DEPI = [Dep_{t-1}/(Dep_{t-1}+PPE_{t-1})] / [Dep_t/(Dep_t+PPE_t)]
  SGAI = (SGA_t/Sales_t) / (SGA_{t-1}/Sales_{t-1})
  LVGI = [(CL_t+LTD_t)/TA_t] / [(CL_{t-1}+LTD_{t-1})/TA_{t-1}]
  TATA = (Net income - CFO) / TA_t          (cash-flow formulation of total accruals to total assets)

If an index cannot be computed (missing inputs) it is set to the NEUTRAL value 1.0 (TATA: 0.0), which is
the convention in Beneish's own treatment, and is REPORTED in `imputed`. M-Scores with 3+ imputed
components are marked low-reliability.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import BENEISH_THRESHOLD
from .financial_ratios import prepare
from .utils import safe_div, isnan

COEF = {"intercept": -4.84, "DSRI": 0.920, "GMI": 0.528, "AQI": 0.404, "SGI": 0.892,
        "DEPI": 0.115, "SGAI": -0.172, "TATA": 4.679, "LVGI": -0.327}
NEUTRAL = {"DSRI": 1.0, "GMI": 1.0, "AQI": 1.0, "SGI": 1.0, "DEPI": 1.0, "SGAI": 1.0, "LVGI": 1.0, "TATA": 0.0}
ORDER = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI", "TATA"]
MEANING = {
    "DSRI": "Days' sales in receivables index - >1 means receivables growing faster than sales.",
    "GMI": "Gross margin index - >1 means gross margin deteriorated (pressure to manipulate).",
    "AQI": "Asset quality index - >1 means more assets in 'soft' (non-current, non-PPE) categories.",
    "SGI": "Sales growth index - high growth creates pressure to sustain results.",
    "DEPI": "Depreciation index - >1 means slower depreciation (possible income-boosting policy).",
    "SGAI": "SG&A index - >1 means overheads growing faster than sales.",
    "LVGI": "Leverage index - >1 means leverage increased.",
    "TATA": "Total accruals to total assets - high values mean profit not backed by cash.",
}


def _gm(d):
    return safe_div(d["revenue"] - d["cogs"], d["revenue"])


def compute_beneish(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    p = d.shift(1)
    idx = pd.DataFrame(index=d.index)
    idx["DSRI"] = safe_div(safe_div(d["receivables"], d["revenue"]), safe_div(p["receivables"], p["revenue"]))
    idx["GMI"] = safe_div(_gm(p), _gm(d))
    aq = lambda x: 1 - safe_div(x["current_assets"] + x["tangible_assets"], x["total_assets"])
    idx["AQI"] = safe_div(aq(d), aq(p))
    idx["SGI"] = safe_div(d["revenue"], p["revenue"])
    dep_rate = lambda x: safe_div(x["depreciation"], x["depreciation"] + x["tangible_assets"])
    idx["DEPI"] = safe_div(dep_rate(p), dep_rate(d))
    idx["SGAI"] = safe_div(safe_div(d["sga"], d["revenue"]), safe_div(p["sga"], p["revenue"]))
    lev = lambda x: safe_div(x["current_liabilities"] + x["long_term_borrowings"], x["total_assets"])
    idx["LVGI"] = safe_div(lev(d), lev(p))
    idx["TATA"] = safe_div(d["net_profit"] - d["cfo"], d["total_assets"])
    # first year has no prior -> no M-score at all
    res = idx.copy()
    imputed, mscore = [], []
    for y in idx.index:
        if pd.isna(p.loc[y, "revenue"]):
            imputed.append(None); mscore.append(np.nan); continue
        miss = [k for k in ORDER if isnan(idx.at[y, k])]
        imputed.append(miss)
        vals = {k: (NEUTRAL[k] if k in miss else idx.at[y, k]) for k in ORDER}
        m = COEF["intercept"] + sum(COEF[k] * vals[k] for k in ORDER)
        mscore.append(m)
    res["M_score"] = mscore
    res["imputed"] = imputed
    res["n_imputed"] = [len(x) if isinstance(x, list) else np.nan for x in imputed]
    res["flagged"] = [(not isnan(m)) and m > BENEISH_THRESHOLD for m in mscore]
    res["reliable"] = [(isinstance(x, list) and len(x) < 3) for x in imputed]
    res.index.name = "fiscal_year"
    return res


def interpret(m: float, n_imputed: int | float = 0) -> str:
    if isnan(m):
        return "M-Score not available (needs two consecutive years of data)."
    base = ("above the -1.78 screening threshold: the combination of indicators resembles the profile of "
            "firms that have manipulated earnings, and warrants deeper review"
            if m > BENEISH_THRESHOLD else
            "below the -1.78 screening threshold: no strong manipulation profile in these eight indices")
    extra = " Several inputs were missing, so treat this with caution." if (not isnan(n_imputed) and n_imputed >= 3) else ""
    return (f"M-Score {m:.2f} is {base}. This is a statistical screening model, not proof of fraud."
            + extra)
