"""FICS - Financial Integrity & Creditworthiness Score (0-100). Higher = better quality / lower credit risk.

An EXPERIMENTAL, transparent, rule-based academic framework. It is NOT a statistically validated
probability-of-default model. Anchors ('bad' -> 0 points, 'good' -> 100 points) are analyst-judgement
values taken from config.BENCHMARKS (sector specific where available) and are fully documented.

FICS = 0.25*Earnings Quality + 0.25*Cash-Flow Sustainability + 0.20*Financial Stability
     + 0.20*Forensic Risk (reverse-scored) + 0.10*Operating Performance

Missing data: unavailable sub-metrics are EXCLUDED and the remaining weights re-normalised (so missing data
neither raises nor lowers the score); the share of weight actually available is reported separately as
`completeness`. The same rule applies at component level when a whole component cannot be scored.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import FICS_WEIGHTS, FICS_BANDS, benchmarks_for
from .earnings_quality import earnings_quality_score
from .red_flags import SEV_RANK
from .utils import weighted_score, isnan

FLAG_PENALTY = {"High": 12, "Medium": 6, "Low": 2}


def band(score: float):
    if isnan(score):
        return "Not scorable", "slate"
    for lo, name, colour in FICS_BANDS:
        if score >= lo:
            return name, colour
    return "High Risk", "red"


def _it(name, value, bad, good, weight, note=""):
    return dict(name=name, value=value, bad=bad, good=good, weight=weight, note=note)


def cash_flow_sustainability(eq_row, r_row, raw_row, fcf_hist) -> dict:
    b = benchmarks_for(None)
    debt = raw_row.get("total_debt", np.nan)
    items = []
    cfo_debt = {"name": "CFO / total debt", "value": eq_row.get("cfo_to_debt", np.nan), "bad": b["cfo_to_debt"][0],
                "good": b["cfo_to_debt"][1], "weight": 25, "note": "Debt-servicing capacity from operations."}
    if not isnan(debt) and debt == 0:
        cfo_debt["score"] = 100.0  # debt-free
    items.append(cfo_debt)
    items.append(_it("Free cash flow margin", eq_row.get("fcf_margin", np.nan), *b["fcf_margin"], 20,
                     "FCF / revenue after capital expenditure."))
    neg = sum(1 for v in fcf_hist if (not isnan(v) and v < 0))
    items.append(_it("Years of negative FCF (last 3)", float(neg) if len(fcf_hist) else np.nan, 3.0, 0.0, 15,
                     "Persistence of cash burn."))
    items.append(_it("CFO growth", eq_row.get("cfo_growth", np.nan), -0.30, 0.05, 15,
                     "Direction of operating cash generation."))
    cff, cfi = raw_row.get("cff", np.nan), raw_row.get("cfi", np.nan)
    ext = (max(0.0, cff) / abs(cfi)) if (not isnan(cff) and not isnan(cfi) and abs(cfi) > 1e-9) else np.nan
    items.append(_it("External financing reliance", ext, 1.0, 0.0, 15,
                     "Positive financing inflows relative to investing outflows (reliance on outside funds)."))
    fin = raw_row.get("finance_costs", np.nan)
    cfo = raw_row.get("cfo", np.nan)
    cov = (cfo / fin) if (not isnan(fin) and fin > 0 and not isnan(cfo)) else (99.0 if (not isnan(fin) and fin == 0 and not isnan(cfo) and cfo > 0) else np.nan)
    items.append(_it("CFO / finance costs", cov, 1.5, 6.0, 10, "Cash interest-servicing headroom."))
    return weighted_score(items)


def financial_stability(r_row, z_row, sector) -> dict:
    b = benchmarks_for(sector)
    items = [
        _it("Debt-to-equity", r_row.get("debt_to_equity", np.nan), *b["debt_to_equity"], 20, "Balance-sheet leverage."),
        _it("Debt-to-EBITDA", r_row.get("debt_to_ebitda", np.nan), *b["debt_to_ebitda"], 25, "Years of EBITDA to repay debt."),
        _it("Interest coverage", r_row.get("interest_coverage", np.nan), *b["interest_coverage"], 25, "EBIT / finance costs."),
        _it("Current ratio", r_row.get("current_ratio", np.nan), *b["current_ratio"], 15, "Short-term liquidity."),
        _it("Altman Z distance (distress -> safe)", z_row.get("Z", np.nan) if z_row is not None else np.nan,
            (z_row.get("distress_threshold", 1.81) if z_row is not None else 1.81),
            (z_row.get("safe_threshold", 2.99) if z_row is not None else 2.99), 15,
            "Position between the model's distress and safe thresholds."),
    ]
    return weighted_score(items)


def operating_performance(r_row, sector) -> dict:
    b = benchmarks_for(sector)
    items = [
        _it("EBITDA margin vs industry", r_row.get("ebitda_margin", np.nan), *b["ebitda_margin"], 35, "Operating profitability."),
        _it("ROCE vs industry", r_row.get("roce", np.nan), *b["roce"], 35, "Return on capital employed."),
        _it("Revenue growth vs industry", r_row.get("revenue_growth", np.nan), *b["revenue_growth"], 15, "Top-line momentum."),
        _it("Net profit margin vs industry", r_row.get("net_margin", np.nan), *b["net_margin"], 15, "Bottom-line profitability."),
    ]
    return weighted_score(items)


def forensic_risk(beneish_row, flags_year: pd.DataFrame, has_prior: bool, anomaly_score) -> dict:
    """Reverse scored: more / more severe red flags => LOWER score."""
    m = np.nan
    note_m = "Beneish M-Score (lower = safer). -2.5 or lower scores 100; -1.2 or higher scores 0."
    if beneish_row is not None and bool(beneish_row.get("reliable", False)):
        m = beneish_row.get("M_score", np.nan)
    elif beneish_row is not None:
        note_m += " (excluded: first year or too many missing inputs)"
    rule_flags = flags_year[flags_year["alert"] != "Beneish M-Score above screening threshold"] if not flags_year.empty else flags_year
    pen = sum(FLAG_PENALTY[s] for s in rule_flags["severity"]) if not rule_flags.empty else 0
    flag_score = max(0.0, 100.0 - pen) if has_prior else np.nan
    items = [
        _it("Beneish M-Score", m, -1.2, -2.5, 40, note_m),
        dict(name="Red-flag severity (penalty-based)", value=float(pen) if has_prior else np.nan, bad=100, good=0, weight=40,
             score=flag_score,
             note="Starts at 100; each High flag -12, Medium -6, Low -2 (floor 0). Anomaly and Beneish alerts are scored separately."),
        dict(name="Peer-panel anomaly score", value=anomaly_score, bad=1.0, good=0.0, weight=20,
             score=(100.0 * (1.0 - anomaly_score)) if not isnan(anomaly_score) else np.nan,
             note="Isolation Forest outlier score versus the peer panel (0 = typical, 1 = most unusual)."),
    ]
    return weighted_score(items)


def compute_fics_year(year, ctx) -> dict:
    """ctx: dict of frames produced by pipeline (prepared, ratios, eq, altman, beneish, flags, anomaly)."""
    d, r, eq, z, bn = ctx["raw"], ctx["ratios"], ctx["eq"], ctx["altman"], ctx["beneish"]
    sector = ctx["sector"]
    years = list(d.index)
    i = years.index(year)
    fcf_hist = [d.at[yy, "fcf"] for yy in years[max(0, i - 2): i + 1]]
    comps = {
        "Earnings Quality": earnings_quality_score(eq.loc[year]),
        "Cash Flow Sustainability": cash_flow_sustainability(eq.loc[year], r.loc[year], d.loc[year], fcf_hist),
        "Financial Stability": financial_stability(r.loc[year], z.loc[year], sector),
        "Forensic Risk": forensic_risk(bn.loc[year] if year in bn.index else None,
                                       ctx["flags"][ctx["flags"]["fiscal_year"] == year],
                                       i > 0,
                                       ctx["anomaly_scores"].at[year, "anomaly_score"] if year in ctx["anomaly_scores"].index else np.nan),
        "Operating Performance": operating_performance(r.loc[year], sector),
    }
    avail = {k: v for k, v in comps.items() if not isnan(v["score"])}
    wsum = sum(FICS_WEIGHTS[k] for k in avail)
    if wsum == 0:
        return dict(fics=np.nan, completeness=0.0, band="Not scorable", colour="slate", components=comps,
                    contributions={k: np.nan for k in comps}, effective_weights={k: 0.0 for k in comps})
    eff = {k: (FICS_WEIGHTS[k] / wsum if k in avail else 0.0) for k in comps}
    fics = sum(comps[k]["score"] * eff[k] for k in avail)
    completeness = sum(FICS_WEIGHTS[k] * comps[k]["completeness"] for k in comps)
    contrib = {k: (comps[k]["score"] * eff[k] if k in avail else np.nan) for k in comps}
    name, colour = band(fics)
    return dict(fics=fics, completeness=completeness, band=name, colour=colour, components=comps,
                contributions=contrib, effective_weights=eff)
