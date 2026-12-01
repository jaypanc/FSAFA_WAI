"""Altman Z-Score family. The model is chosen from the company's classification and data
availability - the original public-manufacturer model is NOT applied blindly to everything.

  Original Z   (public manufacturers; needs market value of equity)
     Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 1.0 X5        zones: >2.99 safe | 1.81-2.99 grey | <1.81 distress
  Z'  (private firms / manufacturers without market data; X4 uses BOOK equity)
     Z' = 0.717 X1 + 0.847 X2 + 3.107 X3 + 0.420 X4 + 0.998 X5   zones: >2.90 | 1.23-2.90 | <1.23
  Z'' (non-manufacturers; emerging-market variant with +3.25 constant)
     Z'' = 3.25 + 6.56 X1 + 3.26 X2 + 6.72 X3 + 1.05 X4          zones: >5.85 | 4.15-5.85 | <4.15

  X1 = Working capital / Total assets      X2 = Retained earnings / Total assets
  X3 = EBIT / Total assets                 X4 = Equity value (market or book) / Total liabilities
  X5 = Sales / Total assets
Total liabilities = Total assets - Shareholders' equity.
EBIT here is operating EBIT; other income is excluded (conservative).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .financial_ratios import prepare
from .utils import safe_div, isnan

MODELS = {
    "Z": dict(name="Original Altman Z-Score (public manufacturing)",
              safe=2.99, distress=1.81, const=0.0, w=(1.2, 1.4, 3.3, 0.6, 1.0), x4="market"),
    "Z_prime": dict(name="Altman Z'-Score (private / manufacturing without market data)",
                    safe=2.90, distress=1.23, const=0.0, w=(0.717, 0.847, 3.107, 0.420, 0.998), x4="book"),
    "Z_double_prime": dict(name="Altman Z''-Score, emerging-market variant (non-manufacturing)",
                           safe=5.85, distress=4.15, const=3.25, w=(6.56, 3.26, 6.72, 1.05, 0.0), x4="book"),
}


def select_model(sector_type: str, d: pd.DataFrame) -> str:
    """Choose the model once per company so the historical trend is like-for-like."""
    if sector_type == "non_manufacturing":
        return "Z_double_prime"
    mc = d["market_cap"] if "market_cap" in d else pd.Series(dtype=float)
    if mc.notna().mean() >= 0.8 and mc.notna().any():
        return "Z"
    return "Z_prime"


def zone(z: float, model: str) -> str:
    if isnan(z):
        return "n.a."
    m = MODELS[model]
    if z > m["safe"]:
        return "Safe"
    if z >= m["distress"]:
        return "Grey"
    return "Distress"


def compute_altman(df: pd.DataFrame, sector_type: str = "manufacturing", model: str | None = None) -> pd.DataFrame:
    d = prepare(df)
    model = model or select_model(sector_type, d)
    m = MODELS[model]
    ta = d["total_assets"]
    tl = ta - d["equity"]
    x = pd.DataFrame(index=d.index)
    x["X1"] = safe_div(d["current_assets"] - d["current_liabilities"], ta)
    x["X2"] = safe_div(d["retained_earnings"], ta)
    x["X3"] = safe_div(d["ebit"], ta)
    eqv = d["market_cap"] if m["x4"] == "market" else d["equity"]
    x["X4"] = safe_div(eqv, tl.where(tl > 0))
    x["X5"] = safe_div(d["revenue"], ta)
    w = m["w"]
    z = m["const"] + w[0] * x["X1"] + w[1] * x["X2"] + w[2] * x["X3"] + w[3] * x["X4"] + w[4] * x["X5"]
    x["Z"] = z  # NaN propagates if any ratio is missing (never silently zero-filled)
    x["zone"] = [zone(v, model) for v in z]
    x["model"] = model
    x["model_name"] = m["name"]
    x["safe_threshold"] = m["safe"]
    x["distress_threshold"] = m["distress"]
    x.index.name = "fiscal_year"
    return x
