"""Anomaly detection on historical financial indicators.

Two complementary methods (anomalies are statistical outliers, NOT automatically fraud):
 1. Isolation Forest fitted on the PEER PANEL (all company-years sharing basis/unit), which gives
    enough observations to be meaningful; the selected company's rows are scored against it.
 2. Robust z-scores (median / MAD) of the company's own year-on-year indicators vs its own history,
    which explain WHICH metric moved unusually.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from .utils import isnan

FEATURES = ["revenue_growth", "ebitda_margin", "net_margin", "cash_conversion", "accrual_ratio",
            "recv_divergence", "debt_to_ebitda", "interest_coverage", "current_ratio", "ccc", "cfo_to_debt"]
CLIP = {"debt_to_ebitda": (-5, 20), "interest_coverage": (-20, 50), "recv_divergence": (-1, 1.5),
        "cash_conversion": (-3, 5), "ccc": (-100, 200)}
LABELS = {"revenue_growth": "Revenue growth", "ebitda_margin": "EBITDA margin", "net_margin": "Net margin",
          "cash_conversion": "CFO / net profit", "accrual_ratio": "Accrual ratio",
          "recv_divergence": "Receivables vs revenue growth gap", "debt_to_ebitda": "Debt / EBITDA",
          "interest_coverage": "Interest coverage", "current_ratio": "Current ratio", "ccc": "Cash conversion cycle",
          "cfo_to_debt": "CFO / total debt"}


def feature_frame(ratios: pd.DataFrame, eq: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=ratios.index)
    for k in FEATURES:
        if k in ratios.columns:
            f[k] = ratios[k]
        elif k in eq.columns:
            f[k] = eq[k]
        else:
            f[k] = np.nan
    for k, (lo, hi) in CLIP.items():
        f[k] = f[k].clip(lo, hi)
    return f


def detect_panel_anomalies(panel: pd.DataFrame, min_rows: int = 8, contamination: float = 0.1) -> pd.DataFrame:
    """panel: MultiIndex (company, fiscal_year) x FEATURES.
    Returns the same index with anomaly_score (0..1, higher = more unusual), is_anomaly, top_driver."""
    out = pd.DataFrame(index=panel.index, columns=["anomaly_score", "is_anomaly", "top_driver", "driver_z"], dtype=object)
    out["anomaly_score"] = np.nan
    out["is_anomaly"] = False
    usable = panel[panel.notna().mean(axis=1) >= 0.5]
    if len(usable) < min_rows:
        return out
    med = usable.median()
    X = usable.fillna(med)
    mad = (X - med).abs().median().replace(0, np.nan)
    scale = (mad * 1.4826).fillna(X.std().replace(0, np.nan)).fillna(1.0)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
    iso.fit(X.values)
    raw = -iso.score_samples(X.values)          # higher = more anomalous (roughly 0.3-0.8)
    lo, hi = raw.min(), raw.max()
    norm = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
    pred = iso.predict(X.values) == -1
    z = (X - med) / scale
    for i, idx in enumerate(X.index):
        out.at[idx, "anomaly_score"] = float(norm[i])
        out.at[idx, "is_anomaly"] = bool(pred[i])
        k = z.loc[idx].abs().idxmax()
        out.at[idx, "top_driver"] = k
        out.at[idx, "driver_z"] = float(z.loc[idx, k])
    out["anomaly_score"] = pd.to_numeric(out["anomaly_score"])
    out["is_anomaly"] = out["is_anomaly"].astype(bool)
    return out


def own_history_zscores(features: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """Robust z-score of each feature against the company's own history (needs >=4 years).
    Returns long table of unusual movements."""
    rows = []
    if len(features) < 4:
        return pd.DataFrame(columns=["fiscal_year", "metric", "value", "z", "median"])
    for k in features.columns:
        s = features[k].dropna()
        if len(s) < 4:
            continue
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        if mad == 0 or isnan(mad):
            continue
        for y, v in s.items():
            z = (v - med) / mad
            if abs(z) >= threshold:
                rows.append(dict(fiscal_year=y, metric=k, value=v, z=z, median=med))
    return pd.DataFrame(rows, columns=["fiscal_year", "metric", "value", "z", "median"])


def anomaly_alerts(company_scores: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Convert anomalous company-years into alert rows (severity capped at Medium - outliers are not fraud)."""
    rows = []
    prev = None
    for y in company_scores.index:
        row = company_scores.loc[y]
        if bool(row.get("is_anomaly", False)):
            k = row["top_driver"]
            cur = features.at[y, k] if (k in features.columns and not isnan(k)) else np.nan
            pv = features.at[prev, k] if (prev is not None and k in features.columns) else np.nan
            sev = "Medium" if row["anomaly_score"] >= 0.8 else "Low"
            rows.append(dict(alert="Statistical anomaly in financial profile", severity=sev, fiscal_year=y,
                             metric=LABELS.get(k, k), current=cur, previous=pv,
                             why=(f"Isolation Forest scores FY{str(y)[-2:]} as unusual versus the peer panel "
                                  f"(score {row['anomaly_score']:.2f}); most atypical indicator: {LABELS.get(k, k)}."),
                             investigation="Anomalies are not proof of misstatement. Check whether the move reflects a "
                                           "real business event (M&A, capex cycle, price shock) before escalating."))
        prev = y
    return pd.DataFrame(rows, columns=["alert", "severity", "fiscal_year", "metric", "current", "previous", "why", "investigation"])
