"""Small numeric helpers shared by all calculation modules."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def safe_div(a, b):
    """a / b that returns NaN (never inf, never an exception) for zero or missing inputs.
    Works for scalars, numpy arrays and pandas Series."""
    a_ = np.asarray(a, dtype=float)
    b_ = np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        out = np.where((b_ == 0) | np.isnan(b_) | np.isnan(a_), np.nan, a_ / b_)
    if isinstance(a, pd.Series):
        return pd.Series(out, index=a.index)
    if isinstance(b, pd.Series):
        return pd.Series(out, index=b.index)
    if np.ndim(out) == 0:
        return float(out)
    return out


def growth(s: pd.Series) -> pd.Series:
    """Year-on-year growth using |previous| in the denominator so the sign is meaningful
    when the base is negative. A zero or missing base gives NaN."""
    prev = s.shift(1)
    return safe_div(s - prev, prev.abs())


def pct_change_scalar(cur, prev):
    return safe_div(cur - prev, abs(prev)) if not (isnan(cur) or isnan(prev)) else float("nan")


def avg_balance(s: pd.Series) -> pd.Series:
    """Average of opening and closing balance. For the first period (no opening balance)
    or when the opening balance is missing, the closing balance is used."""
    prev = s.shift(1)
    return pd.Series(np.where(prev.isna(), s, (s + prev) / 2), index=s.index)


def scale(x, bad, good):
    """Linear 0-100 score. x == bad -> 0, x == good -> 100, clipped. Works in either direction
    (bad > good means lower is better). NaN in -> NaN out (missing data is never scored)."""
    if x is None or isnan(x):
        return float("nan")
    if good == bad:
        return float("nan")
    t = (x - bad) / (good - bad)
    return float(min(1.0, max(0.0, t)) * 100.0)


def isnan(x) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x)) or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def weighted_score(items):
    """items: iterable of dicts with keys name, value, bad, good, weight, (optional) note, fmt.
    Missing (NaN) items are excluded and the remaining weights are re-normalised, so missing data
    neither inflates nor deflates the score; `completeness` reports the share of weight available.
    Returns dict(score, completeness, details)."""
    items = list(items)
    total_w = sum(i["weight"] for i in items) or 1.0
    avail = []
    details = []
    for it in items:
        sc = it.get("score")
        if sc is None:
            sc = scale(it["value"], it["bad"], it["good"])
        ok = not isnan(sc)
        details.append({**it, "score": sc, "available": ok})
        if ok:
            avail.append((sc, it["weight"]))
    aw = sum(w for _, w in avail)
    if aw == 0:
        return {"score": float("nan"), "completeness": 0.0, "details": _finish(details, 0)}
    score = sum(s * w for s, w in avail) / aw
    return {"score": score, "completeness": aw / total_w, "details": _finish(details, aw)}


def _finish(details, aw):
    for d in details:
        d["contribution"] = (d["score"] * d["weight"] / aw) if (d["available"] and aw) else float("nan")
    return details


def fmt_num(x, kind="amt", digits=1):
    """Format numbers for display. 'n.a.' for missing."""
    if x is None or isnan(x):
        return "n.a."
    if kind == "pct":
        return f"{x * 100:,.{digits}f}%"
    if kind == "x":
        return f"{x:,.2f}x"
    if kind == "days":
        return f"{x:,.0f} d"
    if kind == "score":
        return f"{x:,.1f}"
    if kind == "ratio":
        return f"{x:,.2f}"
    return f"{x:,.{digits}f}"
