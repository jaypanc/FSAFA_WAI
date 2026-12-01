"""Orchestrates every engine into one analysis bundle per company (UI- and AI-friendly)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import database
from .financial_ratios import prepare, compute_ratios
from .earnings_quality import compute_eq_metrics, eq_scores, eq_signals
from .beneish_model import compute_beneish
from .altman_model import compute_altman
from .red_flags import detect_red_flags, SEV_RANK
from .anomaly_detection import feature_frame, detect_panel_anomalies, anomaly_alerts, own_history_zscores
from .fics_scoring import compute_fics_year
from .credit_risk import credit_indicators, deterioration_signals, suggested_action
from .data_validation import completeness_pct
from .utils import isnan


def _meta_lookup() -> dict:
    cl = database.list_companies()
    return {r["name"]: r for _, r in cl.iterrows()}


def analyze_universe(all_df: pd.DataFrame, basis: str, unit: str | None = None) -> dict:
    """Analyse every company that has data on the same statement basis (and unit).
    Returns {company: analysis_dict}. Companies with another basis/unit are listed in result['_excluded']."""
    metas = _meta_lookup()
    d = all_df[all_df["statement_basis"] == basis]
    excluded = {}
    if unit:
        bad = d[d["unit"] != unit]["company"].unique().tolist()
        for c in bad:
            excluded[c] = f"unit differs from {unit}"
        d = d[d["unit"] == unit]
    other_basis = set(all_df["company"].unique()) - set(d["company"].unique()) - set(excluded)
    for c in other_basis:
        excluded[c] = f"no {basis} statements"
    # pass 1: ratios + features for panel
    pre = {}
    panel_parts = []
    for comp, g in d.groupby("company"):
        r = compute_ratios(g)
        eq = compute_eq_metrics(g)
        feats = feature_frame(r, eq)
        pre[comp] = (g, r, eq, feats)
        f = feats.copy()
        f.index = pd.MultiIndex.from_product([[comp], f.index], names=["company", "fiscal_year"])
        panel_parts.append(f)
    panel = pd.concat(panel_parts) if panel_parts else pd.DataFrame()
    panel_scores = detect_panel_anomalies(panel) if not panel.empty else pd.DataFrame()
    out = {}
    for comp, (g, r, eq, feats) in pre.items():
        m = metas.get(comp, {})
        sector = m.get("sector") if isinstance(m, dict) or hasattr(m, "get") else "Cement"
        sector = sector if isinstance(sector, str) and sector else "Cement"
        stype = m.get("sector_type") if hasattr(m, "get") else "manufacturing"
        stype = stype if isinstance(stype, str) and stype else "manufacturing"
        sc = panel_scores.xs(comp, level="company") if (not panel_scores.empty and comp in panel_scores.index.get_level_values(0)) \
            else pd.DataFrame(index=r.index, columns=["anomaly_score", "is_anomaly", "top_driver", "driver_z"])
        out[comp] = _analyze_one(comp, g, r, eq, feats, sc, sector, stype, basis)
    out["_excluded"] = excluded
    return out


def _analyze_one(comp, g, r, eq, feats, anomaly_scores, sector, stype, basis) -> dict:
    raw = prepare(g)
    bn = compute_beneish(g)
    z = compute_altman(g, stype)
    flags = detect_red_flags(g, ratios=r, beneish=bn)
    a_alerts = anomaly_alerts(anomaly_scores, feats) if "is_anomaly" in anomaly_scores else pd.DataFrame()
    ctx = dict(raw=raw, ratios=r, eq=eq, altman=z, beneish=bn, flags=flags, anomaly_scores=anomaly_scores, sector=sector)
    fics = {y: compute_fics_year(y, ctx) for y in raw.index}
    trend = pd.DataFrame({
        "fics": {y: v["fics"] for y, v in fics.items()},
        "completeness": {y: v["completeness"] for y, v in fics.items()},
        "band": {y: v["band"] for y, v in fics.items()},
        **{k: {y: v["components"][k]["score"] for y, v in fics.items()} for k in fics[raw.index[-1]]["components"]},
    })
    trend.index.name = "fiscal_year"
    last = g.iloc[-1]
    all_alerts = pd.concat([flags, a_alerts], ignore_index=True) if not a_alerts.empty else flags
    if not all_alerts.empty:
        all_alerts["_r"] = all_alerts["severity"].map(SEV_RANK)
        all_alerts = all_alerts.sort_values(["fiscal_year", "_r"], ascending=[False, False]).drop(columns="_r").reset_index(drop=True)
    return dict(
        company=comp, sector=sector, sector_type=stype, basis=basis,
        unit=last.get("unit"), data_status=", ".join(sorted(set(g["data_status"].dropna()))),
        source=last.get("source"), source_url=last.get("source_url"),
        last_updated=g["updated_at"].max() if "updated_at" in g.columns else None,
        years=list(raw.index), raw=raw, ratios=r, eq=eq, eq_scores=eq_scores(eq), beneish=bn, altman=z,
        flags=flags, anomaly_alerts=a_alerts, alerts=all_alerts, anomaly_scores=anomaly_scores, features=feats,
        anomaly_z=own_history_zscores(feats), fics=fics, fics_trend=trend,
        completeness=completeness_pct(g),
    )


def year_view(a: dict, year: int) -> dict:
    """Everything the UI/AI needs for one company-year."""
    f = a["fics"][year]
    al = a["alerts"][a["alerts"]["fiscal_year"] == year] if not a["alerts"].empty else a["alerts"]
    bn_flag = bool(a["beneish"].at[year, "flagged"]) if year in a["beneish"].index else False
    action = suggested_action(f["fics"], f["completeness"], al, bn_flag, f["band"])
    ci = credit_indicators(a["ratios"].loc[year], a["altman"].loc[year])
    det = deterioration_signals(a["ratios"], a["eq"], year)
    return dict(year=year, fics=f, alerts=al, action=action, credit_indicators=ci, deterioration=det,
                eq_signals=eq_signals(a["eq"], year))


def peer_table(analyses: dict, year: int) -> pd.DataFrame:
    rows = []
    for comp, a in analyses.items():
        if comp.startswith("_") or year not in a["years"]:
            continue
        r, eq = a["ratios"].loc[year], a["eq"].loc[year]
        rows.append(dict(company=comp, revenue_growth=r["revenue_growth"], ebitda_margin=r["ebitda_margin"], roce=r["roce"],
                         debt_to_equity=r["debt_to_equity"], interest_coverage=min(r["interest_coverage"], 50) if not isnan(r["interest_coverage"]) else np.nan,
                         cfo_to_np=eq["cash_conversion"], receivable_days=r["receivable_days"],
                         inventory_days=r["inventory_days"], fics=a["fics"][year]["fics"], data_status=a["data_status"]))
    return pd.DataFrame(rows)
