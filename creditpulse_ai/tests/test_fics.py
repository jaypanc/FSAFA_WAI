import os
import numpy as np
import pandas as pd
import pytest
from modules import fics_scoring as fs, database, data_loader, pipeline, config
from modules.config import FICS_WEIGHTS
from modules.red_flags import detect_red_flags
from modules.anomaly_detection import detect_panel_anomalies, FEATURES
from modules.credit_risk import suggested_action
from modules import data_validation as dv
from conftest import make_df


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    os.environ["CREDITPULSE_DB"] = str(tmp_path_factory.mktemp("db") / "t.db")
    data_loader.ensure_seeded()
    return pipeline.analyze_universe(database.load_financials(), "Consolidated", "INR crore")


def test_weights_sum_to_one():
    assert sum(FICS_WEIGHTS.values()) == pytest.approx(1.0)
    assert FICS_WEIGHTS == {"Earnings Quality": .25, "Cash Flow Sustainability": .25, "Financial Stability": .20, "Forensic Risk": .20, "Operating Performance": .10}


def test_fics_equals_weighted_components(universe):
    f = universe["Demo Industrial Cement Ltd"]["fics"][2026]
    manual = sum(FICS_WEIGHTS[k] * v["score"] for k, v in f["components"].items())
    assert f["fics"] == pytest.approx(manual)               # all components available -> plain weighted sum
    assert 0 <= f["fics"] <= 100


def test_bands():
    assert fs.band(85)[0] == "Strong Financial Position" and fs.band(70)[0] == "Moderate Risk"
    assert fs.band(55)[0] == "Elevated Risk" and fs.band(49.9)[0] == "High Risk"


def test_demo_storyline_is_detected(universe):
    a = universe["Demo Industrial Cement Ltd"]
    t = a["fics_trend"]["fics"]
    assert t[2026] < t[2024] < t[2023]                       # deteriorating
    assert t[2026] < 50                                       # High Risk by FY26
    assert bool(a["beneish"].at[2026, "flagged"])
    names = set(a["flags"][a["flags"]["fiscal_year"] == 2026]["alert"])
    assert {"Receivables growing faster than revenue", "Persistent negative free cash flow", "Net profit rising while operating cash flow falls"} <= names
    assert a["altman"].at[2026, "zone"] == "Safe"             # leverage-only models miss it - that is the demo point
    healthy = universe["Demo Peer Beta Cement"]["fics"][2026]["fics"]
    assert healthy > 80 > t[2026]


def test_forensic_reverse_scored():
    clean = fs.forensic_risk({"M_score": -2.8, "reliable": True}, pd.DataFrame(columns=["alert", "severity"]), True, 0.1)
    dirty_flags = pd.DataFrame({"alert": ["a", "b", "c"], "severity": ["High", "High", "Medium"]})
    dirty = fs.forensic_risk({"M_score": -1.0, "reliable": True}, dirty_flags, True, 0.9)
    # dirty: Beneish 0 pts, flags 100-30=70 pts, anomaly 10 pts -> (0*40 + 70*40 + 10*20)/100 = 30
    assert clean["score"] > 80 and dirty["score"] == pytest.approx(30.0) and clean["score"] > dirty["score"]


def test_missing_data_not_inflating(universe):
    a = universe["Demo Industrial Cement Ltd"]
    first = a["fics"][2022]
    assert first["completeness"] < 1.0                        # first year lacks growth/Beneish inputs
    assert not np.isnan(first["fics"])


def test_fics_survives_incomplete_company():
    d = make_df(cogs=[np.nan] * 2, sga=[np.nan] * 2, cfo=[np.nan] * 2, receivables=[np.nan] * 2)
    a = pipeline._analyze_one("T", d, *_pre(d), "Cement", "manufacturing", "Consolidated")
    assert set(a["fics"]) == {2023, 2024}
    assert a["fics"][2024]["completeness"] < 1.0


def _pre(d):
    from modules.financial_ratios import compute_ratios
    from modules.earnings_quality import compute_eq_metrics
    from modules.anomaly_detection import feature_frame
    r, eq = compute_ratios(d), compute_eq_metrics(d)
    sc = pd.DataFrame(index=r.index, columns=["anomaly_score", "is_anomaly", "top_driver", "driver_z"])
    return r, eq, feature_frame(r, eq), sc


def test_anomaly_detection_flags_outlier():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.05, size=(24, len(FEATURES)))
    base[-1] = 8.0
    idx = pd.MultiIndex.from_product([[f"c{i}" for i in range(6)], [2022, 2023, 2024, 2025]], names=["company", "fiscal_year"])
    panel = pd.DataFrame(base, index=idx, columns=FEATURES)
    out = detect_panel_anomalies(panel)
    assert out["anomaly_score"].idxmax() == idx[-1] and bool(out.loc[idx[-1], "is_anomaly"])
    assert detect_panel_anomalies(panel.iloc[:4])["anomaly_score"].isna().all()   # too few rows -> no result


def test_suggested_action_never_rejects_on_score_alone():
    none = pd.DataFrame(columns=["severity"])
    assert suggested_action(40, 1.0, none, False, "High Risk")["action"] == "Enhanced due diligence required"
    assert suggested_action(90, 1.0, none, False, "Strong")["level"] == 1
    assert suggested_action(np.nan, 0, none, False, "n.a.")["level"] == 4


def test_validation_catches_problems():
    d = make_df(unit=["INR crore", "USD m"])
    assert dv.has_errors(dv.validate(d))
    dup = pd.concat([make_df(), make_df()], ignore_index=True)
    assert "Duplicate period" in set(dv.validate(dup)["check"])
    assert dv.has_errors(dv.validate(make_df().drop(columns=["unit"])))
    gap = make_df(fiscal_year=[2021, 2024])
    assert "Gap in fiscal years" in set(dv.validate(gap)["check"])
    assert dv.validate(make_df()).query("level=='error'").empty


def test_parse_fiscal_year():
    p = data_loader.parse_fiscal_year
    assert p("FY24") == 2024 and p("2023-24") == 2024 and p(2022.0) == 2022 and p("FY2025") == 2025 and np.isnan(p("xx"))


def test_demo_data_is_internally_consistent():
    d = pd.read_csv(config.SAMPLE_CSV)
    assert (d["data_status"] == config.STATUS_SYNTH).all()
    for _, r in d.iterrows():
        assert abs(r.revenue - r.cogs - r.sga - r.ebitda) < 1.01
        assert abs(r.ebitda - r.depreciation - r.ebit) < 0.01
        assert abs(r.ebit + r.other_income - r.finance_costs - r.pbt) < 0.2
        assert abs(r.pbt - r.tax - r.net_profit) < 0.2
        assert abs(r.short_term_borrowings + r.long_term_borrowings - r.total_debt) < 0.2
        assert abs(r.cfo - r.capex - r.fcf) < 0.2
    for _, g in d.groupby("company"):
        g = g.sort_values("fiscal_year")
        plug = (g.total_assets - g.equity - g.total_debt - g.payables).round(0)
        assert plug.nunique() == 1                                   # balance sheet balances every year (constant other liabilities)
        cash_roll = g.cash.shift(1) + g.cfo + g.cfi + g.cff
        assert ((cash_roll - g.cash).abs().dropna() < 0.5).all()      # cash roll-forward ties to the cash-flow statement
