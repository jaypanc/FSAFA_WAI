import numpy as np
import pytest
from conftest import make_df
from modules.beneish_model import compute_beneish, COEF, ORDER
from modules.config import BENEISH_THRESHOLD


def test_components_hand_checked(df2):
    b = compute_beneish(df2).loc[2024]
    assert b["DSRI"] == pytest.approx((180 / 1200) / (100 / 1000))
    assert b["GMI"] == pytest.approx(((1000 - 600) / 1000) / ((1200 - 750) / 1200))
    aq = lambda ca, ppe, ta: 1 - (ca + ppe) / ta
    assert b["AQI"] == pytest.approx(aq(1000, 1100, 2400) / aq(800, 900, 2000))
    assert b["SGI"] == pytest.approx(1.2)
    dep = lambda d, p: d / (d + p)
    assert b["DEPI"] == pytest.approx(dep(50, 900) / dep(60, 1100))
    assert b["SGAI"] == pytest.approx((110 / 1200) / (100 / 1000))
    lev = lambda cl, ltd, ta: (cl + ltd) / ta
    assert b["LVGI"] == pytest.approx(lev(600, 500, 2400) / lev(500, 400, 2000))
    assert b["TATA"] == pytest.approx((166.5 - 120) / 2400)


def test_mscore_formula_and_coefficients(df2):
    b = compute_beneish(df2).loc[2024]
    expected = (-4.84 + 0.920 * b["DSRI"] + 0.528 * b["GMI"] + 0.404 * b["AQI"] + 0.892 * b["SGI"] + 0.115 * b["DEPI"]
                - 0.172 * b["SGAI"] + 4.679 * b["TATA"] - 0.327 * b["LVGI"])
    assert b["M_score"] == pytest.approx(expected)
    assert COEF["DSRI"] == 0.920 and COEF["TATA"] == 4.679 and COEF["SGAI"] == -0.172 and COEF["LVGI"] == -0.327
    assert BENEISH_THRESHOLD == -1.78


def test_first_year_has_no_score(df2):
    assert np.isnan(compute_beneish(df2).at[2023, "M_score"])


def test_missing_inputs_are_neutral_and_reported():
    d = make_df(sga=[np.nan, np.nan])
    b = compute_beneish(d).loc[2024]
    assert "SGAI" in b["imputed"] and b["n_imputed"] == 1
    assert not np.isnan(b["M_score"])


def test_unreliable_when_many_missing():
    d = make_df(sga=[np.nan] * 2, cogs=[np.nan] * 2, depreciation=[np.nan] * 2)
    assert not bool(compute_beneish(d).at[2024, "reliable"])
