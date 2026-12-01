import numpy as np
import pytest
from conftest import make_df
from modules.altman_model import compute_altman, select_model, zone, MODELS


def test_original_z_hand_checked(df2):
    z = compute_altman(df2, "manufacturing").loc[2024]
    ta = 2400
    x1, x2, x3 = (1000 - 600) / ta, 766.5 / ta, 280 / ta
    x4, x5 = 2600 / (2400 - 1166.5), 1200 / ta
    assert z["model"] == "Z"
    assert z["Z"] == pytest.approx(1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5)


def test_model_selection():
    d = make_df()
    assert select_model("manufacturing", d.set_index("fiscal_year")) == "Z"
    nm = make_df(market_cap=[np.nan, np.nan])
    assert select_model("manufacturing", nm.set_index("fiscal_year")) == "Z_prime"
    assert select_model("non_manufacturing", d.set_index("fiscal_year")) == "Z_double_prime"


def test_z_prime_uses_book_equity():
    d = make_df(market_cap=[np.nan, np.nan])
    z = compute_altman(d, "manufacturing").loc[2024]
    ta = 2400
    exp = 0.717 * 400 / ta + 0.847 * 766.5 / ta + 3.107 * 280 / ta + 0.420 * 1166.5 / (ta - 1166.5) + 0.998 * 1200 / ta
    assert z["Z"] == pytest.approx(exp)


def test_z_double_prime_constant():
    z = compute_altman(make_df(), "non_manufacturing").loc[2024]
    ta = 2400
    exp = 3.25 + 6.56 * 400 / ta + 3.26 * 766.5 / ta + 6.72 * 280 / ta + 1.05 * 1166.5 / (ta - 1166.5)
    assert z["Z"] == pytest.approx(exp)


def test_zones_and_missing():
    assert zone(3.5, "Z") == "Safe" and zone(2.0, "Z") == "Grey" and zone(1.0, "Z") == "Distress" and zone(np.nan, "Z") == "n.a."
    z = compute_altman(make_df(retained_earnings=[np.nan, np.nan]))
    assert np.isnan(z.at[2024, "Z"])          # missing input -> no score (never zero-filled)
