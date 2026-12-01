import numpy as np
import pandas as pd
import pytest
from conftest import make_df
from modules.utils import safe_div, growth, scale, weighted_score, avg_balance
from modules.financial_ratios import compute_ratios, prepare
from modules.earnings_quality import compute_eq_metrics, earnings_quality_score, eq_signals


def test_safe_div_zero_and_nan():
    assert np.isnan(safe_div(1, 0))
    assert np.isnan(safe_div(np.nan, 5))
    assert safe_div(6, 3) == 2
    s = safe_div(pd.Series([1.0, 2.0]), pd.Series([0.0, 4.0]))
    assert np.isnan(s.iloc[0]) and s.iloc[1] == 0.5


def test_growth_negative_base_uses_abs():
    g = growth(pd.Series([-100.0, -50.0]))
    assert g.iloc[1] == pytest.approx(0.5)      # loss halved = +50% improvement
    assert np.isnan(growth(pd.Series([0.0, 5.0])).iloc[1])


def test_scale_both_directions():
    assert scale(1.0, 0.3, 1.0) == 100 and scale(0.3, 0.3, 1.0) == 0 and scale(0.65, 0.3, 1.0) == pytest.approx(50)
    assert scale(0.0, 0.10, 0.0) == 100 and scale(0.2, 0.10, 0.0) == 0           # lower-is-better
    assert np.isnan(scale(np.nan, 0, 1))


def test_ratios_hand_checked(df2):
    r = compute_ratios(df2)
    y = 2024
    assert r.at[y, "revenue_growth"] == pytest.approx(0.20)                    # 1200/1000 - 1
    assert r.at[y, "ebitda_margin"] == pytest.approx(340 / 1200)
    assert r.at[y, "net_margin"] == pytest.approx(166.5 / 1200)
    assert r.at[y, "current_ratio"] == pytest.approx(1000 / 600)
    assert r.at[y, "quick_ratio"] == pytest.approx((1000 - 200) / 600)
    assert r.at[y, "working_capital"] == 400
    assert r.at[y, "debt_to_equity"] == pytest.approx(700 / 1166.5)
    assert r.at[y, "debt_to_ebitda"] == pytest.approx(700 / 340)
    assert r.at[y, "interest_coverage"] == pytest.approx(280 / 70)
    assert r.at[y, "net_debt"] == 610
    # average-balance based
    assert r.at[y, "roe"] == pytest.approx(166.5 / ((1000 + 1166.5) / 2))
    ce = lambda ta, cl: ta - cl
    assert r.at[y, "roce"] == pytest.approx(280 / ((ce(2000, 500) + ce(2400, 600)) / 2))
    assert r.at[y, "receivable_days"] == pytest.approx(((100 + 180) / 2) / 1200 * 365)
    assert r.at[y, "inventory_days"] == pytest.approx(((150 + 200) / 2) / 750 * 365)
    assert r.at[y, "payable_days"] == pytest.approx(((120 + 130) / 2) / 750 * 365)
    assert r.at[y, "ccc"] == pytest.approx(r.at[y, "receivable_days"] + r.at[y, "inventory_days"] - r.at[y, "payable_days"])
    # first year falls back to closing balance
    assert r.at[2023, "receivable_days"] == pytest.approx(100 / 1000 * 365)


def test_zero_denominators_and_negative_values():
    d = make_df(equity=[0.0, -50.0], finance_costs=[0.0, 0.0], ebitda=[300.0, -10.0], net_profit=[165.0, -20.0], current_liabilities=[0.0, 0.0])
    r = compute_ratios(d)
    assert np.isnan(r.at[2023, "debt_to_equity"]) and np.isnan(r.at[2024, "debt_to_equity"])  # zero / negative equity -> n.m.
    assert np.isnan(r.at[2024, "debt_to_ebitda"])                                               # negative EBITDA -> n.m.
    assert r.at[2023, "interest_coverage"] == 99.0                                              # debt-free cap
    assert np.isnan(r.at[2023, "current_ratio"])                                                # zero CL
    eq = compute_eq_metrics(d)
    assert np.isnan(eq.at[2024, "cash_conversion"])                                             # negative profit -> n.m.


def test_missing_values_stay_missing():
    d = make_df(receivables=[np.nan, np.nan], total_debt=[np.nan, np.nan], short_term_borrowings=[np.nan, np.nan])
    r = compute_ratios(d)
    assert np.isnan(r.at[2024, "receivable_days"]) and np.isnan(r.at[2024, "total_debt"])


def test_total_debt_derived_only_from_complete_components():
    d = make_df(total_debt=[np.nan, np.nan])
    assert prepare(d).at[2024, "total_debt"] == 700


def test_incorrect_formats_do_not_crash():
    d = make_df(revenue=["abc", "1,200"], net_profit=["", None])
    r = compute_ratios(d)
    assert r.shape[0] == 2


def test_cash_flow_metrics(df2):
    eq = compute_eq_metrics(df2)
    y = 2024
    assert eq.at[y, "cash_conversion"] == pytest.approx(120 / 166.5)
    assert eq.at[y, "fcf"] == -130
    assert eq.at[y, "accrual_ratio"] == pytest.approx((166.5 - 120) / ((2000 + 2400) / 2))
    assert eq.at[y, "cfo_to_debt"] == pytest.approx(120 / 700)
    assert eq.at[y, "recv_divergence"] == pytest.approx(0.8 - 0.2)                              # receivables +80% vs revenue +20%
    assert eq.at[y, "inv_divergence"] == pytest.approx((200 / 150 - 1) - 0.2)
    sig = eq_signals(eq, y)
    assert any("Receivables" in s for s in sig) and any("cash conversion" in s.lower() for s in sig)


def test_weighted_score_renormalises_missing():
    r = weighted_score([dict(name="a", value=1.0, bad=0, good=1, weight=50), dict(name="b", value=np.nan, bad=0, good=1, weight=50)])
    assert r["score"] == 100 and r["completeness"] == 0.5          # missing data neither raises nor lowers the score
    r2 = weighted_score([dict(name="a", value=np.nan, bad=0, good=1, weight=100)])
    assert np.isnan(r2["score"]) and r2["completeness"] == 0
