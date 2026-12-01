import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest


def make_df(**over):
    """Hand-built two-year company used for manual verification (numbers chosen for easy arithmetic)."""
    base = {
        "company": ["T", "T"], "fiscal_year": [2023, 2024], "statement_basis": ["Consolidated"] * 2, "unit": ["INR crore"] * 2,
        "data_status": ["SYNTHETIC DEMO DATA"] * 2, "source": ["unit test"] * 2, "source_url": [""] * 2,
        "revenue": [1000.0, 1200.0], "cogs": [600.0, 750.0], "sga": [100.0, 110.0], "ebitda": [300.0, 340.0],
        "depreciation": [50.0, 60.0], "ebit": [250.0, 280.0], "other_income": [10.0, 12.0], "finance_costs": [40.0, 70.0],
        "pbt": [220.0, 222.0], "tax": [55.0, 55.5], "net_profit": [165.0, 166.5],
        "total_assets": [2000.0, 2400.0], "current_assets": [800.0, 1000.0], "cash": [100.0, 90.0],
        "receivables": [100.0, 180.0], "inventories": [150.0, 200.0], "current_liabilities": [500.0, 600.0],
        "payables": [120.0, 130.0], "short_term_borrowings": [100.0, 200.0], "long_term_borrowings": [400.0, 500.0],
        "total_debt": [500.0, 700.0], "equity": [1000.0, 1166.5], "retained_earnings": [600.0, 766.5],
        "tangible_assets": [900.0, 1100.0], "cfo": [180.0, 120.0], "cfi": [-200.0, -250.0], "cff": [30.0, 140.0],
        "capex": [200.0, 250.0], "fcf": [-20.0, -130.0], "market_cap": [2500.0, 2600.0],
        "related_party_txn": [20.0, 30.0], "contingent_liabilities": [100.0, 110.0],
        "auditor_qualification": [None, None], "accounting_policy_change": [None, None],
    }
    base.update(over)
    return pd.DataFrame(base)


@pytest.fixture
def df2():
    return make_df()
