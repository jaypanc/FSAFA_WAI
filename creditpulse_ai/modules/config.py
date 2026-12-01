"""Central configuration: field dictionary, benchmarks, thresholds, colours."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "creditpulse.db"
SAMPLE_CSV = DATA_DIR / "sample_financial_data.csv"
TEMPLATE_XLSX = DATA_DIR / "company_data_template.xlsx"

APP_NAME = "CreditPulse AI"
TAGLINE = "Look Beyond Profits. Understand Financial Risk."

STATUS_REAL = "REAL"
STATUS_USER = "USER UPLOADED"
STATUS_SYNTH = "SYNTHETIC DEMO DATA"
DATA_STATUSES = [STATUS_REAL, STATUS_USER, STATUS_SYNTH]

# ---- Identifier / metadata columns -------------------------------------------------
META_FIELDS = ["company", "fiscal_year", "statement_basis", "unit",
               "data_status", "source", "source_url"]
REQUIRED_META = ["company", "fiscal_year", "statement_basis", "unit", "source"]

# ---- Numeric financial fields (all in the same monetary unit, e.g. INR crore) ------
NUMERIC_FIELDS = {
    # Income statement
    "revenue": "Revenue from operations",
    "cogs": "Cost of goods sold / operating cost of sales",
    "sga": "Selling, general & administrative expenses",
    "ebitda": "EBITDA (operating, excl. other income)",
    "depreciation": "Depreciation & amortisation",
    "ebit": "EBIT (operating, excl. other income)",
    "other_income": "Other income",
    "finance_costs": "Finance costs",
    "pbt": "Profit before tax",
    "tax": "Tax expense",
    "net_profit": "Net profit after tax",
    # Balance sheet
    "total_assets": "Total assets",
    "current_assets": "Current assets",
    "cash": "Cash & cash equivalents",
    "receivables": "Trade receivables",
    "inventories": "Inventories",
    "current_liabilities": "Current liabilities",
    "payables": "Trade payables",
    "short_term_borrowings": "Short-term borrowings",
    "long_term_borrowings": "Long-term borrowings",
    "total_debt": "Total debt (ST + LT borrowings)",
    "equity": "Shareholders' equity",
    "retained_earnings": "Retained earnings",
    "tangible_assets": "Tangible assets (net PPE)",
    # Cash-flow statement
    "cfo": "Cash flow from operating activities",
    "cfi": "Cash flow from investing activities",
    "cff": "Cash flow from financing activities",
    "capex": "Capital expenditure (enter as a positive number)",
    "fcf": "Free cash flow (CFO - capex)",
    # Market / per-share
    "market_cap": "Market capitalisation",
    "share_price": "Share price (INR)",
    "eps": "Earnings per share (INR)",
    "shares": "Number of shares (crore)",
    # Disclosures (numeric)
    "related_party_txn": "Related-party transactions (value)",
    "contingent_liabilities": "Contingent liabilities (value)",
}
TEXT_FIELDS = {
    "auditor_qualification": "Auditor qualifications / observations (blank = none disclosed)",
    "accounting_policy_change": "Changes in accounting policy (blank = none disclosed)",
}
FIELDS = list(NUMERIC_FIELDS) + list(TEXT_FIELDS)
ALL_COLUMNS = META_FIELDS + FIELDS

# Core fields used to measure data completeness (optional disclosure / market fields excluded)
CORE_FIELDS = [f for f in NUMERIC_FIELDS if f not in
               ("related_party_txn", "contingent_liabilities", "market_cap",
                "share_price", "eps", "shares", "fcf", "total_debt")]

COLUMN_ALIASES = {
    "revenue_from_operations": "revenue", "sales": "revenue", "total_revenue": "revenue",
    "pat": "net_profit", "net_income": "net_profit", "profit_after_tax": "net_profit",
    "profit_before_tax": "pbt", "d&a": "depreciation", "da": "depreciation",
    "interest_expense": "finance_costs", "finance_cost": "finance_costs",
    "total_equity": "equity", "shareholders_equity": "equity",
    "cash_and_cash_equivalents": "cash", "trade_receivables": "receivables",
    "trade_payables": "payables", "net_ppe": "tangible_assets",
    "cash_flow_from_operations": "cfo", "operating_cash_flow": "cfo",
    "capital_expenditure": "capex", "free_cash_flow": "fcf",
    "financial_year": "fiscal_year", "fy": "fiscal_year", "year": "fiscal_year",
    "basis": "statement_basis", "consolidated_standalone": "statement_basis",
    "market_capitalisation": "market_cap", "no_of_shares": "shares",
}

# ---- Company universe --------------------------------------------------------------
# sector_type drives the Altman model choice: "manufacturing" or "non_manufacturing"
UNIVERSE = [
    {"name": "UltraTech Cement", "ticker": "ULTRACEMCO", "sector": "Cement", "sector_type": "manufacturing"},
    {"name": "Shree Cement", "ticker": "SHREECEM", "sector": "Cement", "sector_type": "manufacturing"},
    {"name": "Ambuja Cements", "ticker": "AMBUJACEM", "sector": "Cement", "sector_type": "manufacturing"},
    {"name": "Dalmia Bharat", "ticker": "DALBHARAT", "sector": "Cement", "sector_type": "manufacturing"},
    {"name": "ACC Limited", "ticker": "ACC", "sector": "Cement", "sector_type": "manufacturing"},
]

# ---- Industry benchmarks as (bad, good) anchors. Documented and editable; they are
# ---- analyst-judgement anchors, NOT statistically derived thresholds.
BENCHMARKS = {
    "Cement": {
        "ebitda_margin": (0.08, 0.22), "ebit_margin": (0.03, 0.15), "net_margin": (0.0, 0.12),
        "roce": (0.04, 0.15), "revenue_growth": (-0.05, 0.10),
        "debt_to_equity": (2.5, 0.5), "debt_to_ebitda": (5.0, 1.5),
        "interest_coverage": (1.5, 6.0), "current_ratio": (0.7, 1.5),
        "cfo_to_debt": (0.05, 0.30), "fcf_margin": (-0.10, 0.05),
    },
    "default": {
        "ebitda_margin": (0.05, 0.20), "ebit_margin": (0.02, 0.12), "net_margin": (0.0, 0.10),
        "roce": (0.04, 0.15), "revenue_growth": (-0.05, 0.10),
        "debt_to_equity": (2.5, 0.5), "debt_to_ebitda": (5.0, 1.5),
        "interest_coverage": (1.5, 6.0), "current_ratio": (0.7, 1.5),
        "cfo_to_debt": (0.05, 0.30), "fcf_margin": (-0.10, 0.05),
    },
}


def benchmarks_for(sector: str | None) -> dict:
    return BENCHMARKS.get(sector or "", BENCHMARKS["default"])


# ---- FICS ---------------------------------------------------------------------------
FICS_WEIGHTS = {
    "Earnings Quality": 0.25,
    "Cash Flow Sustainability": 0.25,
    "Financial Stability": 0.20,
    "Forensic Risk": 0.20,
    "Operating Performance": 0.10,
}
FICS_BANDS = [(80, "Strong Financial Position", "green"),
              (65, "Moderate Risk", "blue"),
              (50, "Elevated Risk", "amber"),
              (-1, "High Risk", "red")]

BENEISH_THRESHOLD = -1.78

# ---- Palette ---------------------------------------------------------------------------
NAVY = "#0B1730"
BLUE = "#1D4ED8"
SKY = "#60A5FA"
GREEN = "#15803D"
AMBER = "#D97706"
RED = "#B91C1C"
SLATE = "#64748B"
INK = "#0F172A"
LIGHT = "#F6F8FB"
SEV_COLOR = {"High": RED, "Medium": AMBER, "Low": SKY}

DISCLAIMER = ("CreditPulse AI is an academic decision-support tool. Forensic indicators (Beneish M-Score, "
              "red flags, anomaly scores) are screening signals, not proof of fraud or manipulation. "
              "FICS is an experimental, rule-based composite score; it is not a statistically validated "
              "probability-of-default model and must not replace a lender's credit policy or judgement.")
