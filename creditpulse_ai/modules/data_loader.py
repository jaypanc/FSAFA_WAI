"""Reading, cleaning and templating of uploaded financial statements, plus demo-data seeding."""
from __future__ import annotations
import io
import re
import numpy as np
import pandas as pd
from . import config, database
from .config import (ALL_COLUMNS, NUMERIC_FIELDS, TEXT_FIELDS, COLUMN_ALIASES, STATUS_USER, STATUS_SYNTH, UNIVERSE)

EXTRA_META = ["ticker", "sector", "sector_type"]


def parse_fiscal_year(v):
    """2024 | 2024.0 | 'FY24' | 'FY2024' | '2023-24' | '2023-2024' -> 2024 (financial year END). NaN if unreadable."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, np.integer)):
        return int(v) if 1990 <= int(v) <= 2100 else np.nan
    if isinstance(v, float):
        return int(v) if 1990 <= v <= 2100 else np.nan
    s = str(v).strip().upper().replace("FY", "").replace("F.Y.", "").strip()
    m = re.fullmatch(r"(\d{4})\s*[-/]\s*(\d{2,4})", s)
    if m:
        a, b = m.group(1), m.group(2)
        return int(b) if len(b) == 4 else int(a[:2] + b)
    m = re.fullmatch(r"(\d{4})", s)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"(\d{2})", s)
    if m:
        return 2000 + int(m.group(1))
    return np.nan


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    new = []
    for c in d.columns:
        k = re.sub(r"[^0-9a-zA-Z&]+", "_", str(c).strip().lower()).strip("_")
        new.append(COLUMN_ALIASES.get(k, k))
    d.columns = new
    d = d.loc[:, ~pd.Index(d.columns).duplicated(keep="first")]
    return d


def clean_frame(df: pd.DataFrame, default_status: str = STATUS_USER) -> pd.DataFrame:
    d = normalise_columns(df)
    d = d.dropna(how="all")
    if "fiscal_year" in d.columns:
        d["fiscal_year"] = d["fiscal_year"].map(parse_fiscal_year)
    if "statement_basis" in d.columns:
        d["statement_basis"] = d["statement_basis"].astype("string").str.strip().str.title()
    for c in ("company", "unit", "source", "source_url"):
        if c in d.columns:
            d[c] = d[c].astype("string").str.strip()
    if "data_status" not in d.columns:
        d["data_status"] = default_status
    else:
        d["data_status"] = d["data_status"].astype("string").str.strip().str.upper().fillna(default_status)
    for f in NUMERIC_FIELDS:
        if f in d.columns:
            d[f] = pd.to_numeric(d[f].astype("string").str.replace(",", "", regex=False).str.strip().replace({"": pd.NA, "-": pd.NA}), errors="coerce")
    for f in TEXT_FIELDS:
        if f in d.columns:
            d[f] = d[f].astype("string").str.strip().replace({"": pd.NA})
    d = d.astype(object).where(d.notna(), None)
    return d


def read_upload(file, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV / XLSX file-like object into a raw DataFrame (sheet 'Financials' preferred)."""
    name = filename.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(file)
        sheet = "Financials" if "Financials" in xl.sheet_names else xl.sheet_names[0]
        return xl.parse(sheet)
    raise ValueError("Unsupported file type. Upload .csv or .xlsx")


def register_from_frame(df: pd.DataFrame) -> None:
    for comp, g in df.groupby("company"):
        row = g.iloc[0]
        tk = row.get("ticker", "") if "ticker" in g.columns else ""
        sec = row.get("sector", "") if "sector" in g.columns else ""
        st = row.get("sector_type", "") if "sector_type" in g.columns else ""
        database.register_company(comp, tk or "", sec or "Cement", st or "manufacturing")


def import_frame(df: pd.DataFrame, mode: str = "upsert") -> int:
    database.init_db()
    register_from_frame(df)
    return database.upsert_financials(df, mode=mode)


def ensure_seeded() -> None:
    """Create the DB, register the company universe, and load the SYNTHETIC demo dataset once."""
    database.init_db()
    for u in UNIVERSE:
        database.register_company(u["name"], u["ticker"], u["sector"], u["sector_type"])
    with database.conn() as c:
        n = c.execute("SELECT COUNT(*) FROM financials WHERE data_status=?", (STATUS_SYNTH,)).fetchone()[0]
    if n == 0 and config.SAMPLE_CSV.exists():
        df = clean_frame(pd.read_csv(config.SAMPLE_CSV), default_status=STATUS_SYNTH)
        import_frame(df)


# ----------------------------------------------------------------------------- templates
def template_dataframe(example: bool = False) -> pd.DataFrame:
    cols = ["company", "ticker", "sector", "sector_type", "fiscal_year", "statement_basis", "unit",
            "data_status", "source", "source_url"] + list(NUMERIC_FIELDS) + list(TEXT_FIELDS)
    if not example:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(config.SAMPLE_CSV)
    df = df[df["company"] == df["company"].iloc[0]].copy()
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df["sector_type"] = "manufacturing"
    return df[cols]


def template_csv_bytes() -> bytes:
    return template_dataframe(example=False).to_csv(index=False).encode()


def build_template_xlsx(path=None) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook()
    ws = wb.active
    ws.title = "Financials"
    cols = list(template_dataframe().columns)
    ws.append(cols)
    head = PatternFill("solid", fgColor="0B1730")
    for i, _ in enumerate(cols, start=1):
        c = ws.cell(row=1, column=i)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = head
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = 18
    ws.freeze_panes = "B2"
    ins = wb.create_sheet("Instructions")
    lines = [
        ("CreditPulse AI - data template", True),
        ("1. One row per company per fiscal year per statement basis (Consolidated OR Standalone - never mix).", False),
        ("2. fiscal_year = financial-year END year (FY2024 -> 2024). 'FY24' or '2023-24' are also accepted.", False),
        ("3. All money columns must be in the SAME unit (e.g. 'INR crore') and the 'unit' column must say so.", False),
        ("4. Leave a cell BLANK if the figure is unavailable. Blank = missing; it is never treated as zero.", False),
        ("5. capex is entered as a positive number. EBITDA / EBIT are operating measures excluding other income.", False),
        ("6. data_status: REAL (taken from filings), USER UPLOADED (default) or SYNTHETIC DEMO DATA.", False),
        ("7. Always fill 'source' (e.g. 'Annual Report FY24, consolidated') and, if possible, 'source_url'.", False),
        ("8. sector_type: manufacturing or non_manufacturing (selects the Altman model).", False),
        ("9. cogs and sga are needed for the Beneish M-Score; market_cap enables the original Altman Z.", False),
        ("10. auditor_qualification / accounting_policy_change: leave blank if none were disclosed.", False),
        ("The 'Example (SYNTHETIC)' sheet shows the layout using fictional demo data. Do NOT upload it as real data.", False),
    ]
    for t, b in lines:
        ins.append([t])
        ins.cell(row=ins.max_row, column=1).font = Font(bold=b)
    ins.column_dimensions["A"].width = 120
    dd = wb.create_sheet("Field dictionary")
    dd.append(["field", "description"])
    for k, v in {**NUMERIC_FIELDS, **TEXT_FIELDS}.items():
        dd.append([k, v])
    dd.column_dimensions["A"].width = 26
    dd.column_dimensions["B"].width = 80
    ex = wb.create_sheet("Example (SYNTHETIC)")
    exdf = template_dataframe(example=True)
    ex.append(list(exdf.columns))
    for _, r in exdf.iterrows():
        ex.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r.tolist()])
    buf = io.BytesIO()
    wb.save(buf)
    data = buf.getvalue()
    if path:
        with open(path, "wb") as fh:
            fh.write(data)
    return data
