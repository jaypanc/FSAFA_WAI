"""SQLite persistence layer. One row per (company, fiscal_year, statement_basis) so standalone and
consolidated statements are NEVER mixed. Override the DB location with env var CREDITPULSE_DB (used by tests)."""
from __future__ import annotations
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
import numpy as np
import pandas as pd
from . import config
from .config import NUMERIC_FIELDS, TEXT_FIELDS, META_FIELDS


def db_path() -> str:
    return os.environ.get("CREDITPULSE_DB", str(config.DB_PATH))


@contextmanager
def conn():
    c = sqlite3.connect(db_path())
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db() -> None:
    cols = ["company TEXT NOT NULL", "fiscal_year INTEGER NOT NULL", "statement_basis TEXT NOT NULL",
            "unit TEXT", "data_status TEXT NOT NULL", "source TEXT", "source_url TEXT"]
    cols += [f"{f} REAL" for f in NUMERIC_FIELDS]
    cols += [f"{f} TEXT" for f in TEXT_FIELDS]
    cols += ["updated_at TEXT", "PRIMARY KEY (company, fiscal_year, statement_basis)"]
    with conn() as c:
        c.execute(f"CREATE TABLE IF NOT EXISTS financials ({', '.join(cols)})")
        c.execute("""CREATE TABLE IF NOT EXISTS companies (
                        name TEXT PRIMARY KEY, ticker TEXT, sector TEXT, sector_type TEXT, added_on TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS upload_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, company TEXT, rows INTEGER,
                        data_status TEXT, uploaded_at TEXT, notes TEXT)""")


def register_company(name: str, ticker: str = "", sector: str = "Cement", sector_type: str = "manufacturing") -> None:
    with conn() as c:
        c.execute("""INSERT INTO companies (name, ticker, sector, sector_type, added_on) VALUES (?,?,?,?,?)
                     ON CONFLICT(name) DO UPDATE SET ticker=COALESCE(NULLIF(excluded.ticker,''), ticker),
                        sector=COALESCE(NULLIF(excluded.sector,''), sector),
                        sector_type=COALESCE(NULLIF(excluded.sector_type,''), sector_type)""",
                  (name, ticker or "", sector or "", sector_type or "manufacturing", datetime.now().isoformat(timespec="seconds")))


def upsert_financials(df: pd.DataFrame, mode: str = "upsert") -> int:
    """Insert or replace rows. mode='replace_company' first deletes the company's rows for the bases present."""
    cols = META_FIELDS + list(NUMERIC_FIELDS) + list(TEXT_FIELDS)
    d = df.copy()
    for c_ in cols:
        if c_ not in d.columns:
            d[c_] = np.nan if c_ in NUMERIC_FIELDS else None
    now = datetime.now().isoformat(timespec="seconds")
    n = 0
    with conn() as c:
        if mode == "replace_company":
            for (comp, basis), _ in d.groupby(["company", "statement_basis"]):
                c.execute("DELETE FROM financials WHERE company=? AND statement_basis=?", (comp, basis))
        for _, row in d.iterrows():
            vals = []
            for c_ in cols:
                v = row[c_]
                if v is None or (isinstance(v, float) and np.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
                    vals.append(None)
                elif c_ == "fiscal_year":
                    vals.append(int(v))
                elif c_ in NUMERIC_FIELDS:
                    vals.append(float(v))
                else:
                    vals.append(str(v))
            c.execute(f"INSERT OR REPLACE INTO financials ({', '.join(cols)}, updated_at) VALUES ({', '.join('?' * (len(cols) + 1))})",
                      vals + [now])
            n += 1
    return n


def load_financials(company: str | None = None, basis: str | None = None) -> pd.DataFrame:
    q, p = "SELECT * FROM financials WHERE 1=1", []
    if company:
        q += " AND company=?"; p.append(company)
    if basis:
        q += " AND statement_basis=?"; p.append(basis)
    q += " ORDER BY company, statement_basis, fiscal_year"
    with conn() as c:
        return pd.read_sql_query(q, c, params=p)


def list_companies() -> pd.DataFrame:
    with conn() as c:
        comp = pd.read_sql_query("SELECT * FROM companies ORDER BY name", c)
        fin = pd.read_sql_query(
            """SELECT company, COUNT(*) AS n_rows, MIN(fiscal_year) AS first_year, MAX(fiscal_year) AS last_year,
                      GROUP_CONCAT(DISTINCT data_status) AS data_status, GROUP_CONCAT(DISTINCT statement_basis) AS bases,
                      MAX(updated_at) AS updated_at FROM financials GROUP BY company""", c)
    out = comp.merge(fin, how="left", left_on="name", right_on="company").drop(columns=["company"])
    out["n_rows"] = out["n_rows"].fillna(0).astype(int)
    out["data_status"] = out["data_status"].fillna("NO DATA")
    return out


def delete_company_data(company: str, basis: str | None = None) -> None:
    with conn() as c:
        if basis:
            c.execute("DELETE FROM financials WHERE company=? AND statement_basis=?", (company, basis))
        else:
            c.execute("DELETE FROM financials WHERE company=?", (company,))


def remove_company(company: str) -> None:
    delete_company_data(company)
    with conn() as c:
        c.execute("DELETE FROM companies WHERE name=?", (company,))


def data_version() -> str:
    """Cheap fingerprint used as a cache key so analyses refresh after any data change."""
    try:
        with conn() as c:
            r = c.execute("SELECT COUNT(*), COALESCE(MAX(updated_at),'') FROM financials").fetchone()
            return f"{db_path()}|{r[0]}|{r[1]}"
    except sqlite3.Error:
        return "none"


def log_upload(filename, company, rows, status, notes="") -> None:
    with conn() as c:
        c.execute("INSERT INTO upload_log (filename, company, rows, data_status, uploaded_at, notes) VALUES (?,?,?,?,?,?)",
                  (filename, company, rows, status, datetime.now().isoformat(timespec="seconds"), notes))


def upload_history() -> pd.DataFrame:
    with conn() as c:
        return pd.read_sql_query("SELECT * FROM upload_log ORDER BY id DESC LIMIT 50", c)
