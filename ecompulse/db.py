"""SQLite helpers: schema creation, bulk load and analytical read access."""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pandas as pd

from .config import DATASET_LABEL, DB_PATH, SCHEMA_PATH, TABLE_ORDER


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or DB_PATH))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def db_exists(db_path: Path | str | None = None) -> bool:
    p = Path(db_path or DB_PATH)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        with connect(p) as c:
            n = c.execute("SELECT count(*) FROM sqlite_master WHERE name='order_items'").fetchone()[0]
            return n == 1 and c.execute("SELECT count(*) FROM order_items").fetchone()[0] > 0
    except sqlite3.DatabaseError:
        return False


def db_version(db_path: Path | str | None = None) -> str:
    """Cheap change token used as a cache key (file size + mtime)."""
    p = Path(db_path or DB_PATH)
    if not p.exists():
        return "missing"
    s = p.stat()
    return f"{s.st_size}-{s.st_mtime_ns}"


def write_database(clean: dict[str, pd.DataFrame], log: pd.DataFrame, meta: dict[str, str],
                   db_path: Path | str | None = None, backup: bool = True) -> Path:
    """(Re)create the database from cleaned frames. Raises if any foreign key is violated."""
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and backup:
        shutil.copy2(path, path.with_suffix(".db.bak"))
    if path.exists():
        path.unlink()
    conn = connect(path)
    try:
        conn.executescript(Path(SCHEMA_PATH).read_text())
        conn.execute("PRAGMA foreign_keys = ON")
        for name in TABLE_ORDER:
            df = clean[name]
            df.to_sql(name, conn, if_exists="append", index=False, chunksize=20000)
        meta = {"dataset_label": DATASET_LABEL, **meta}
        conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
        if len(log):
            log[["step", "table_name", "issue", "row_count", "action"]].to_sql("data_quality_log", conn, if_exists="append", index=False)
        bad = conn.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            raise RuntimeError(f"Foreign key violations after load: {bad[:5]}")
        conn.commit()
    finally:
        conn.close()
    return path


def read_table(name: str, db_path: Path | str | None = None) -> pd.DataFrame:
    with connect(db_path) as c:
        return pd.read_sql(f"SELECT * FROM {name}", c)


def read_sql(query: str, db_path: Path | str | None = None, params=()) -> pd.DataFrame:
    with connect(db_path) as c:
        return pd.read_sql(query, c, params=params)


def load_fact(db_path: Path | str | None = None) -> pd.DataFrame:
    """Order-line fact table with derived money columns (from SQL view vw_order_lines)."""
    with connect(db_path) as c:
        df = pd.read_sql("SELECT * FROM vw_order_lines", c, parse_dates=["order_date"])
    df["gross_sales"] = df["quantity"] * df["unit_price"]
    df["discount_amt"] = df["gross_sales"] * df["discount_pct"]
    df["revenue"] = df["gross_sales"] - df["discount_amt"]
    df["cogs"] = df["quantity"] * df["unit_cost"]
    df["profit"] = df["revenue"] - df["cogs"]
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["channel"] = df["channel"].fillna("Organic / Direct")
    df["campaign_name"] = df["campaign_name"].fillna("Organic / Direct")
    return df


def load_dims(db_path: Path | str | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    with connect(db_path) as c:
        for t in ("customers", "products", "categories", "regions", "campaigns", "inventory"):
            out[t] = pd.read_sql(f"SELECT * FROM {t}", c)
        out["meta"] = pd.read_sql("SELECT * FROM meta", c)
        out["data_quality_log"] = pd.read_sql("SELECT * FROM data_quality_log", c)
    for col in ("signup_date",):
        out["customers"][col] = pd.to_datetime(out["customers"][col])
    for col in ("start_date", "end_date"):
        out["campaigns"][col] = pd.to_datetime(out["campaigns"][col])
    out["products"]["launch_date"] = pd.to_datetime(out["products"]["launch_date"])
    out["inventory"]["snapshot_date"] = pd.to_datetime(out["inventory"]["snapshot_date"])
    return out
