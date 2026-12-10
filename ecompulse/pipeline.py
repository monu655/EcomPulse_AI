"""Data pipeline: collect -> validate -> detect missing -> de-duplicate -> clean -> transform -> flag outliers -> load.

Every decision is logged (step, table, issue, row_count, action) so the Data Pipeline page can show exactly what
happened and why. Rows that cannot be repaired safely are written to a quarantine file instead of being silently
dropped.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_END, DB_PATH, PROCESSED_DIR, QUARANTINE_DIR, RAW_DIR, TABLE_ORDER
from . import db as dbm

REQUIRED_COLUMNS = {
    "regions": ["state_code", "state_name", "region_name"],
    "categories": ["category_id", "category_name", "department"],
    "campaigns": ["campaign_id", "campaign_name", "channel", "start_date", "end_date", "spend", "impressions", "clicks"],
    "products": ["product_id", "sku", "product_name", "category_id", "unit_cost", "list_price", "launch_date"],
    "customers": ["customer_id", "customer_name", "customer_type", "state_code", "signup_date"],
    "orders": ["order_id", "customer_id", "order_date", "status", "ship_state_code"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount_pct"],
    "inventory": ["product_id", "stock_on_hand", "reorder_level", "lead_time_days", "snapshot_date"],
}
OPTIONAL_COLUMNS = {
    "campaigns": ["spend_source", "traffic_source"],
    "customers": ["acquisition_campaign_id"],
    "orders": ["campaign_id"],
    "order_items": ["unit_cost"],
}
STATUS_MAP = {"completed": "Completed", "complete": "Completed", "delivered": "Completed", "shipped": "Completed",
              "returned": "Returned", "refunded": "Returned", "cancelled": "Cancelled", "canceled": "Cancelled"}
TYPE_MAP = {"consumer": "Consumer", "school": "School", "business": "Business"}
CHANNELS = ("Search Ads", "Social Ads", "Email", "Marketplace Sponsored", "Display / Retargeting", "Affiliate")


class PipelineError(ValueError):
    """Raised when the input cannot be processed (e.g. missing required columns)."""


@dataclass
class PipelineResult:
    clean: dict[str, pd.DataFrame]
    quarantine: dict[str, pd.DataFrame]
    log: pd.DataFrame
    missing_before: pd.DataFrame
    raw_rows: dict[str, int]
    clean_rows: dict[str, int]
    db_path: Path | None = None
    extras: dict = field(default_factory=dict)

    def count(self, issue: str, table: str | None = None) -> int:
        m = self.log["issue"] == issue
        if table:
            m &= self.log["table_name"] == table
        return int(self.log.loc[m, "row_count"].sum())


# --------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------
def read_raw_dir(raw_dir: Path | str = RAW_DIR) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    frames = {}
    for name in TABLE_ORDER:
        p = raw_dir / f"{name}.csv"
        if not p.exists():
            raise PipelineError(f"Missing raw file: {p.name}. Run `python -m ecompulse.generate_data` first.")
        frames[name] = pd.read_csv(p, dtype=str)
    return frames


def frames_from_uploads(files: list[tuple[str, bytes]]) -> dict[str, pd.DataFrame]:
    """Accept CSV files named after tables, and/or Excel workbooks with sheets named after tables."""
    frames: dict[str, pd.DataFrame] = {}
    for fname, data in files:
        stem = Path(fname).stem.lower().strip()
        suffix = Path(fname).suffix.lower()
        if suffix == ".csv":
            if stem in TABLE_ORDER:
                frames[stem] = pd.read_csv(io.BytesIO(data), dtype=str)
        elif suffix in (".xlsx", ".xlsm", ".xls"):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str)
            for sheet, df in sheets.items():
                s = sheet.lower().strip()
                if s in TABLE_ORDER:
                    frames[s] = df
        else:
            raise PipelineError(f"Unsupported file type: {fname}. Use .csv or .xlsx")
    missing = [t for t in TABLE_ORDER if t not in frames]
    if missing:
        raise PipelineError("Missing tables: " + ", ".join(missing) + ". Provide one CSV per table (named after the table) or one Excel workbook with these sheet names.")
    return frames


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------
class _Log:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, step: str, table: str, issue: str, n: int, action: str):
        if n:
            self.rows.append(dict(step=step, table_name=table, issue=issue, row_count=int(n), action=action))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["step", "table_name", "issue", "row_count", "action"])


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _quarantine(q: dict, table: str, rows: pd.DataFrame, reason: str):
    if len(rows):
        r = rows.copy()
        r["quarantine_reason"] = reason
        q[table] = pd.concat([q[table], r], ignore_index=True) if table in q else r


def run_pipeline(frames: dict[str, pd.DataFrame], db_path: Path | str | None = DB_PATH, write_db: bool = True,
                 write_files: bool = True, source: str = "raw CSV", max_valid_date: str | None = None) -> PipelineResult:
    lg = _Log()
    q: dict[str, pd.DataFrame] = {}
    max_valid = pd.Timestamp(max_valid_date) if max_valid_date else max(pd.Timestamp(DATA_END), pd.Timestamp.today().normalize())
    min_valid = pd.Timestamp("2015-01-01")

    # 1 ---- schema validation -------------------------------------------------------------
    f: dict[str, pd.DataFrame] = {}
    for t in TABLE_ORDER:
        if t not in frames:
            raise PipelineError(f"Table '{t}' is missing.")
        df = frames[t].copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        miss = [c for c in REQUIRED_COLUMNS[t] if c not in df.columns]
        if miss:
            raise PipelineError(f"Table '{t}' is missing required columns: {', '.join(miss)}")
        keep = REQUIRED_COLUMNS[t] + [c for c in OPTIONAL_COLUMNS.get(t, []) if c in df.columns]
        extra = [c for c in df.columns if c not in keep]
        lg.add("1 schema validation", t, "extra columns ignored: " + ",".join(extra[:6]), len(extra), "dropped")
        f[t] = df[keep].reset_index(drop=True)
    raw_rows = {t: len(df) for t, df in f.items()}

    # 2 ---- missing value detection (before any change) -----------------------------------
    miss_rows = []
    for t, df in f.items():
        blank = df.replace(r"^\s*$", np.nan, regex=True)
        for c in df.columns:
            n = int(blank[c].isna().sum())
            miss_rows.append(dict(table=t, column=c, missing=n, pct=round(100 * n / max(len(df), 1), 2)))
    missing_before = pd.DataFrame(miss_rows)
    for t, df in f.items():
        df.replace(r"^\s*$", np.nan, regex=True, inplace=True)

    # 3 ---- duplicates ---------------------------------------------------------------------
    pk = {"regions": "state_code", "categories": "category_id", "campaigns": "campaign_id", "products": "product_id",
          "customers": "customer_id", "orders": "order_id", "order_items": "order_item_id", "inventory": "product_id"}
    for t, df in f.items():
        ex = df.duplicated(keep="first")
        lg.add("3 duplicate removal", t, "exact duplicate rows", ex.sum(), "removed (kept first)")
        df = df[~ex]
        pkd = df.duplicated(subset=[pk[t]], keep="first")
        lg.add("3 duplicate removal", t, "duplicate primary key, different values", pkd.sum(), "quarantined (kept first)")
        _quarantine(q, t, df[pkd], "duplicate primary key")
        f[t] = df[~pkd].reset_index(drop=True)

    # 4 ---- standardise text ----------------------------------------------------------------
    for t in ("regions",):
        f[t]["state_code"] = f[t]["state_code"].str.strip().str.upper()
    cu = f["customers"]
    raw_state = cu["state_code"].copy()
    cu["state_code"] = cu["state_code"].str.strip().str.upper()
    fmt = (raw_state.notna()) & (raw_state != cu["state_code"])
    lg.add("4 standardisation", "customers", "state_code case/whitespace", fmt.sum(), "trimmed + upper-cased")
    cu["customer_name"] = cu["customer_name"].str.strip()
    ct = cu["customer_type"].str.strip().str.lower().map(TYPE_MAP)
    badt = ct.isna()
    lg.add("4 standardisation", "customers", "unknown customer_type", badt.sum(), "quarantined")
    _quarantine(q, "customers", cu[badt], "unknown customer_type")
    cu["customer_type"] = ct
    f["customers"] = cu[~badt].reset_index(drop=True)

    od = f["orders"]
    st_raw = od["status"].copy()
    st = st_raw.str.strip().str.lower().map(STATUS_MAP)
    changed = st.notna() & (st != st_raw)
    lg.add("4 standardisation", "orders", "status label inconsistent (case/space/synonym)", changed.sum(), "mapped to Completed/Returned/Cancelled")
    badst = st.isna()
    lg.add("4 standardisation", "orders", "unrecognised status", badst.sum(), "quarantined")
    _quarantine(q, "orders", od[badst], "unrecognised status")
    od["status"] = st
    od = od[~badst].copy()
    od["ship_state_code"] = od["ship_state_code"].str.strip().str.upper()
    f["orders"] = od.reset_index(drop=True)

    # reference tables: types ----------------------------------------------------------------
    cat = f["categories"]; cat["category_id"] = _num(cat["category_id"]).astype("Int64")
    cat = cat.dropna(subset=["category_id"]); cat["category_id"] = cat["category_id"].astype(int)
    f["categories"] = cat.reset_index(drop=True)

    cp = f["campaigns"]
    for c in ("campaign_id", "impressions", "clicks"):
        cp[c] = _num(cp[c])
    cp["spend"] = _num(cp["spend"])
    cp["start_date"] = pd.to_datetime(cp["start_date"], errors="coerce"); cp["end_date"] = pd.to_datetime(cp["end_date"], errors="coerce")
    badc = cp[["campaign_id", "spend", "impressions", "clicks", "start_date", "end_date"]].isna().any(axis=1) | (cp["spend"] < 0) \
        | (cp["end_date"] < cp["start_date"]) | (cp["clicks"] > cp["impressions"]) | ~cp["channel"].isin(CHANNELS)
    lg.add("5 business rules", "campaigns", "invalid campaign row (nulls, negative spend, dates, clicks>impressions, channel)", badc.sum(), "quarantined")
    _quarantine(q, "campaigns", cp[badc], "invalid campaign row")
    cp = cp[~badc].copy()
    for c in ("campaign_id", "impressions", "clicks"):
        cp[c] = cp[c].astype(int)
    cp["start_date"] = cp["start_date"].dt.strftime("%Y-%m-%d"); cp["end_date"] = cp["end_date"].dt.strftime("%Y-%m-%d")
    if "spend_source" not in cp: cp["spend_source"] = "synthetic-ledger"
    if "traffic_source" not in cp: cp["traffic_source"] = "simulated"
    cp["spend_source"] = cp["spend_source"].fillna("synthetic-ledger"); cp["traffic_source"] = cp["traffic_source"].fillna("simulated")
    f["campaigns"] = cp.reset_index(drop=True)

    pr = f["products"]
    pr["product_id"] = _num(pr["product_id"]); pr["category_id"] = _num(pr["category_id"])
    pr["unit_cost"] = _num(pr["unit_cost"]); pr["list_price"] = _num(pr["list_price"])
    pr["launch_date"] = pd.to_datetime(pr["launch_date"], errors="coerce")
    badp = pr[["product_id", "category_id", "unit_cost", "list_price", "launch_date", "sku", "product_name"]].isna().any(axis=1) \
        | (pr["unit_cost"] <= 0) | (pr["list_price"] < pr["unit_cost"]) | ~pr["category_id"].isin(f["categories"]["category_id"])
    lg.add("5 business rules", "products", "invalid product (nulls, cost<=0, price<cost, unknown category)", badp.sum(), "quarantined")
    _quarantine(q, "products", pr[badp], "invalid product")
    pr = pr[~badp].copy()
    pr["product_id"] = pr["product_id"].astype(int); pr["category_id"] = pr["category_id"].astype(int)
    pr["launch_date"] = pr["launch_date"].dt.strftime("%Y-%m-%d")
    f["products"] = pr.reset_index(drop=True)
    sku_dup = f["products"].duplicated(subset=["sku"], keep="first")
    lg.add("3 duplicate removal", "products", "duplicate SKU", sku_dup.sum(), "quarantined")
    _quarantine(q, "products", f["products"][sku_dup], "duplicate SKU")
    f["products"] = f["products"][~sku_dup].reset_index(drop=True)
    product_ids = set(f["products"]["product_id"])

    # 5 ---- customers: missing / unknown state ---------------------------------------------
    cu = f["customers"]
    valid_states = set(f["regions"]["state_code"])
    cu["customer_id"] = _num(cu["customer_id"]).astype("Int64")
    badid = cu["customer_id"].isna()
    lg.add("5 business rules", "customers", "missing/invalid customer_id", badid.sum(), "quarantined")
    _quarantine(q, "customers", cu[badid], "invalid customer_id")
    cu = cu[~badid].copy(); cu["customer_id"] = cu["customer_id"].astype(int)
    nostate = cu["state_code"].isna()
    lg.add("5 business rules", "customers", "missing state_code", nostate.sum(), "set to 'UNK' (Unknown region)")
    cu.loc[nostate, "state_code"] = "UNK"
    unk = ~cu["state_code"].isin(valid_states)
    lg.add("5 business rules", "customers", "state_code not in regions table", unk.sum(), "set to 'UNK' (Unknown region)")
    cu.loc[unk, "state_code"] = "UNK"
    cu["signup_date"] = pd.to_datetime(cu["signup_date"], errors="coerce")
    badsd = cu["signup_date"].isna() | (cu["signup_date"] > max_valid)
    lg.add("5 business rules", "customers", "invalid/future signup_date", badsd.sum(), "quarantined")
    _quarantine(q, "customers", cu[badsd], "invalid signup_date")
    cu = cu[~badsd].copy()
    cu["signup_date"] = cu["signup_date"].dt.strftime("%Y-%m-%d")
    if "acquisition_campaign_id" not in cu: cu["acquisition_campaign_id"] = np.nan
    cu["acquisition_campaign_id"] = _num(cu["acquisition_campaign_id"])
    badacq = cu["acquisition_campaign_id"].notna() & ~cu["acquisition_campaign_id"].isin(f["campaigns"]["campaign_id"])
    lg.add("6 referential integrity", "customers", "acquisition_campaign_id not in campaigns", badacq.sum(), "set to NULL")
    cu.loc[badacq, "acquisition_campaign_id"] = np.nan
    cu["acquisition_campaign_id"] = cu["acquisition_campaign_id"].astype("Int64")
    f["customers"] = cu.reset_index(drop=True)
    cust_state = f["customers"].set_index("customer_id")["state_code"]

    # 6 ---- orders: ids, dates, FK ---------------------------------------------------------
    od = f["orders"]
    od["order_id"] = _num(od["order_id"]); od["customer_id"] = _num(od["customer_id"])
    badoid = od[["order_id", "customer_id"]].isna().any(axis=1)
    lg.add("5 business rules", "orders", "missing/non-numeric order_id or customer_id", badoid.sum(), "quarantined")
    _quarantine(q, "orders", od[badoid], "invalid key")
    od = od[~badoid].copy(); od["order_id"] = od["order_id"].astype(int); od["customer_id"] = od["customer_id"].astype(int)
    od["order_date"] = pd.to_datetime(od["order_date"], format="%Y-%m-%d", errors="coerce")
    bad_date = od["order_date"].isna()
    lg.add("5 business rules", "orders", "invalid or missing order_date", bad_date.sum(), "quarantined")
    _quarantine(q, "orders", od[bad_date], "invalid order_date")
    od = od[~bad_date]
    fut = (od["order_date"] > max_valid) | (od["order_date"] < min_valid)
    lg.add("5 business rules", "orders", "order_date outside valid range (future / before 2015)", fut.sum(), "quarantined")
    _quarantine(q, "orders", od[fut], "order_date out of range")
    od = od[~fut].copy()
    orphan = ~od["customer_id"].isin(cust_state.index)
    lg.add("6 referential integrity", "orders", "customer_id not found in customers", orphan.sum(), "quarantined")
    _quarantine(q, "orders", od[orphan], "orphan customer_id")
    od = od[~orphan].copy()
    noship = od["ship_state_code"].isna() | ~od["ship_state_code"].isin(valid_states)
    lg.add("5 business rules", "orders", "missing/unknown ship_state_code", noship.sum(), "imputed from customer's state (assumption: ships to home state)")
    od.loc[noship, "ship_state_code"] = od.loc[noship, "customer_id"].map(cust_state).fillna("UNK")
    if "campaign_id" not in od: od["campaign_id"] = np.nan
    od["campaign_id"] = _num(od["campaign_id"])
    badcamp = od["campaign_id"].notna() & ~od["campaign_id"].isin(f["campaigns"]["campaign_id"])
    lg.add("6 referential integrity", "orders", "campaign_id not in campaigns", badcamp.sum(), "set to NULL (treated as organic)")
    od.loc[badcamp, "campaign_id"] = np.nan
    od["campaign_id"] = od["campaign_id"].astype("Int64")

    # 7 ---- order items --------------------------------------------------------------------
    it = f["order_items"]
    for c in ("order_item_id", "order_id", "product_id"):
        it[c] = _num(it[c])
    badk = it[["order_item_id", "order_id", "product_id"]].isna().any(axis=1)
    lg.add("5 business rules", "order_items", "missing/non-numeric key", badk.sum(), "quarantined")
    _quarantine(q, "order_items", it[badk], "invalid key")
    it = it[~badk].copy()
    for c in ("order_item_id", "order_id", "product_id"):
        it[c] = it[c].astype(int)
    it["quantity"] = _num(it["quantity"]); it["unit_price"] = _num(it["unit_price"]); it["discount_pct"] = _num(it["discount_pct"])
    badq = it["quantity"].isna() | (it["quantity"] <= 0) | (it["quantity"] % 1 != 0)
    lg.add("5 business rules", "order_items", "quantity missing, zero, negative or fractional", badq.sum(), "quarantined")
    _quarantine(q, "order_items", it[badq], "invalid quantity")
    it = it[~badq].copy(); it["quantity"] = it["quantity"].astype(int)
    nod = it["discount_pct"].isna()
    lg.add("2 missing values", "order_items", "missing discount_pct", nod.sum(), "filled with 0 (assumption: no discount recorded = no discount)")
    it.loc[nod, "discount_pct"] = 0.0
    whole = (it["discount_pct"] > 1) & (it["discount_pct"] <= 70)
    lg.add("4 standardisation", "order_items", "discount entered as whole percent (e.g. 15 instead of 0.15)", whole.sum(), "divided by 100")
    it.loc[whole, "discount_pct"] = it.loc[whole, "discount_pct"] / 100.0
    badd = (it["discount_pct"] < 0) | (it["discount_pct"] > 0.7)
    lg.add("5 business rules", "order_items", "discount outside 0-70%", badd.sum(), "quarantined")
    _quarantine(q, "order_items", it[badd], "invalid discount")
    it = it[~badd].copy()
    badprice = it["unit_price"].notna() & (it["unit_price"] <= 0)
    lg.add("5 business rules", "order_items", "unit_price <= 0", badprice.sum(), "quarantined")
    _quarantine(q, "order_items", it[badprice], "non-positive price")
    it = it[~badprice].copy()

    ordered_ids = set(od["order_id"])
    orph_o = ~it["order_id"].isin(ordered_ids)
    lg.add("6 referential integrity", "order_items", "order_id not found in (valid) orders", orph_o.sum(), "quarantined (includes items of quarantined orders)")
    _quarantine(q, "order_items", it[orph_o], "orphan order_id")
    it = it[~orph_o].copy()
    orph_p = ~it["product_id"].isin(product_ids)
    lg.add("6 referential integrity", "order_items", "product_id not found in products", orph_p.sum(), "quarantined")
    _quarantine(q, "order_items", it[orph_p], "orphan product_id")
    it = it[~orph_p].copy()
    noitems = ~od["order_id"].isin(set(it["order_id"]))
    lg.add("6 referential integrity", "orders", "order without any valid line item", noitems.sum(), "quarantined")
    _quarantine(q, "orders", od[noitems], "no valid items")
    od = od[~noitems].copy()
    it = it[it["order_id"].isin(set(od["order_id"]))].copy()

    # 8 ---- outliers: price typos (corrected) and bulk quantities (flagged, kept) ------------
    odate = od.set_index("order_id")["order_date"]
    it["_year"] = it["order_id"].map(odate).dt.year
    med_py = it.groupby(["product_id", "_year"])["unit_price"].transform("median")
    med_p = it.groupby("product_id")["unit_price"].transform("median")
    ref = med_py.fillna(med_p)
    ratio = it["unit_price"] / ref
    po = it["unit_price"].notna() & ((ratio > 3) | (ratio < 1 / 3))
    lg.add("8 outlier detection", "order_items", "unit_price >3x or <1/3 of product-year median (likely typo)", po.sum(), "replaced with product-year median price")
    it.loc[po, "unit_price"] = ref[po]
    mp = it["unit_price"].isna()
    lg.add("2 missing values", "order_items", "missing unit_price", mp.sum(), "imputed with product-year median price")
    it.loc[mp, "unit_price"] = ref[mp]
    still = it["unit_price"].isna()
    lg.add("5 business rules", "order_items", "unit_price unrecoverable (no price history)", still.sum(), "quarantined")
    _quarantine(q, "order_items", it[still], "unrecoverable price")
    it = it[~still].copy()
    it["unit_price"] = it["unit_price"].round(2)
    if "unit_cost" not in it:
        it["unit_cost"] = np.nan
    it["unit_cost"] = _num(it["unit_cost"])
    pcost = f["products"].set_index("product_id")["unit_cost"]
    mc = it["unit_cost"].isna() | (it["unit_cost"] <= 0)
    lg.add("2 missing values", "order_items", "missing/invalid unit_cost", mc.sum(), "filled with product's current unit_cost")
    it.loc[mc, "unit_cost"] = it.loc[mc, "product_id"].map(pcost)
    it["unit_cost"] = it["unit_cost"].round(2)
    # quantity outliers: IQR fence per product (genuine bulk orders are kept but flagged)
    g = it.groupby("product_id")["quantity"]
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    fence = q3 + 3 * (q3 - q1).clip(lower=1)
    it["qty_outlier"] = (it["quantity"] > fence).astype(int)
    lg.add("8 outlier detection", "order_items", "quantity above Q3 + 3*IQR for its product (bulk order)", it["qty_outlier"].sum(), "kept, flagged qty_outlier=1 (likely genuine)")
    it = it.drop(columns="_year")

    # 9 ---- inventory ----------------------------------------------------------------------
    iv = f["inventory"]
    for c in ("product_id", "stock_on_hand", "reorder_level", "lead_time_days"):
        iv[c] = _num(iv[c])
    iv["snapshot_date"] = pd.to_datetime(iv["snapshot_date"], errors="coerce")
    badi = iv.isna().any(axis=1) | (iv["stock_on_hand"] < 0) | (iv["reorder_level"] < 0) | (iv["lead_time_days"] <= 0) | ~iv["product_id"].isin(product_ids)
    lg.add("5 business rules", "inventory", "invalid inventory row (nulls, negatives, unknown product)", badi.sum(), "quarantined")
    _quarantine(q, "inventory", iv[badi], "invalid inventory row")
    iv = iv[~badi].copy()
    for c in ("product_id", "stock_on_hand", "reorder_level", "lead_time_days"):
        iv[c] = iv[c].astype(int)
    iv["snapshot_date"] = iv["snapshot_date"].dt.strftime("%Y-%m-%d")

    # 10 ---- transform: final typed frames -------------------------------------------------
    od["order_date"] = od["order_date"].dt.strftime("%Y-%m-%d")
    reg = f["regions"]
    if "UNK" not in set(reg["state_code"]):
        reg = pd.concat([reg, pd.DataFrame([{"state_code": "UNK", "state_name": "Unknown", "region_name": "Unknown"}])], ignore_index=True)
    clean = {
        "regions": reg[["state_code", "state_name", "region_name"]],
        "categories": f["categories"][["category_id", "category_name", "department"]],
        "campaigns": f["campaigns"][["campaign_id", "campaign_name", "channel", "start_date", "end_date", "spend", "impressions", "clicks", "spend_source", "traffic_source"]],
        "products": f["products"][["product_id", "sku", "product_name", "category_id", "unit_cost", "list_price", "launch_date"]],
        "customers": f["customers"][["customer_id", "customer_name", "customer_type", "state_code", "signup_date", "acquisition_campaign_id"]],
        "orders": od[["order_id", "customer_id", "order_date", "status", "ship_state_code", "campaign_id"]].sort_values("order_id"),
        "order_items": it[["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount_pct", "unit_cost", "qty_outlier"]].sort_values("order_item_id"),
        "inventory": iv[["product_id", "stock_on_hand", "reorder_level", "lead_time_days", "snapshot_date"]],
    }
    clean = {k: v.reset_index(drop=True) for k, v in clean.items()}
    clean_rows = {k: len(v) for k, v in clean.items()}

    log = lg.frame()
    result = PipelineResult(clean=clean, quarantine=q, log=log, missing_before=missing_before, raw_rows=raw_rows, clean_rows=clean_rows)

    if write_files:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True); QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        for k, v in clean.items():
            v.to_csv(PROCESSED_DIR / f"{k}.csv", index=False)
        for p in QUARANTINE_DIR.glob("*.csv"):
            p.unlink()
        for k, v in q.items():
            v.to_csv(QUARANTINE_DIR / f"{k}_quarantined.csv", index=False)
        log.to_csv(PROCESSED_DIR / "data_quality_log.csv", index=False)
    if write_db and db_path is not None:
        meta = {"source": source, "pipeline_run_utc": pd.Timestamp.now("UTC").isoformat(), "raw_rows": json.dumps(raw_rows), "clean_rows": json.dumps(clean_rows)}
        result.db_path = dbm.write_database(clean, log, meta, db_path)
    return result


def build_database(raw_dir: Path | str = RAW_DIR, db_path: Path | str | None = DB_PATH) -> PipelineResult:
    return run_pipeline(read_raw_dir(raw_dir), db_path=db_path)


if __name__ == "__main__":
    res = build_database()
    print(res.log.to_string(index=False))
    print("raw rows  :", res.raw_rows)
    print("clean rows:", res.clean_rows)
    print("database  :", res.db_path)
