"""Synthetic data generator for EcomPulse AI.

EVERYTHING produced here is SYNTHETIC. It imitates the shape of a US school / office / warehouse
supplies retailer, but it is not Amazon data and not any real company's data.

The generator writes *raw* CSV files and deliberately injects a small, documented number of
data-quality defects (duplicates, missing values, bad types, orphan keys, price typos). The
cleaning pipeline (ecompulse.pipeline) then has real work to do. Injected counts are written to
data/raw/_injected_defects.json so the pipeline can be verified against ground truth.

Planted synthetic scenarios (so the demo has something to discover; documented in README):
  * Search-ads budget is cut in Oct-Nov 2026 (fewer new customers).
  * Packaging & Shipping has a supply shortage in Nov 2026 (lower demand served, more cancellations).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_END, DATA_START, RAW_DIR, SEED

# --------------------------------------------------------------------------------------
# Reference data
# --------------------------------------------------------------------------------------
STATES = [
    ("CA", "California", "West", 12.0), ("WA", "Washington", "West", 2.4), ("OR", "Oregon", "West", 1.3),
    ("AZ", "Arizona", "West", 2.2), ("CO", "Colorado", "West", 1.8), ("NV", "Nevada", "West", 1.0),
    ("UT", "Utah", "West", 1.0),
    ("TX", "Texas", "South", 9.0), ("FL", "Florida", "South", 6.8), ("GA", "Georgia", "South", 3.3),
    ("NC", "North Carolina", "South", 3.2), ("VA", "Virginia", "South", 2.6), ("TN", "Tennessee", "South", 2.1),
    ("IL", "Illinois", "Midwest", 3.8), ("OH", "Ohio", "Midwest", 3.5), ("MI", "Michigan", "Midwest", 3.0),
    ("MN", "Minnesota", "Midwest", 1.8), ("WI", "Wisconsin", "Midwest", 1.8), ("MO", "Missouri", "Midwest", 1.8),
    ("NY", "New York", "Northeast", 5.9), ("PA", "Pennsylvania", "Northeast", 3.8),
    ("NJ", "New Jersey", "Northeast", 2.8), ("MA", "Massachusetts", "Northeast", 2.1),
]

CATEGORIES = {
    1: dict(name="Notebooks & Paper", dept="School Supplies", w=0.17, price=(2.5, 18), margin=(0.38, 0.55), season="school", ret=0.03, qty=2.4),
    2: dict(name="Writing & Art Supplies", dept="School Supplies", w=0.13, price=(2, 25), margin=(0.40, 0.58), season="school", ret=0.025, qty=2.6),
    3: dict(name="Backpacks & Organizers", dept="School Supplies", w=0.08, price=(14, 70), margin=(0.30, 0.45), season="school", ret=0.06, qty=1.5),
    4: dict(name="Office Essentials", dept="Office Supplies", w=0.17, price=(3, 45), margin=(0.32, 0.50), season="office", ret=0.03, qty=2.2),
    5: dict(name="Office Furniture & Ergonomics", dept="Office Supplies", w=0.06, price=(40, 320), margin=(0.22, 0.38), season="office", ret=0.09, qty=1.15),
    6: dict(name="Packaging & Shipping", dept="Warehouse", w=0.17, price=(6, 80), margin=(0.20, 0.34), season="warehouse", ret=0.02, qty=2.8),
    7: dict(name="Storage & Shelving", dept="Warehouse", w=0.12, price=(25, 260), margin=(0.24, 0.40), season="warehouse", ret=0.05, qty=1.4),
    8: dict(name="Safety & Janitorial", dept="Warehouse", w=0.10, price=(5, 90), margin=(0.28, 0.45), season="warehouse", ret=0.02, qty=2.2),
}

SEASON = {  # Jan..Dec multipliers (normalised to mean 1 below)
    "school": [1.0, 0.75, 0.7, 0.7, 0.65, 0.8, 1.5, 2.4, 1.6, 0.8, 0.7, 0.8],
    "office": [1.25, 0.95, 0.95, 0.9, 0.9, 0.9, 0.95, 1.0, 1.2, 1.1, 1.1, 1.0],
    "warehouse": [0.9, 0.9, 0.95, 1.0, 1.0, 1.0, 0.95, 1.0, 1.05, 1.25, 1.4, 1.3],
}
SEASON = {k: np.array(v) / np.mean(v) for k, v in SEASON.items()}

PRODUCT_NAMES = {
    1: ["Composition Notebook 100ct", "Spiral Notebook 1-Subject", "Spiral Notebook 3-Subject", "Wide Ruled Filler Paper 200ct",
        "College Ruled Loose Leaf 300ct", "Graph Paper Pad", "Index Cards 3x5 500ct", "Sticky Notes 12-Pack", "Legal Pad Yellow 12-Pack",
        "Copy Paper 8.5x11 Ream", "Copy Paper Case 10 Reams", "Construction Paper Assorted", "Poster Board 10-Pack",
        "Student Planner Academic", "Hardcover Journal Lined"],
    2: ["No. 2 Pencils 96ct", "Mechanical Pencils 24ct", "Ballpoint Pens Blue 60ct", "Gel Pens Assorted 30ct", "Washable Markers 40ct",
        "Highlighters 12-Pack", "Crayons 64ct", "Colored Pencils 72ct", "Dry Erase Markers 24ct", "Permanent Markers 36ct",
        "Watercolor Paint Set", "Glue Sticks 30-Pack", "Safety Scissors 12-Pack", "Pencil Sharpener Electric", "Eraser Value Pack"],
    3: ["Classic Backpack 18in", "Rolling Backpack", "Mini Backpack Kids", "Laptop Backpack 15.6in", "Pencil Case Zip",
        "Lunch Box Insulated", "Binder 1in 12-Pack", "Binder 3in Heavy Duty", "Folder Pockets 50ct", "Accordion File Organizer",
        "Locker Shelf Organizer", "Desktop Organizer Mesh", "Supply Caddy Tabletop", "Clipboard Storage Box", "Book Bag Drawstring"],
    4: ["Stapler Desktop", "Staples Standard 5000ct", "Paper Clips Jumbo 1000ct", "Binder Clips Assorted", "Tape Dispenser Weighted",
        "Transparent Tape 12-Pack", "File Folders Letter 100ct", "Hanging File Folders 25ct", "Label Maker Tape", "Printer Ink Black",
        "Toner Cartridge Black", "Envelopes #10 500ct", "Business Card Holder", "Whiteboard 36x24", "Wall Calendar Monthly"],
    5: ["Ergonomic Office Chair", "Mesh Task Chair", "Standing Desk Converter", "Adjustable Monitor Arm", "Monitor Riser Stand",
        "Footrest Adjustable", "Keyboard Tray Underdesk", "Lumbar Support Cushion", "Desk Lamp LED", "Cable Management Kit",
        "Under-Desk Drawer", "Wrist Rest Set", "Laptop Stand Aluminum", "Anti-Fatigue Mat", "Bookcase 5-Shelf"],
    6: ["Corrugated Boxes 12x9x6 25ct", "Corrugated Boxes 18x14x12 20ct", "Poly Mailers 10x13 100ct", "Bubble Wrap Roll 100ft",
        "Packing Tape 6-Roll", "Stretch Wrap Film", "Packing Peanuts 20cu ft", "Shipping Labels 4x6 500ct", "Kraft Paper Roll",
        "Foam Pouches", "Padded Envelopes 50ct", "Tape Gun Dispenser", "Edge Protectors 100ct", "Pallet Wrap Heavy Duty",
        "Zip Bags Industrial 500ct"],
    7: ["Steel Shelving Unit 5-Tier", "Wire Shelving Rack", "Plastic Storage Bins 12-Pack", "Stackable Totes 6-Pack",
        "Heavy Duty Utility Cart", "Platform Truck", "Pallet Rack Beam", "Wall Mount Bin Rack", "Workbench Steel",
        "Parts Bin Organizer", "Storage Cabinet Lockable", "Label Holders 100ct", "Rolling Ladder Stool", "Drum Dolly",
        "Garage Cabinet"],
    8: ["Safety Gloves Nitrile 100ct", "Safety Glasses 12-Pack", "Hi-Vis Vest 10-Pack", "Hard Hat", "Ear Plugs 200 pair",
        "Dust Masks N95 20ct", "First Aid Kit 200pc", "Floor Cleaner Concentrate", "Trash Bags 55gal 100ct",
        "Paper Towels Bulk 12 Rolls", "Hand Sanitizer 1gal", "Mop & Bucket Set", "Disinfecting Wipes 6-Pack", "Broom Push 24in",
        "Caution Floor Signs 4-Pack"],
}

CHANNELS = {  # base CAC (USD), mean conversion rate used to derive SIMULATED clicks, CTR for simulated impressions
    "Search Ads": dict(cac=247.0, cr=0.034, ctr=0.040),
    "Social Ads": dict(cac=312.0, cr=0.016, ctr=0.012),
    "Email": dict(cac=91.0, cr=0.045, ctr=0.180),
    "Marketplace Sponsored": dict(cac=195.0, cr=0.052, ctr=0.025),
    "Display / Retargeting": dict(cac=364.0, cr=0.012, ctr=0.006),
    "Affiliate": dict(cac=156.0, cr=0.028, ctr=0.020),
}

TYPE_PROFILE = {  # share, orders/year, mean lifetime (months), qty multiplier, extra items/order, category multipliers (school, office, warehouse)
    "Consumer": dict(share=0.55, rate=2.4, life=15, qty=1.0, items=0.8, mult=(1.8, 1.0, 0.2)),
    "School": dict(share=0.20, rate=5.5, life=26, qty=1.8, items=1.5, mult=(2.5, 1.0, 0.3)),
    "Business": dict(share=0.25, rate=8.5, life=30, qty=2.2, items=1.9, mult=(0.15, 1.6, 1.8)),
}

FIRST = ["Olivia", "Liam", "Emma", "Noah", "Ava", "Elijah", "Sophia", "James", "Isabella", "Lucas", "Mia", "Mason", "Amelia", "Ethan",
         "Harper", "Logan", "Evelyn", "Daniel", "Abigail", "Henry", "Emily", "Jack", "Ella", "Owen", "Chloe", "Wyatt", "Grace", "Caleb",
         "Zoe", "Isaac", "Nora", "Aaron", "Priya", "Ravi", "Mei", "Diego", "Sofia", "Omar", "Hannah", "Marcus"]
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez",
        "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris", "Clark",
        "Lewis", "Robinson", "Walker", "Young", "Allen", "Nguyen", "Patel", "Kim", "Chen", "Singh", "Khan", "Cohen", "Murphy"]
PLACE = ["Maple Ridge", "Cedar Valley", "Lakeview", "Hillcrest", "Riverbend", "Oak Grove", "Pinecrest", "Summit", "Brookside", "Fairview",
         "Westbrook", "Eastgate", "Stonebridge", "Silver Creek", "Meadowlark", "Harbor Point", "Crescent", "Northfield", "Sunrise", "Willow Run"]
SCHOOL_KIND = ["Elementary School", "Middle School", "High School", "Academy", "Charter School", "Learning Center"]
BIZ_ADJ = ["Apex", "Bluepeak", "Cardinal", "Delta", "Evergreen", "Frontier", "Granite", "Horizon", "Ironwood", "Juniper", "Keystone",
           "Lumen", "Meridian", "Northwind", "Orbit", "Pioneer", "Quarry", "Redwood", "Sterling", "Triton"]
BIZ_NOUN = ["Logistics", "Fulfillment", "Print Works", "Distribution", "Workspace", "Supply", "Packaging", "Offices", "Trading", "Services"]
BIZ_SUFFIX = ["LLC", "Inc.", "Co.", "Group"]

PRICE_DRIFT = {2021: 0.95, 2022: 0.96, 2023: 0.97, 2024: 1.0, 2025: 1.035, 2026: 1.07}   # relative to 2024 base price
COST_DRIFT = {2021: 0.96, 2022: 0.97, 2023: 0.98, 2024: 1.0, 2025: 1.03, 2026: 1.055}


def _campaign_specs():
    """(theme, channel, month, day, duration_days, daily_budget, year)"""
    specs = []
    for y in (2024, 2025, 2026):
        g = (1.0 + 0.25 * (y - 2024)) * 2.6   # budget scale calibrated so blended ROAS is realistic (single digits)
        base = [
            ("Back to School", "Search Ads", 6, 20, 70, 260 * g),
            ("Back to School", "Social Ads", 7, 5, 50, 180 * g),
            ("Back to School", "Marketplace Sponsored", 7, 1, 60, 210 * g),
            ("Back to School", "Email", 7, 10, 40, 40 * g),
            ("Back to School", "Display / Retargeting", 7, 20, 35, 120 * g),
            ("Office Refresh", "Search Ads", 1, 8, 45, 150 * g),
            ("Spring Office Deals", "Affiliate", 3, 5, 40, 90 * g),
            ("Warehouse Peak Prep", "Search Ads", 10, 1, 55, 200 * g),
            ("Holiday Shipping Supplies", "Marketplace Sponsored", 10, 15, 45, 170 * g),
            ("Holiday Shipping Supplies", "Email", 11, 1, 28, 45 * g),
            ("Black Friday Sale", "Display / Retargeting", 11, 15, 16, 150 * g),
            ("Always-on Brand", "Affiliate", 9, 1, 60, 80 * g),
        ]
        for theme, ch, m, d, dur, bud in base:
            start = pd.Timestamp(year=y, month=m, day=d)
            if start > pd.Timestamp(DATA_END):
                continue
            specs.append((theme, ch, start, dur, bud, y))
    return specs


def generate(out_dir: Path | str = RAW_DIR, seed: int = SEED, scale: float = 1.0, inject_defects: bool = True) -> dict:
    """Generate raw CSVs. `scale` shrinks customer volume (used by tests). Returns a summary dict."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d0, d1 = pd.Timestamp(DATA_START), pd.Timestamp(DATA_END)
    all_days = pd.date_range(d0, d1, freq="D")
    n_days = len(all_days)

    # ---------------- regions / categories ----------------
    regions = pd.DataFrame(STATES, columns=["state_code", "state_name", "region_name", "weight"]).drop(columns="weight")
    regions = pd.concat([regions, pd.DataFrame([{"state_code": "UNK", "state_name": "Unknown", "region_name": "Unknown"}])], ignore_index=True)
    state_codes = [s[0] for s in STATES]
    state_w = np.array([s[3] for s in STATES]); state_w = state_w / state_w.sum()
    categories = pd.DataFrame([{"category_id": k, "category_name": v["name"], "department": v["dept"]} for k, v in CATEGORIES.items()])

    # ---------------- products ----------------
    prows = []
    pid = 1
    for cid, names in PRODUCT_NAMES.items():
        c = CATEGORIES[cid]
        for j, nm in enumerate(names):
            lo, hi = c["price"]
            price = float(np.clip(np.exp(rng.normal(np.log(np.sqrt(lo * hi)), 0.55)), lo, hi))
            price = max(0.99, round(price) - 0.01)
            margin = rng.uniform(*c["margin"])
            cost = round(price * (1 - margin), 2)
            prows.append(dict(product_id=pid, sku=f"{c['season'][:3].upper()}{cid}-{j + 1:03d}", product_name=nm, category_id=cid,
                              unit_cost=max(0.2, cost), list_price=price, pop=float(np.exp(rng.normal(0, 0.9))), launch=None))
            pid += 1
    prod = pd.DataFrame(prows)
    # launch dates: most before the window, 10 products launched inside the window
    launch = pd.Series(pd.to_datetime(rng.choice(pd.date_range("2021-01-01", "2023-12-01", freq="MS"), size=len(prod))))
    in_window = rng.choice(len(prod), size=10, replace=False)
    for i in in_window:
        launch.iloc[i] = pd.Timestamp(rng.choice(pd.date_range("2024-04-01", "2026-06-01", freq="MS")))
    prod["launch_date"] = pd.to_datetime(launch)
    # convert base price to "current (2026)" list price, keep cost consistent
    prod["base_price_2024"] = prod["list_price"]
    prod["base_cost_2024"] = prod["unit_cost"]
    prod["list_price"] = (prod["base_price_2024"] * PRICE_DRIFT[2026]).round(2)
    prod["unit_cost"] = (prod["base_cost_2024"] * COST_DRIFT[2026]).round(2)
    prod["unit_cost"] = np.minimum(prod["unit_cost"], prod["list_price"] * 0.97).round(2)

    # ---------------- campaigns ----------------
    crow = []
    for i, (theme, ch, start, dur, bud, y) in enumerate(_campaign_specs(), start=1):
        end = min(start + pd.Timedelta(days=dur - 1), d1)
        dur_eff = (end - start).days + 1
        spend = round(bud * dur_eff * rng.uniform(0.9, 1.1), 2)
        crow.append(dict(campaign_id=i, campaign_name=f"{theme} {y} - {ch}", channel=ch, start_date=start, end_date=end, spend=spend))
    camp = pd.DataFrame(crow)
    # scenario: Search budget cut in Oct-Nov 2026
    mask = (camp["channel"] == "Search Ads") & (camp["start_date"] >= pd.Timestamp("2026-10-01"))
    camp.loc[mask, "spend"] = (camp.loc[mask, "spend"] * 0.35).round(2)
    camp["cac"] = [CHANNELS[c]["cac"] * float(np.exp(rng.normal(0, 0.3))) for c in camp["channel"]]

    # ---------------- customers ----------------
    cust_rows = []   # (signup_date, campaign_id or None, legacy)
    # legacy customers (signed up before the data window)
    n_legacy = int(1500 * scale)
    legacy_dates = pd.to_datetime(rng.choice(pd.date_range("2021-01-01", "2023-12-31", freq="D"), size=n_legacy))
    cust_rows += [(d, None) for d in legacy_dates]
    # organic arrivals
    t_years = np.arange(n_days) / 365.0
    mon = all_days.month.values
    arrival_season = 0.5 * SEASON["school"][mon - 1] + 0.3 * SEASON["office"][mon - 1] + 0.2 * SEASON["warehouse"][mon - 1]
    lam = 1.45 * scale * (1 + 0.35 * t_years) * arrival_season
    n_org = rng.poisson(lam)
    for day, n in zip(all_days, n_org):
        cust_rows += [(day, None)] * int(n)
    # campaign-driven arrivals
    for _, c in camp.iterrows():
        n_new = int(rng.poisson(max(0.0, c["spend"] / c["cac"]) * scale))
        days = pd.date_range(c["start_date"], c["end_date"], freq="D")
        picks = rng.choice(days, size=n_new) if n_new else []
        cust_rows += [(pd.Timestamp(d), int(c["campaign_id"])) for d in picks]
    cust_rows.sort(key=lambda r: r[0])
    n_cust = len(cust_rows)

    types = list(TYPE_PROFILE)
    type_p = np.array([TYPE_PROFILE[t]["share"] for t in types])
    ctype = rng.choice(types, size=n_cust, p=type_p / type_p.sum())
    cstate = rng.choice(state_codes, size=n_cust, p=state_w)
    names = []
    for t in ctype:
        if t == "Consumer":
            names.append(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
        elif t == "School":
            names.append(f"{rng.choice(PLACE)} {rng.choice(SCHOOL_KIND)}")
        else:
            names.append(f"{rng.choice(BIZ_ADJ)} {rng.choice(BIZ_NOUN)} {rng.choice(BIZ_SUFFIX)}")
    cust = pd.DataFrame({
        "customer_id": np.arange(1, n_cust + 1),
        "customer_name": names,
        "customer_type": ctype,
        "state_code": cstate,
        "signup_date": [r[0] for r in cust_rows],
        "acquisition_campaign_id": pd.array([r[1] for r in cust_rows], dtype="Int64"),
    })
    # keep names unique-ish by appending a short synthetic suffix for duplicates
    dup = cust["customer_name"].duplicated(keep=False)
    cust.loc[dup, "customer_name"] = cust.loc[dup, "customer_name"] + " #" + cust.loc[dup, "customer_id"].astype(str)

    # ---------------- order-level seasonality & category probabilities ----------------
    cat_ids = list(CATEGORIES)
    base_w = np.array([CATEGORIES[c]["w"] for c in cat_ids])
    cat_season = np.array([SEASON[CATEGORIES[c]["season"]] for c in cat_ids])          # (8, 12)
    dept_idx = {"school": 0, "office": 1, "warehouse": 2}
    cat_dept = np.array([dept_idx[CATEGORIES[c]["season"]] for c in cat_ids])

    def cat_probs(ttype: str, month: int, scenario_pack_cut: bool) -> np.ndarray:
        mult = np.array(TYPE_PROFILE[ttype]["mult"])[cat_dept]
        w = base_w * cat_season[:, month - 1] * mult
        if scenario_pack_cut:
            w = w.copy(); w[cat_ids.index(6)] *= 0.55
        return w / w.sum()

    probs = {(t, m, s): np.cumsum(cat_probs(t, m, s)) for t in types for m in range(1, 13) for s in (False, True)}
    company_season = np.array([(base_w * cat_season[:, m] ).sum() for m in range(12)])
    company_season = company_season / company_season.max()
    wd_factor = np.array([1.10, 1.10, 1.05, 1.00, 0.95, 0.75, 0.80]); wd_factor = wd_factor / wd_factor.max()
    day_accept = company_season[mon - 1] * wd_factor[all_days.dayofweek.values]

    # product pools per category sorted by launch date for availability lookups
    pools = {}
    for cid in cat_ids:
        sub = prod[prod["category_id"] == cid].sort_values("launch_date")
        pops = sub["pop"].values
        cum_by_k = [None] * (len(sub) + 1)
        for k in range(1, len(sub) + 1):
            cp = np.cumsum(pops[:k]); cum_by_k[k] = cp / cp[-1]
        pools[cid] = dict(ids=sub["product_id"].values, launch=sub["launch_date"].values.astype("datetime64[D]"), cum=cum_by_k)

    # active-campaign lookup per day for attribution
    day_index = {d: i for i, d in enumerate(all_days)}
    active = [[] for _ in range(n_days)]
    for _, c in camp.iterrows():
        for d in pd.date_range(c["start_date"], c["end_date"], freq="D"):
            active[day_index[d]].append((int(c["campaign_id"]), c["spend"] / ((c["end_date"] - c["start_date"]).days + 1)))

    # ---------------- orders ----------------
    order_cust, order_day = [], []
    cust_arr = cust.to_dict("records")
    for rec in cust_arr:
        t = TYPE_PROFILE[rec["customer_type"]]
        signup = rec["signup_date"]
        life_days = rng.exponential(t["life"] * 30.4)
        end_life = signup + pd.Timedelta(days=life_days)
        lo = max(signup, d0)
        hi = min(end_life, d1)
        if hi < lo:
            continue
        rate = t["rate"] * float(np.exp(rng.normal(0, 0.5)))
        span_years = ((hi - lo).days + 1) / 365.0
        first_in_window = signup >= d0
        n_extra = rng.poisson(rate * span_years * (1.0 if first_in_window else 1.0))
        dates = []
        if first_in_window:
            dates.append(day_index[signup.normalize()])          # first purchase at signup
        if n_extra:
            lo_i, hi_i = day_index[lo.normalize()], day_index[hi.normalize()]
            cand = rng.integers(lo_i, hi_i + 1, size=n_extra * 4 + 4)
            acc = cand[rng.random(len(cand)) < day_accept[cand]]
            dates += list(acc[:n_extra])
        for di in dates:
            order_cust.append(rec["customer_id"]); order_day.append(int(di))
    orders = pd.DataFrame({"customer_id": order_cust, "day_idx": order_day})
    orders = orders.sort_values(["day_idx", "customer_id"], kind="stable").reset_index(drop=True)
    orders["order_id"] = np.arange(1, len(orders) + 1)
    orders["order_date"] = all_days[orders["day_idx"].values]

    cinfo = cust.set_index("customer_id")
    cust_type_map = cinfo["customer_type"].to_dict()
    cust_state_map = cinfo["state_code"].to_dict()
    cust_acq_map = cinfo["acquisition_campaign_id"].to_dict()
    first_order_idx = orders.groupby("customer_id")["order_id"].transform("min")
    is_first = (orders["order_id"] == first_order_idx).values

    scen_start = pd.Timestamp("2026-11-01")
    price_drift_by_year = PRICE_DRIFT
    disc_levels = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    disc_cum = np.cumsum([0.25, 0.30, 0.20, 0.15, 0.07, 0.03])
    disc_cum = disc_cum / disc_cum[-1]
    prod_idx = prod.set_index("product_id")

    o_camp, o_state, o_status = [], [], []
    lines = []
    for r_i in range(len(orders)):
        oid = int(orders.at[r_i, "order_id"]); cid_ = int(orders.at[r_i, "customer_id"]); day = orders.at[r_i, "order_date"]
        di = int(orders.at[r_i, "day_idx"])
        ttype = cust_type_map[cid_]; tp = TYPE_PROFILE[ttype]
        scen = bool(day >= scen_start)
        # attribution
        camp_id = None
        acq = cust_acq_map[cid_]
        if is_first[r_i] and pd.notna(acq) and rng.random() < 0.9:
            camp_id = int(acq)
        elif active[di] and rng.random() < 0.35:
            ids_w = active[di]
            wts = np.array([w for _, w in ids_w]); wts = wts / wts.sum()
            camp_id = int(ids_w[int(rng.choice(len(ids_w), p=wts))][0])
        o_camp.append(camp_id)
        o_state.append(cust_state_map[cid_] if rng.random() < 0.95 else str(rng.choice(state_codes, p=state_w)))
        # lines
        n_lines = int(min(7, 1 + rng.poisson(tp["items"])))
        chosen = set(); order_lines = []
        promo_boost = 0.0
        if camp_id is not None: promo_boost += 0.25
        if (day.month == 11 and day.day >= 22) or day.month == 8: promo_boost += 0.2
        for _ in range(n_lines):
            for _try in range(6):
                u = rng.random()
                ci = int(np.searchsorted(probs[(ttype, day.month, scen)], u))
                cat_id = cat_ids[min(ci, 7)]
                pool = pools[cat_id]
                k = int(np.searchsorted(pool["launch"], np.datetime64(day.date()), side="right"))
                if k == 0:
                    continue
                pj = int(np.searchsorted(pool["cum"][k], rng.random()))
                p_id = int(pool["ids"][min(pj, k - 1)])
                if p_id not in chosen:
                    chosen.add(p_id); break
            else:
                continue
            discount = 0.0
            if rng.random() < 0.22 + promo_boost:
                discount = float(disc_levels[int(np.searchsorted(disc_cum, rng.random()))])
            cat = CATEGORIES[cat_id]
            lam_q = cat["qty"] * tp["qty"] * (1 + 2.0 * discount)
            qty = int(np.clip(rng.poisson(lam_q), 1, 80))
            bulk = 0
            if rng.random() < 0.004:
                qty = int(min(400, qty * rng.integers(8, 15))); bulk = 1
            yr = day.year
            base_p = prod_idx.at[p_id, "base_price_2024"]; base_c = prod_idx.at[p_id, "base_cost_2024"]
            order_lines.append(dict(order_id=oid, product_id=p_id, quantity=qty,
                                    unit_price=round(base_p * price_drift_by_year[yr], 2), discount_pct=discount,
                                    unit_cost=round(base_c * COST_DRIFT[yr], 2), qty_outlier=bulk, _cat=cat_id))
        if not order_lines:
            o_status.append("Cancelled"); lines_to_add = []
            # still need at least one line so the order has value; fabricate a single line
            cat_id = int(cat_ids[int(np.searchsorted(probs[(ttype, day.month, scen)], rng.random()).clip(0, 7))])
            pool = pools[cat_id]
            k = max(1, int(np.searchsorted(pool["launch"], np.datetime64(day.date()), side="right")))
            p_id = int(pool["ids"][int(np.searchsorted(pool["cum"][k], rng.random()).clip(0, k - 1))])
            yr = day.year
            order_lines = [dict(order_id=oid, product_id=p_id, quantity=1, unit_price=round(prod_idx.at[p_id, "base_price_2024"] * price_drift_by_year[yr], 2),
                                discount_pct=0.0, unit_cost=round(prod_idx.at[p_id, "base_cost_2024"] * COST_DRIFT[yr], 2), qty_outlier=0, _cat=cat_id)]
        else:
            ret = max(CATEGORIES[l["_cat"]]["ret"] for l in order_lines)
            canc = 0.03
            if scen and any(l["_cat"] == 6 for l in order_lines):
                canc = 0.14
            u = rng.random()
            o_status.append("Cancelled" if u < canc else ("Returned" if u < canc + ret else "Completed"))
        lines += order_lines

    orders["campaign_id"] = pd.array(o_camp, dtype="Int64")
    orders["ship_state_code"] = o_state
    orders["status"] = o_status
    items = pd.DataFrame(lines).drop(columns="_cat")
    items.insert(0, "order_item_id", np.arange(1, len(items) + 1))

    # ---------------- campaign traffic metrics (SIMULATED) ----------------
    att = orders.groupby("campaign_id").size()
    imps, clks = [], []
    for _, c in camp.iterrows():
        n_att = int(att.get(c["campaign_id"], 0))
        cr = CHANNELS[c["channel"]]["cr"] * float(np.exp(rng.normal(0, 0.2)))
        clicks = int(max(n_att, round(n_att / cr)))
        impr = int(max(clicks, round(clicks / (CHANNELS[c["channel"]]["ctr"] * float(np.exp(rng.normal(0, 0.15)))))))
        clks.append(clicks); imps.append(impr)
    camp["clicks"] = clks; camp["impressions"] = imps
    camp["spend_source"] = "synthetic-ledger"; camp["traffic_source"] = "simulated"
    camp = camp.drop(columns="cac")

    # ---------------- inventory snapshot ----------------
    last90 = items.merge(orders[["order_id", "order_date", "status"]], on="order_id")
    last90 = last90[(last90["order_date"] > d1 - pd.Timedelta(days=90)) & (last90["status"] == "Completed")]
    daily = (last90.groupby("product_id")["quantity"].sum() / 90.0).reindex(prod["product_id"]).fillna(0.0)
    inv_rows = []
    for _, p in prod.iterrows():
        dd = float(daily.get(p["product_id"], 0.0))
        cid = int(p["category_id"])
        lead = int(rng.integers(7, 22) if CATEGORIES[cid]["dept"] != "Warehouse" else rng.integers(14, 36))
        cover = float(np.exp(rng.normal(np.log(48), 0.55)))
        if cid == 6:
            cover = float(rng.uniform(2.5, 9.0))       # planted shortage in Packaging & Shipping
        stock = int(round(dd * cover)) if dd > 0 else int(rng.integers(40, 300))
        inv_rows.append(dict(product_id=int(p["product_id"]), stock_on_hand=max(0, stock), reorder_level=int(np.ceil(dd * lead * 1.3)),
                             lead_time_days=lead, snapshot_date=d1))
    inv = pd.DataFrame(inv_rows)
    zero_idx = rng.choice(len(inv), size=3, replace=False)
    inv.loc[zero_idx, "stock_on_hand"] = 0

    # ---------------- final raw frames ----------------
    products_raw = prod[["product_id", "sku", "product_name", "category_id", "unit_cost", "list_price", "launch_date"]].copy()
    frames = {
        "regions": regions, "categories": categories, "campaigns": camp, "products": products_raw,
        "customers": cust, "orders": orders[["order_id", "customer_id", "order_date", "status", "ship_state_code", "campaign_id"]],
        "order_items": items, "inventory": inv,
    }
    for k in ("start_date", "end_date"):
        frames["campaigns"][k] = pd.to_datetime(frames["campaigns"][k]).dt.strftime("%Y-%m-%d")
    frames["products"]["launch_date"] = pd.to_datetime(frames["products"]["launch_date"]).dt.strftime("%Y-%m-%d")
    frames["customers"]["signup_date"] = pd.to_datetime(frames["customers"]["signup_date"]).dt.strftime("%Y-%m-%d")
    frames["orders"] = frames["orders"].copy()
    frames["orders"]["order_date"] = pd.to_datetime(frames["orders"]["order_date"]).dt.strftime("%Y-%m-%d")
    frames["inventory"]["snapshot_date"] = pd.to_datetime(frames["inventory"]["snapshot_date"]).dt.strftime("%Y-%m-%d")

    injected = {}
    if inject_defects:
        frames, injected = _inject_defects(frames, rng)

    for name, df in frames.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "_injected_defects.json").write_text(json.dumps(injected, indent=2))
    (out_dir / "README_SYNTHETIC.txt").write_text(
        "ALL FILES IN THIS FOLDER ARE SYNTHETIC DEMO DATA generated by ecompulse.generate_data.\n"
        "They do not come from Amazon or any real company. Defects were injected on purpose (see _injected_defects.json).\n")
    return {"rows": {k: len(v) for k, v in frames.items()}, "injected": injected}


def _inject_defects(frames: dict, rng: np.random.Generator):
    """Inject realistic data-quality problems. Returns (frames, ground-truth counts)."""
    inj: dict[str, int] = {}
    cust, orders, items, prods = frames["customers"].copy(), frames["orders"].copy(), frames["order_items"].copy(), frames["products"]

    def pick(n_total, frac, exclude=None):
        n = max(1, int(round(n_total * frac)))
        pool = np.arange(n_total) if exclude is None else np.setdiff1d(np.arange(n_total), exclude)
        return rng.choice(pool, size=min(n, len(pool)), replace=False)

    # ---- customers (value defects are applied to the original rows, duplicates are appended last,
    #      so the ground-truth counts stay exact)
    n_c = len(cust)
    miss_state = pick(n_c, 0.015)
    cust["state_code"] = cust["state_code"].astype(object)
    cust.loc[cust.index[miss_state], "state_code"] = np.nan; inj["customers_missing_state"] = len(miss_state)
    lower_idx = np.setdiff1d(pick(n_c, 0.02), miss_state)
    cust.loc[cust.index[lower_idx], "state_code"] = cust.loc[cust.index[lower_idx], "state_code"].str.lower() + " "
    inj["customers_state_format_issue"] = len(lower_idx)
    dup_idx = pick(n_c, 0.005)
    cust = pd.concat([cust, cust.iloc[dup_idx]], ignore_index=True); inj["customers_exact_duplicates"] = len(dup_idx)

    # ---- orders (apply to the original rows only; keep ground truth simple)
    n_o = len(orders)
    orders["status"] = orders["status"].astype(object)
    orders["order_date"] = orders["order_date"].astype(object)
    orders["ship_state_code"] = orders["ship_state_code"].astype(object)
    used: set = set()

    def take(frac):
        idx = pick(n_o, frac, exclude=np.array(sorted(used), dtype=int) if used else None)
        used.update(int(i) for i in idx)
        return idx

    status_idx = take(0.03)
    n_status_changed = 0
    sc = orders.columns.get_loc("status")
    for j, i in enumerate(status_idx):
        cur = orders.iat[i, sc]
        new = [cur.lower(), cur.upper() + " ", "Delivered" if cur == "Completed" else cur][j % 3]
        if new != cur:
            orders.iat[i, sc] = new; n_status_changed += 1
    inj["orders_status_format_issue"] = n_status_changed
    bad_date = take(0.003)
    orders.loc[orders.index[bad_date], "order_date"] = rng.choice(["2025-13-45", "N/A", "31/02/2025", ""], size=len(bad_date))
    inj["orders_invalid_date"] = len(bad_date)
    fut = take(0.0015)
    orders.loc[orders.index[fut], "order_date"] = "2027-03-15"; inj["orders_future_date"] = len(fut)
    miss_ship = take(0.01)
    orders.loc[orders.index[miss_ship], "ship_state_code"] = np.nan; inj["orders_missing_ship_state"] = len(miss_ship)
    orphan = take(0.002)
    orders.loc[orders.index[orphan], "customer_id"] = 900000 + np.arange(len(orphan)); inj["orders_orphan_customer"] = len(orphan)
    inj["_orders_removed_from_items"] = 0
    dup_o = pick(n_o, 0.004, exclude=np.array(sorted(used), dtype=int))
    orders = pd.concat([orders, orders.iloc[dup_o]], ignore_index=True); inj["orders_exact_duplicates"] = len(dup_o)

    # ---- order items
    n_i = len(items)
    items["discount_pct"] = items["discount_pct"].astype(float)
    items["unit_price"] = items["unit_price"].astype(float)
    items["quantity"] = items["quantity"].astype(float)
    iu: set = set()

    def itake(frac):
        idx = pick(n_i, frac, exclude=np.array(sorted(iu), dtype=int) if iu else None)
        iu.update(int(i) for i in idx)
        return idx

    # items belonging to rows that will be removed anyway are excluded from ground-truth by design (kept simple: we measure at row level)
    bad_q = itake(0.0025)
    items.loc[items.index[bad_q], "quantity"] = rng.choice([0, -1, -3], size=len(bad_q)); inj["items_nonpositive_quantity"] = len(bad_q)
    typo = itake(0.002)
    items.loc[items.index[typo], "unit_price"] = items.loc[items.index[typo], "unit_price"] * 10; inj["items_price_typo_x10"] = len(typo)
    miss_p = itake(0.001)
    items.loc[items.index[miss_p], "unit_price"] = np.nan; inj["items_missing_price"] = len(miss_p)
    miss_d = itake(0.02)
    items.loc[items.index[miss_d], "discount_pct"] = np.nan; inj["items_missing_discount"] = len(miss_d)
    pct_whole = [i for i in itake(0.01) if items.at[items.index[i], "discount_pct"] > 0]
    items.loc[items.index[pct_whole], "discount_pct"] = (items.loc[items.index[pct_whole], "discount_pct"] * 100).round(0)
    inj["items_discount_entered_as_percent"] = len(pct_whole)
    orphan_p = itake(0.0015)
    items.loc[items.index[orphan_p], "product_id"] = 99000 + np.arange(len(orphan_p)); inj["items_orphan_product"] = len(orphan_p)
    dup_i = pick(n_i, 0.003, exclude=np.array(sorted(iu), dtype=int))
    items = pd.concat([items, items.iloc[dup_i]], ignore_index=True); inj["items_exact_duplicates"] = len(dup_i)

    frames = {**frames, "customers": cust, "orders": orders, "order_items": items}
    inj.pop("_orders_removed_from_items", None)
    # raw file does not carry the helper outlier flag; the pipeline derives it
    frames["order_items"] = frames["order_items"].drop(columns=["qty_outlier"])
    return frames, inj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic raw CSV data for EcomPulse AI")
    ap.add_argument("--out", default=str(RAW_DIR))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--clean", action="store_true", help="do not inject data-quality defects")
    a = ap.parse_args()
    info = generate(a.out, a.seed, a.scale, inject_defects=not a.clean)
    print(json.dumps(info, indent=2))
