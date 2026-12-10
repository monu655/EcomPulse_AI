"""Filter model shared by every page, KPI and report."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

ONE_DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Filters:
    start: pd.Timestamp
    end: pd.Timestamp
    categories: tuple = ()
    regions: tuple = ()
    customer_types: tuple = ()
    channels: tuple = ()

    # ---- hashing / serialisation (used as cache keys) -----------------------------------
    def key(self) -> tuple:
        return (self.start.strftime("%Y-%m-%d"), self.end.strftime("%Y-%m-%d"), tuple(sorted(self.categories)),
                tuple(sorted(self.regions)), tuple(sorted(self.customer_types)), tuple(sorted(self.channels)))

    @staticmethod
    def from_key(k: tuple) -> "Filters":
        return Filters(pd.Timestamp(k[0]), pd.Timestamp(k[1]), tuple(k[2]), tuple(k[3]), tuple(k[4]), tuple(k[5]))

    # ---- helpers ------------------------------------------------------------------------
    @property
    def days(self) -> int:
        return int((self.end - self.start).days) + 1

    def prev_window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Immediately preceding window of equal length."""
        pe = self.start - ONE_DAY
        ps = pe - pd.Timedelta(days=self.days - 1)
        return ps, pe

    def without_dims(self) -> "Filters":
        return replace(self, categories=(), regions=(), customer_types=())

    def with_dates(self, start: pd.Timestamp, end: pd.Timestamp) -> "Filters":
        return replace(self, start=pd.Timestamp(start), end=pd.Timestamp(end))

    def describe(self) -> str:
        def part(label, vals):
            return f"{label}: {', '.join(vals)}" if vals else f"{label}: all"
        return (f"{self.start:%d %b %Y} to {self.end:%d %b %Y} | " + " | ".join([
            part("Category", self.categories), part("Region", self.regions),
            part("Customer type", self.customer_types), part("Channel", self.channels)]))

    @property
    def has_dim_filters(self) -> bool:
        return bool(self.categories or self.regions or self.customer_types)


def apply_filters(fact: pd.DataFrame, f: Filters, start=None, end=None, dates: bool = True, dims: bool = True,
                  channels: bool = True) -> pd.DataFrame:
    """Return the order lines that satisfy the filters (all order statuses)."""
    m = np.ones(len(fact), dtype=bool)
    if dates:
        s = pd.Timestamp(start) if start is not None else f.start
        e = pd.Timestamp(end) if end is not None else f.end
        m &= (fact["order_date"] >= s).values & (fact["order_date"] <= e).values
    if dims:
        if f.categories:
            m &= fact["category"].isin(f.categories).values
        if f.regions:
            m &= fact["region"].isin(f.regions).values
        if f.customer_types:
            m &= fact["customer_type"].isin(f.customer_types).values
    if channels and f.channels:
        m &= fact["channel"].isin(f.channels).values
    return fact[m]


def completed(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "Completed"]


def pct_change(cur: float, prev: float) -> float:
    if prev is None or cur is None or not np.isfinite(prev) or prev == 0:
        return float("nan")
    return (cur - prev) / abs(prev)


def safe_div(a, b, default=float("nan")):
    try:
        if b is None or b == 0 or not np.isfinite(b):
            return default
        return a / b
    except Exception:
        return default
