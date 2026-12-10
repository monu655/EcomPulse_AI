"""Small formatting helpers shared by UI, assistant and reports."""
from __future__ import annotations

import math


def _ok(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def money(x, decimals: int = 0) -> str:
    if not _ok(x):
        return "n/a"
    x = float(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1_000_000_000:
        return f"{sign}${x / 1e9:.2f}B"
    if x >= 1_000_000:
        return f"{sign}${x / 1e6:.2f}M"
    if x >= 100_000:
        return f"{sign}${x / 1e3:,.0f}K"
    return f"{sign}${x:,.{decimals}f}"


def money_full(x, decimals: int = 0) -> str:
    if not _ok(x):
        return "n/a"
    return f"-${abs(float(x)):,.{decimals}f}" if float(x) < 0 else f"${float(x):,.{decimals}f}"


def num(x, decimals: int = 0) -> str:
    if not _ok(x):
        return "n/a"
    return f"{float(x):,.{decimals}f}"


def pct(x, decimals: int = 1, signed: bool = False) -> str:
    if not _ok(x):
        return "n/a"
    v = float(x) * 100
    return f"{v:+.{decimals}f}%" if signed else f"{v:.{decimals}f}%"
