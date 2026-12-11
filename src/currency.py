"""
Currency conversion and Indian Rupee formatting helpers for UI display only.

The underlying credit risk models are trained strictly on Deutsche Marks (DM)
from the 1994 German Credit dataset. All Rupee figures are approximate
conversions for readability; the model is not calibrated for Indian borrowers.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Exchange-rate configuration (single editable config block)
# ---------------------------------------------------------------------------
DM_PER_EUR: float = 1.95583  # Official fixed EUR/DEM conversion rate
EUR_INR: float = 99.81       # Editable: set to the current EUR/INR rate
RATE_DATE: str = "2026-12-11"
INR_PER_DM: float = EUR_INR / DM_PER_EUR  # ~51.03 INR per 1 DM

# Training DM bounds from the 1994 German Credit dataset
DM_MIN: float = 250.0
DM_MAX: float = 18424.0


def dm_to_inr(dm: float) -> float:
    """Convert Deutsche Marks (DM) to Indian Rupees (INR)."""
    return float(dm) * INR_PER_DM


def inr_to_dm(inr: float) -> float:
    """Convert Indian Rupees (INR) to Deutsche Marks (DM)."""
    return float(inr) / INR_PER_DM


def clip_dm(dm: float, lo: float = DM_MIN, hi: float = DM_MAX) -> tuple[float, bool]:
    """Clip a DM value to [lo, hi] and return (clipped_value, was_clipped)."""
    val = float(dm)
    if val < lo:
        return float(lo), True
    if val > hi:
        return float(hi), True
    return val, False


def format_indian_number(amount: float) -> str:
    """
    Format a number with Indian 2,2,3 digit grouping (rounded to nearest integer).

    Example: 128009 -> '1,28,009', 118340 -> '1,18,340'.
    """
    neg = amount < 0
    n = int(round(abs(float(amount))))
    s = str(n)
    if len(s) <= 3:
        grouped = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last3
    return f"-{grouped}" if neg else grouped


def format_lakh_crore(inr: float) -> str:
    """Format an INR amount in lakh or crore form (e.g. '1.18 lakh', '1.25 crore')."""
    val = float(inr)
    if abs(val) >= 1e7:
        return f"{val / 1e7:.2f} crore"
    return f"{val / 1e5:.2f} lakh"


def format_inr(inr: float, with_lakh: bool = False) -> str:
    """
    Format an INR amount using Indian digit grouping (e.g. 'Rs 1,18,340').

    If with_lakh=True, appends the lakh/crore form (e.g. 'Rs 1,18,340 (1.18 lakh)').
    """
    grouped = format_indian_number(inr)
    base = f"-Rs {grouped[1:]}" if grouped.startswith("-") else f"Rs {grouped}"
    if with_lakh:
        return f"{base} ({format_lakh_crore(inr)})"
    return base
