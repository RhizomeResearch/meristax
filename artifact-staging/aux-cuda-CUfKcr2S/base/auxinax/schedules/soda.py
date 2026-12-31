"""Backward-compatible SODA imports.

SODA lives under :mod:`auxinax.optim.soda`; this module preserves the previous
``auxinax.schedules.soda`` import path.
"""

from auxinax.optim.soda import (
    soda,
    soda_adam,
    soda_kron,
    soda_muon,
    soda_prism,
    soda_rmnp,
)

__all__ = [
    "soda",
    "soda_adam",
    "soda_kron",
    "soda_muon",
    "soda_prism",
    "soda_rmnp",
]
