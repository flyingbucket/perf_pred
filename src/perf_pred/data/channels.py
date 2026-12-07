"""PMU channel schema shared by every data stage.

This module is a leaf: it imports nothing from the rest of the package, so both
preparation and progress reparameterization can depend on it without cycles.
"""

from __future__ import annotations

# (C,) event order used by ProgressSeries.rates and by every model tensor.
CHANNELS = [
    "cycles:u",
    "instructions:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
]
# Translation targets: every channel except cycles.
TARGET_CHANNELS = [
    "cycles:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
]
