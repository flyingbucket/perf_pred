"""PMU channel schema shared by every data stage.

This module is a leaf: it imports nothing from the rest of the package, so both
preparation and progress reparameterization can depend on it without cycles.

Every rate series is per instruction, never per second.  ``instructions:u`` is
therefore the progress axis itself (``AXIS_CHANNEL``), not a channel: its
per-instruction value is identically 1 and carries no signal.
"""

from __future__ import annotations

# (C,) event order used by ProgressSeries.rates and by every model tensor.
CHANNELS = [
    "cycles:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
]

# The progress axis: every series is binned by retired instructions.
AXIS_CHANNEL = "instructions:u"

# Translation targets: every channel is translated.
TARGET_CHANNELS = list(CHANNELS)

# Events a usable run must cover: the axis plus every translated channel.
REQUIRED_EVENTS = CHANNELS + [AXIS_CHANNEL]
