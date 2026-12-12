"""Machine id lists grouped by instruction-set architecture.

Entries are the machine ids produced by ``index.scan``, not host directory
names.  ``scan`` collapses ``<host>_cpu<k>`` back to ``<host>`` when the host has
a single cpu group, and keeps the suffix only when several groups exist, so the
ids below must match the post-collapse names.

Cross-architecture pairs are never built: cycles per instruction do not transfer
between them.
"""

from __future__ import annotations

ARCH_MACHINES: dict[str, tuple[str, ...]] = {
    "x86": (
        "x86_server",
        "x86_desktop_heterogeneous_cpu0",
        "x86_desktop_heterogeneous_cpu16",
    ),
    "arm": (
        "arm_server",
        "arm_desktop",
        "arm_edge_heterogeneous_cpu1",
        "arm_edge_heterogeneous_cpu4",
    ),
}

PERFCOUNT_MACHINES: tuple[str, ...] = ARCH_MACHINES["x86"] + ARCH_MACHINES["arm"]

MAGI_MACHINES: tuple[str, ...] = ("magi_tp", "magi_desktop")

SRC_MACHINE = "magi_tp"
DST_MACHINE = "magi_desktop"
