"""Machine ids produced by ``index.scan``, grouped by instruction set.

Cross-architecture pairs are never built: cycles per instruction do not transfer
between x86 and arm.
"""

from __future__ import annotations

from collections.abc import Sequence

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

# NOTE: this should resolve from config file, and magi_tp magi_desktop are also x86 machines
SRC_MACHINE = "magi_tp"
DST_MACHINE = "magi_desktop"


def arch_of(machine: str) -> str:
    """Instruction-set group of a machine id; unknown ids are a hard error."""
    for arch, members in ARCH_MACHINES.items():
        if machine in members:
            return arch
    raise ValueError(
        f"unknown machine {machine!r}; choose from {sorted(PERFCOUNT_MACHINES)}"
    )


def within_arch_pairs(machines: Sequence[str]) -> list[tuple[str, str]]:
    """Ordered same-architecture pairs, both directions, no self pairs."""
    return [
        (src, dst)
        for src in machines
        for dst in machines
        if src != dst and arch_of(src) == arch_of(dst)
    ]
