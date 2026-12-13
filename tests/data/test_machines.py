"""Machine ids and architecture-aware pairing helpers."""

import pytest

from perf_pred.data.machines import (
    ARCH_MACHINES,
    DST_MACHINE,
    MAGI_MACHINES,
    PERFCOUNT_MACHINES,
    SRC_MACHINE,
    arch_of,
    within_arch_pairs,
)

X86 = (
    "x86_server",
    "x86_desktop_heterogeneous_cpu0",
    "x86_desktop_heterogeneous_cpu16",
)
ARM = (
    "arm_server",
    "arm_desktop",
    "arm_edge_heterogeneous_cpu1",
    "arm_edge_heterogeneous_cpu4",
)


def test_arch_groups_hold_the_collapsed_machine_ids():
    assert ARCH_MACHINES == {"x86": X86, "arm": ARM}
    assert PERFCOUNT_MACHINES == X86 + ARM


def test_magi_endpoints_are_fixed():
    assert MAGI_MACHINES == ("magi_tp", "magi_desktop")
    assert SRC_MACHINE == "magi_tp"
    assert DST_MACHINE == "magi_desktop"


def test_arch_of_known_and_unknown():
    assert arch_of("arm_server") == "arm"
    assert arch_of("x86_server") == "x86"
    with pytest.raises(ValueError, match="nope"):
        arch_of("nope")


def test_within_arch_pairs_is_ordered_both_ways_and_skips_self():
    got = within_arch_pairs(("x86_server", "arm_server", "x86_desktop_heterogeneous_cpu0"))
    assert set(got) == {
        ("x86_server", "x86_desktop_heterogeneous_cpu0"),
        ("x86_desktop_heterogeneous_cpu0", "x86_server"),
    }
    assert len(got) == 2


def test_within_arch_pairs_is_empty_for_one_machine():
    assert within_arch_pairs(("arm_server",)) == []
