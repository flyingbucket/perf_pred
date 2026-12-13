"""Static hardware vector, cache way selection and core-group lookup."""

import os
from pathlib import Path

import numpy as np
import pytest

from perf_pred.data.resolve_static import FEATURE_ORDER, group_for_cpu, vector
from perf_pred.data.schemas import STATIC_DIM

EXPECTED = (
    "l1d_size_kib",
    "l1d_ways",
    "l1d_line_bytes",
    "l1i_size_kib",
    "l1i_ways",
    "l1i_line_bytes",
    "l2_size_kib",
    "l2_ways",
    "l2_line_bytes",
    "l3_size_kib",
    "l3_ways",
    "l3_line_bytes",
    "physical_cores",
    "logical_cpus",
    "threads_per_core",
    "sockets",
    "max_mhz",
    "min_mhz",
    "memory_total_kib",
    "numa_nodes",
)


def _static_toml(
    tmp_path: Path,
    *,
    l3_kib: int = 4096,
    max_mhz: int = 3000,
    l1d: tuple[tuple[int, int, str], ...] = ((32, 4, "0"),),
) -> Path:
    """Write a minimal ``static.toml`` and return its path."""
    l1d_rows = "\n".join(
        f"""
[[caches]]
level = 1
type = "data"
size_kib = {size}
ways = {ways}
line_bytes = 64
shared_cpu_list = "{cpus}"
"""
        for size, ways, cpus in l1d
    )
    path = tmp_path / "static.toml"
    path.write_text(
        f"""
schema_version = 1

[cpu]
logical_cpus = 8
physical_cores = 8
sockets = 1
threads_per_core = 1
max_mhz = {max_mhz}
min_mhz = 1000
{l1d_rows}
[[caches]]
level = 1
type = "instruction"
size_kib = 32
ways = 4
line_bytes = 64
shared_cpu_list = "0"

[[caches]]
level = 2
type = "unified"
size_kib = 512
ways = 8
line_bytes = 64
shared_cpu_list = "0"

[[caches]]
level = 3
type = "unified"
size_kib = {l3_kib}
ways = 16
line_bytes = 64
shared_cpu_list = "0-7"

[memory]
total_kib = 8388608
""",
        encoding="utf-8",
    )
    return path


def _machine_toml(
    tmp_path: Path,
    *,
    p_mhz: int = 4000,
    e_mhz: int = 2000,
) -> Path:
    """Write a sibling ``machine.toml`` with P/E core groups."""
    path = tmp_path / "machine.toml"
    path.write_text(
        f"""
schema_version = 2
machine_id = "x86_desktop_heterogeneous"

[[core_groups]]
name = "p"
role = "performance"
cpus = [0, 1, 2, 3]
max_mhz = {p_mhz}

[[core_groups]]
name = "e"
role = "efficiency"
cpus = [4, 5, 6, 7]
max_mhz = {e_mhz}
""",
        encoding="utf-8",
    )
    return path


def test_feature_order_is_twenty_and_includes_ways():
    assert STATIC_DIM == 20
    assert FEATURE_ORDER == EXPECTED
    assert len(FEATURE_ORDER) == STATIC_DIM


def test_vector_shape_log_scale_and_ways(tmp_path):
    v = vector(_static_toml(tmp_path, l3_kib=16384))
    assert v.shape == (20,)
    assert v[FEATURE_ORDER.index("l3_size_kib")] == pytest.approx(np.log1p(16384))
    assert v[FEATURE_ORDER.index("l3_ways")] == pytest.approx(16)
    assert v[FEATURE_ORDER.index("l1d_ways")] == pytest.approx(4)
    assert v[FEATURE_ORDER.index("memory_total_kib")] == pytest.approx(
        np.log1p(8388608)
    )
    assert v[FEATURE_ORDER.index("max_mhz")] == pytest.approx(3000)


def test_core_group_selects_matching_cache_and_max_mhz(tmp_path):
    static = _static_toml(
        tmp_path,
        l1d=((48, 12, "0"), (32, 8, "4")),
    )
    _machine_toml(tmp_path)
    p = vector(static, core_group="p")
    e = vector(static, core_group="e")
    assert p[FEATURE_ORDER.index("l1d_size_kib")] == pytest.approx(np.log1p(48))
    assert p[FEATURE_ORDER.index("l1d_ways")] == pytest.approx(12)
    assert e[FEATURE_ORDER.index("l1d_size_kib")] == pytest.approx(np.log1p(32))
    assert e[FEATURE_ORDER.index("l1d_ways")] == pytest.approx(8)
    assert p[FEATURE_ORDER.index("max_mhz")] == pytest.approx(4000)
    assert e[FEATURE_ORDER.index("max_mhz")] == pytest.approx(2000)


def test_machine_wide_vector_picks_the_largest_cache(tmp_path):
    v = vector(_static_toml(tmp_path, l1d=((48, 12, "0"), (32, 8, "4"))))
    assert v[FEATURE_ORDER.index("l1d_size_kib")] == pytest.approx(np.log1p(48))
    assert v[FEATURE_ORDER.index("l1d_ways")] == pytest.approx(12)


def test_unknown_core_group_names_group_and_available(tmp_path):
    static = _static_toml(tmp_path)
    _machine_toml(tmp_path)
    with pytest.raises(
        ValueError, match=r"unknown core group 'x'; available groups: p, e"
    ):
        vector(static, core_group="x")


def test_machine_mtime_invalidates_cached_vector(tmp_path):
    static = _static_toml(tmp_path)
    machine = _machine_toml(tmp_path, p_mhz=4000)
    i = FEATURE_ORDER.index("max_mhz")
    assert vector(static, core_group="p")[i] == pytest.approx(4000)

    _machine_toml(tmp_path, p_mhz=4500)
    later = machine.stat().st_mtime_ns + 1
    os.utime(machine, ns=(later, later))
    assert vector(static, core_group="p")[i] == pytest.approx(4500)


def test_group_for_cpu(tmp_path):
    machine = _machine_toml(tmp_path)
    assert group_for_cpu(machine, 0) == "p"
    assert group_for_cpu(machine, 5) == "e"
    assert group_for_cpu(machine, None) is None
    assert group_for_cpu(machine, 99) is None


def test_real_machine_core_groups_drive_max_mhz():
    static = Path("data/machines/arm_edge_heterogeneous/static.toml")
    i = FEATURE_ORDER.index("max_mhz")
    assert vector(static, core_group="ooo")[i] == pytest.approx(2000)
    assert vector(static, core_group="ino")[i] == pytest.approx(1000)


def test_real_heterogeneous_caches_follow_the_core_group():
    static = Path("data/machines/x86_desktop_heterogeneous/static.toml")
    size = FEATURE_ORDER.index("l1d_size_kib")
    p = vector(static, core_group="p")
    e = vector(static, core_group="e")
    assert p[size] == pytest.approx(np.log1p(48))
    assert e[size] == pytest.approx(np.log1p(32))


def test_group_for_cpu_reads_real_machine_files():
    x86 = Path("data/machines/x86_desktop_heterogeneous/machine.toml")
    assert group_for_cpu(x86, 0) == "p"
    assert group_for_cpu(x86, 16) == "e"

    arm = Path("data/machines/arm_edge_heterogeneous/machine.toml")
    assert group_for_cpu(arm, 0) == "ooo"
    assert group_for_cpu(arm, 4) == "ino"
    assert group_for_cpu(arm, 99) is None
