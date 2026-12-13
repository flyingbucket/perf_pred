"""Machine metadata table: ids, hosts, cpu suffixes, arch and family."""

from pathlib import Path

import pytest

from perf_pred.data.machines import (
    ARCH_MACHINES,
    MACHINES,
    MAGI_MACHINES,
    PERFCOUNT_MACHINES,
    arch_of,
    cpu_of,
    host_of,
    load_machines,
    within_arch_pairs,
)

X86 = (
    "x86_server",
    "x86_desktop_heterogeneous_cpu0",
    "x86_desktop_heterogeneous_cpu16",
    "magi_tp",
    "magi_desktop",
)
ARM = (
    "arm_server",
    "arm_desktop",
    "arm_edge_heterogeneous_cpu1",
    "arm_edge_heterogeneous_cpu4",
)
PERFCOUNT = (
    "x86_server",
    "x86_desktop_heterogeneous_cpu0",
    "x86_desktop_heterogeneous_cpu16",
    "arm_server",
    "arm_desktop",
    "arm_edge_heterogeneous_cpu1",
    "arm_edge_heterogeneous_cpu4",
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "machines.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_metadata_covers_every_machine_and_host():
    assert len(MACHINES) == 9
    assert set(MACHINES) == set(X86) | set(ARM)
    assert ARCH_MACHINES == {"x86": X86, "arm": ARM}
    assert set(host_of(machine) for machine in MACHINES) == {
        "x86_server",
        "x86_desktop_heterogeneous",
        "arm_server",
        "arm_desktop",
        "arm_edge_heterogeneous",
        "magi_tp",
        "magi_desktop",
    }


def test_families_split_perfcount_from_magi():
    assert PERFCOUNT_MACHINES == PERFCOUNT
    assert MAGI_MACHINES == ("magi_tp", "magi_desktop")


def test_arch_of_includes_magi_as_x86():
    assert arch_of("arm_server") == "arm"
    assert arch_of("magi_tp") == "x86"
    with pytest.raises(ValueError, match="nope"):
        arch_of("nope")


def test_host_and_cpu_suffix():
    assert host_of("arm_edge_heterogeneous_cpu4") == "arm_edge_heterogeneous"
    assert cpu_of("arm_edge_heterogeneous_cpu4") == 4
    assert cpu_of("magi_tp") is None
    with pytest.raises(ValueError, match="nope"):
        host_of("nope")


def test_within_arch_pairs_is_ordered_both_ways_and_skips_self():
    got = within_arch_pairs(("x86_server", "arm_server", "x86_desktop_heterogeneous_cpu0"))
    assert set(got) == {
        ("x86_server", "x86_desktop_heterogeneous_cpu0"),
        ("x86_desktop_heterogeneous_cpu0", "x86_server"),
    }
    assert len(got) == 2


def test_within_arch_pairs_is_empty_for_one_machine():
    assert within_arch_pairs(("arm_server",)) == []


def test_loader_reads_a_minimal_table(tmp_path):
    table = load_machines(
        _write(
            tmp_path,
            "machine,host,cpu,arch,family\n"
            "m1,m1,,x86,magi\n"
            "m2_cpu3,m2,3,arm,perfcount\n",
        )
    )
    assert table.machines == ("m1", "m2_cpu3")
    assert table["m2_cpu3"].cpu == 3
    assert table["m1"].family == "magi"
    assert table.arch_machines == {"x86": ("m1",), "arm": ("m2_cpu3",)}


def test_loader_rejects_duplicate_machines(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_machines(
            _write(
                tmp_path,
                "machine,host,cpu,arch,family\n"
                "m1,m1,,x86,magi\n"
                "m1,m1,,x86,magi\n",
            )
        )


def test_loader_rejects_unknown_arch_and_family(tmp_path):
    with pytest.raises(ValueError, match="arch"):
        load_machines(
            _write(tmp_path, "machine,host,cpu,arch,family\nm1,m1,,riscv,magi\n")
        )
    with pytest.raises(ValueError, match="family"):
        load_machines(
            _write(tmp_path, "machine,host,cpu,arch,family\nm1,m1,,x86,other\n")
        )


def test_loader_rejects_inconsistent_cpu_suffix(tmp_path):
    with pytest.raises(ValueError, match="cpu"):
        load_machines(
            _write(
                tmp_path,
                "machine,host,cpu,arch,family\n"
                "m1_cpu2,m1,,x86,perfcount\n",
            )
        )
    with pytest.raises(ValueError, match="cpu"):
        load_machines(
            _write(
                tmp_path,
                "machine,host,cpu,arch,family\n"
                "m1,m1,2,x86,perfcount\n",
            )
        )
    with pytest.raises(ValueError, match="cpu"):
        load_machines(
            _write(
                tmp_path,
                "machine,host,cpu,arch,family\n"
                "m1_cpu2,m1,3,x86,perfcount\n",
            )
        )


def test_loader_rejects_empty_machine_or_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="machine"):
        load_machines(
            _write(tmp_path, "machine,host,cpu,arch,family\n,m1,,x86,magi\n")
        )
    with pytest.raises(ValueError, match="column"):
        load_machines(_write(tmp_path, "machine,host\nm1,m1\n"))
