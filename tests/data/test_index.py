"""Parsing of collection paths into bench/freq/phase keys."""

import shutil

import pytest

from perf_pred.data.index import PHASE_BASE, parse_path, scan
from perf_pred.data.paths import PERFCOUNT_ROOT

ROOT = PERFCOUNT_ROOT


def test_magi_spec_phase_maps_train_test_ref():
    f = parse_path(
        ROOT,
        ROOT / "magi_tp/spec_2017/spec_2017_4.2GHz/"
        "aligned_spec_500.perlbench_r_4.2GHz_phase1.csv",
    )
    assert (f.kind, f.bench, f.freq, f.phase) == (
        "spec",
        "500.perlbench_r",
        "4.2GHz",
        1,
    )


@pytest.mark.parametrize(
    ("suffix", "phase"), [("train", -2), ("test", -1), ("ref0", 0), ("ref4", 4)]
)
def test_spec_inputs_use_the_shared_pairing_key(tmp_path, suffix, phase):
    path = (
        tmp_path
        / "magi_tp/spec_2017/spec_2017_4.2GHz"
        / f"aligned_spec_502.gcc_r_4.2GHz_{suffix}.csv"
    )
    path.parent.mkdir(parents=True)
    path.touch()
    (file,) = scan(tmp_path)
    assert (file.machine, file.bench, file.freq, file.phase) == (
        "magi_tp",
        "502.gcc_r",
        "4.2GHz",
        phase,
    )


def test_magi_hybrid_and_probe_are_phase_zero():
    h = parse_path(
        ROOT,
        ROOT / "magi_tp/hybrid/hybrid_4.2GHz/aligned_hybrid_cfg007_4.2GHz_phase0.csv",
    )
    p = parse_path(
        ROOT,
        ROOT / "magi_tp/probe/probe_4.2GHz/aligned_probe_tt_chained_4.2GHz_phase0.csv",
    )
    assert (h.kind, h.bench, h.phase) == ("hybrid", "cfg007", 0)
    assert (p.kind, p.bench, p.phase) == ("probe", "tt_chained", 0)


def test_perfcount_cpu_becomes_machine_suffix():
    f = parse_path(
        ROOT,
        ROOT / "x86_desktop_heterogeneous/spec_2017/spec_2017_1ghz/"
        "aligned_spec_500.perlbench_r_4.0GHz_cpu16_phase0.csv",
    )
    assert (f.host, f.cpu, f.machine) == (
        "x86_desktop_heterogeneous",
        16,
        "x86_desktop_heterogeneous_cpu16",
    )


def test_single_cpu_host_loses_the_suffix():
    files = scan(ROOT)
    assert {f.machine for f in files if f.host == "arm_desktop"} == {"arm_desktop"}


def test_multi_cpu_host_keeps_the_suffix():
    machines = {f.machine for f in scan(ROOT) if f.host == "x86_desktop_heterogeneous"}
    assert machines == {
        "x86_desktop_heterogeneous_cpu0",
        "x86_desktop_heterogeneous_cpu16",
    }


def test_dacapo_schemes_get_distinct_phases():
    c1 = parse_path(
        ROOT,
        ROOT / "arm_desktop/dacapo_c1/dacapo_c1_1ghz/"
        "aligned_dacapo_avrora_1.0GHz_cpu0_phase0.csv",
    )
    c2 = parse_path(
        ROOT,
        ROOT / "arm_desktop/dacapo_c2/dacapo_c2_1ghz/"
        "aligned_dacapo_avrora_1.0GHz_cpu0_phase0.csv",
    )
    assert (c1.bench, c2.phase) == (c2.bench, c1.phase + 1)


def test_phase_bases_register_train_test_ref():
    assert PHASE_BASE == {
        "spec_2017": 0,
        "spec_2026": 3,
        "dacapo_c1": 6,
        "dacapo_c2": 7,
    }


def test_duplicate_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        scan(_tree_with_two_copies(tmp_path))


def test_unknown_freq_label_is_rejected():
    with pytest.raises(ValueError, match="freq"):
        parse_path(
            ROOT,
            ROOT / "magi_tp/spec_2017/spec_2017_unknownGHz/"
            "aligned_spec_500.perlbench_r_unknownGHz_phase0.csv",
        )


def test_non_csv_files_are_skipped():
    assert parse_path(ROOT, ROOT / "magi_conversion_manifest.json") is None
    assert all(f.path.suffix == ".csv" for f in scan(ROOT))


def test_scan_is_sorted_and_keys_unique():
    files = scan(ROOT)
    keys = [(f.machine, f.kind, f.bench, f.freq, f.phase) for f in files]
    assert files
    assert files == sorted(files)
    assert len(keys) == len(set(keys))


def _tree_with_two_copies(tmp_path):
    source = (
        ROOT / "arm_desktop/spec_2017/spec_2017_1ghz/"
        "aligned_spec_500.perlbench_r_1.0GHz_cpu0_phase0.csv"
    )
    for copy in ("first", "second"):
        target = tmp_path / "arm_desktop/spec_2017" / copy / source.name
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
    return tmp_path
