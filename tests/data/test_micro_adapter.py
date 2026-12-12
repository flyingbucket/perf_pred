"""Adapter tests: perf_data processed micro parquet -> npz progress series."""

import json

import numpy as np
import polars as pl

from perf_pred.data.micro_adapter import build_micro_npz, build_probe_npz
from perf_pred.data.channels import REQUIRED_EVENTS


def test_build_micro_npz_per_config(tmp_path):
    proc = tmp_path / "processed" / "magi_desktop"
    proc.mkdir(parents=True)
    t0 = 1_000_000_000
    rows = []
    for group, evs in [
        ("base", REQUIRED_EVENTS[:4]),
        ("cache", REQUIRED_EVENTS[4:6]),
        ("tlb", REQUIRED_EVENTS[6:]),
    ]:
        for ev in evs:
            for j in range(200):
                rows.append(
                    {
                        "machine": "magi_desktop",
                        "spec_config": "micro_o2_native",
                        "benchmark": "chase_cfg000_r",
                        "size": "micro",
                        "run_id": f"b_micro_{group}_r01",
                        "event_group": group,
                        "timestamp_mono_ns": t0 + j * 100_000_000,
                        "event": ev,
                        "value": 1000,
                        "unit": "",
                        "enabled_ns": 100_000_000,
                        "running_ns": 100_000_000,
                        "enabled_pct": 100.0,
                    }
                )
    pl.DataFrame(rows).write_parquet(proc / "chase_cfg000_r.parquet")
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "idx": 0,
                        "family": "chase_r",
                        "knobs": [3, 0, 0],
                        "loops": 100,
                        "gate": "valid",
                    }
                ]
            }
        )
    )
    out = tmp_path / "npz"
    res = build_micro_npz(tmp_path / "processed", report, out, bins=(32, 64, 128, 1024))
    assert res["configs"] == 1
    z = np.load(out / "magi_desktop" / "chase_cfg000.npz", allow_pickle=True)
    assert z["rates"].shape == (6, 32)
    assert z["rates64"].shape == (6, 64)
    assert z["rates1024"].shape == (6, 1024)
    meta = json.loads(str(z["meta"]))
    assert meta["knobs"] == [3, 0, 0]


def test_build_probe_npz_and_library(tmp_path):
    proc = tmp_path / "processed" / "magi_desktop"
    proc.mkdir(parents=True)
    t0 = 1_000_000_000
    rows = []
    for group, evs in [
        ("base", REQUIRED_EVENTS[:4]),
        ("cache", REQUIRED_EVENTS[4:6]),
        ("tlb", REQUIRED_EVENTS[6:]),
    ]:
        for ev in evs:
            for j in range(200):
                rows.append(
                    {
                        "machine": "magi_desktop",
                        "spec_config": "stress_probe",
                        "benchmark": "probe_chase_l1_r",
                        "size": "micro",
                        "run_id": f"b_micro_{group}_r01",
                        "event_group": group,
                        "timestamp_mono_ns": t0 + j * 100_000_000,
                        "event": ev,
                        "value": 1000,
                        "unit": "",
                        "enabled_ns": 100_000_000,
                        "running_ns": 100_000_000,
                        "enabled_pct": 100.0,
                    }
                )
    pl.DataFrame(rows).write_parquet(proc / "probe_chase_l1_r_micro.parquet")
    raw = (
        tmp_path
        / "raw"
        / "magi_desktop"
        / "stress_probe"
        / "probe_chase_l1_r"
        / "micro"
        / "run"
    )
    raw.mkdir(parents=True)
    (raw / "probe.json").write_text(
        json.dumps(
            {
                "fn": 0,
                "name": "chase",
                "params": [1, 0, 0],
                "units": 10,
                "iters": 655360,
                "ms": 10,
                "init_ms": 0,
            }
        )
    )
    out = tmp_path / "npz"
    lib = tmp_path / "library.json"
    res = build_probe_npz(
        tmp_path / "processed",
        out,
        "magi_desktop",
        bins=(32, 128),
        raw_dir=tmp_path / "raw",
        library_path=lib,
    )
    assert res["configs"] == 1
    assert res["missing_probe_json"] == []
    z = np.load(out / "magi_desktop" / "probe_chase_l1.npz", allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    assert meta["kind"] == "probe"
    assert meta["function"] == "chase"
    assert meta["units"] == 10
    document = json.loads(lib.read_text())
    assert document["n"] == 1
    assert document["probes"][0]["bench"] == "probe_chase_l1_r"
    assert document["functions"] == ["chase"]


def test_probe_with_a_missing_event_group_is_skipped(tmp_path):
    proc = tmp_path / "processed" / "magi_desktop"
    proc.mkdir(parents=True)
    t0 = 1_000_000_000
    rows = []
    for group, evs in [
        ("cache", REQUIRED_EVENTS[4:6]),
        ("tlb", REQUIRED_EVENTS[6:]),
    ]:
        for ev in evs:
            for j in range(20):
                rows.append(
                    {
                        "machine": "magi_desktop",
                        "spec_config": "stress_probe",
                        "benchmark": "probe_chase_llc_r",
                        "size": "micro",
                        "run_id": f"b_micro_{group}_r01",
                        "event_group": group,
                        "timestamp_mono_ns": t0 + j * 100_000_000,
                        "event": ev,
                        "value": 1000,
                        "unit": "",
                        "enabled_ns": 100_000_000,
                        "running_ns": 100_000_000,
                        "enabled_pct": 100.0,
                    }
                )
    pl.DataFrame(rows).write_parquet(proc / "probe_chase_llc_r_micro.parquet")
    out = tmp_path / "npz"
    lib = tmp_path / "library.json"
    res = build_probe_npz(
        tmp_path / "processed",
        out,
        "magi_desktop",
        bins=(32, 128),
        library_path=lib,
    )
    assert res["configs"] == 0
    assert res["skipped_incomplete"] == [
        {
            "bench": "probe_chase_llc_r",
            "missing_channels": REQUIRED_EVENTS[:4],
        }
    ]
    assert not (out / "magi_desktop" / "probe_chase_llc.npz").exists()
    assert not lib.exists()
