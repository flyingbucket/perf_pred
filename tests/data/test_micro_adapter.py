"""Adapter tests: perf_data processed micro parquet -> npz progress series."""

import json

import numpy as np
import polars as pl

from perf_pred.data.micro_adapter import build_micro_npz
from perf_pred.data.prep import CHANNELS


def test_build_micro_npz_per_config(tmp_path):
    proc = tmp_path / "processed" / "magi_desktop"
    proc.mkdir(parents=True)
    t0 = 1_000_000_000
    rows = []
    for group, evs in [
        ("base", CHANNELS[:4]),
        ("cache", CHANNELS[4:6]),
        ("tlb", CHANNELS[6:]),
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
    res = build_micro_npz(
        tmp_path / "processed", report, out, bins=(32, 64, 128, 1024)
    )
    assert res["configs"] == 1
    z = np.load(out / "magi_desktop" / "chase_cfg000.npz", allow_pickle=True)
    assert z["rates"].shape == (7, 32)
    assert z["rates64"].shape == (7, 64)
    assert z["rates1024"].shape == (7, 1024)
    meta = json.loads(str(z["meta"]))
    assert meta["knobs"] == [3, 0, 0]
