"""Plan 3 tests: micro benchmark collection harness."""

import numpy as np
import polars as pl

from perf_pred.data.micros import duration_status, load_micro_series, parse_perf_csv
from perf_pred.data.prep import CHANNELS


def test_parse_perf_csv_counts_and_timestamps(tmp_path):
    p = tmp_path / "base.perf.csv"
    p.write_text(
        "# started on ...\n"
        "0.100000000,1000,,cycles,100000000,100.00,,\n"
        "0.100000000,50,,instructions,100000000,100.00,,\n"
        "0.200000000,2000,,cycles,100000000,100.00,,\n"
        "0.200000000,60,,instructions,100000000,100.00,,\n"
    )
    df = parse_perf_csv(p, run_id="micro_x_base", group="base")
    assert df.height == 4
    assert df.filter(pl.col("event") == "cycles")["value"].sum() == 3000
    t = df.filter(pl.col("event") == "cycles").sort("timestamp_mono_ns")[
        "timestamp_mono_ns"
    ]
    assert t[1] - t[0] == 100_000_000
    assert (df["enabled_ns"] == df["running_ns"]).all()
    assert df["machine"][0] == "magi_desktop"


def test_duration_status():
    assert duration_status(2.0) == "invalid"
    assert duration_status(90.0) == "invalid"
    assert duration_status(20.0) == "valid"


def test_load_micro_series_shape(tmp_path):
    t0 = 1_000_000_000
    for gi, group in enumerate(["base", "cache", "tlb"]):
        rows = []
        evs = (
            CHANNELS[:4]
            if group == "base"
            else (
                ["l1-dcache-loads:u", "l1-dcache-load-misses:u"]
                if group == "cache"
                else ["dtlb-load-misses:u"]
            )
        )
        for ev in evs:
            for j in range(200):
                rows.append(
                    {
                        "machine": "magi_desktop",
                        "spec_config": "micro",
                        "benchmark": "b",
                        "size": "ref",
                        "run_id": f"micro_x_{group}",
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
        pl.DataFrame(rows).write_parquet(tmp_path / f"{group}.parquet")
    ps = load_micro_series(tmp_path, T_m=32)
    assert ps.rates.shape == (7, 32)
    assert (ps.durations > 0).all()
