"""Task 2 tests: per-instruction progress-axis reparameterization."""

import numpy as np
import polars as pl

from perf_pred.data.channels import AXIS_CHANNEL, CHANNELS, REQUIRED_EVENTS
from perf_pred.data.prep import norm_event
from perf_pred.data.reparam import to_progress

T = 128
DT_NS = 100_000_000
# Multiplier of the instruction stream for each translated channel.
MULT = {c: float(i + 2) for i, c in enumerate(CHANNELS)}


def synthetic_df(seed: int = 1, plateau: bool = False, n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for ci, ev in enumerate(REQUIRED_EVENTS):
        for j in range(n):
            if ev == AXIS_CHANNEL:
                inst = 1e9
                if plateau and 800 <= j < 1000:
                    inst = 0.0
                value = inst
            else:
                value = MULT[ev] * 1e9 * rng.uniform(0.999, 1.001)
            t = 1_000_000_000 + j * DT_NS
            rows.append(
                {
                    "machine": "m",
                    "spec_config": "c",
                    "benchmark": "b",
                    "size": "ref",
                    "run_id": f"batch_rate_single_ref_g{ci}_r01",
                    "event_group": f"g{ci}",
                    "timestamp_mono_ns": t,
                    "event": ev,
                    "value": int(round(value * DT_NS / 1e9)),
                    "unit": "",
                    "enabled_ns": DT_NS,
                    "running_ns": DT_NS,
                    "enabled_pct": 100.0,
                }
            )
    return pl.DataFrame(rows)


def total_counts(df: pl.DataFrame) -> np.ndarray:
    d = df.with_columns(
        pl.col("event").map_elements(norm_event, return_dtype=pl.String).alias("ev")
    )
    g = d.group_by("ev").agg(pl.col("value").sum().alias("s"))
    m = dict(zip(g["ev"], g["s"]))
    return np.array([m[c] for c in CHANNELS], dtype=float)


def test_rates_are_per_instruction():
    """A channel at k events per instruction has rate k in every bin, regardless
    of wall clock: the shape test that per-second rates could never pass."""
    ps = to_progress(synthetic_df(), CHANNELS, T)
    for ci, c in enumerate(CHANNELS):
        assert np.allclose(ps.rates[ci], MULT[c], rtol=1e-3), c


def test_count_conservation():
    df = synthetic_df()
    ps = to_progress(df, CHANNELS, T=T)
    per_bin = ps.i_total / T
    assert np.allclose(ps.rates.sum(axis=1) * per_bin, total_counts(df), rtol=1e-9)


def test_shape():
    ps = to_progress(synthetic_df(), CHANNELS, T=T)
    assert ps.rates.shape == (len(CHANNELS), 128)
    assert not hasattr(ps, "durations")


def test_instruction_plateau_keeps_axis():
    """A stalled instruction window must not poison the axis or the rates."""
    ps = to_progress(synthetic_df(plateau=True), CHANNELS, T=T)
    assert np.isfinite(ps.rates).all()
    assert ps.i_total > 0


def test_instructions_not_a_channel():
    ps = to_progress(synthetic_df(), CHANNELS, T=T)
    assert "instructions:u" not in CHANNELS
    assert ps.rates.shape[0] == len(CHANNELS)


def test_two_machines_same_shape():
    a = to_progress(synthetic_df(seed=1), CHANNELS, T=T)
    b = to_progress(synthetic_df(seed=2), CHANNELS, T=T)
    assert a.rates.shape == b.rates.shape
