"""Task 2 tests: progress-axis reparameterization."""

import numpy as np
import polars as pl

from perf_pred.data.prep import CHANNELS, norm_event
from perf_pred.data.reparam import to_progress

T = 128
DT_NS = 100_000_000


def synthetic_df(seed: int = 1, plateau: bool = False, n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for ci, ev in enumerate(CHANNELS):
        a = 1e6 * (ci + 1) * rng.uniform(0.8, 1.2)
        b = a * rng.uniform(0.3, 3.0)
        for j in range(n):
            rate = a if j < n // 2 else b
            if ev == "instructions:u":
                rate = 1e9
                if plateau and 800 <= j < 1000:
                    rate = 0.0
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
                    "value": int(round(rate * DT_NS / 1e9)),
                    "unit": "",
                    "enabled_ns": DT_NS,
                    "running_ns": DT_NS,
                    "enabled_pct": 100.0,
                }
            )
    return pl.DataFrame(rows)


def synthetic_df_with_instruction_plateau() -> pl.DataFrame:
    return synthetic_df(seed=1, plateau=True)


def total_counts(df: pl.DataFrame) -> np.ndarray:
    d = df.with_columns(
        pl.col("event").map_elements(norm_event, return_dtype=pl.String).alias("ev")
    )
    g = d.group_by("ev").agg(pl.col("value").sum().alias("s"))
    m = dict(zip(g["ev"], g["s"]))
    return np.array([m[c] for c in CHANNELS], dtype=float)


def wall_duration(df: pl.DataFrame) -> float:
    # first sample ends one interval after the (unobserved) run start
    return (df["timestamp_mono_ns"].max() - df["timestamp_mono_ns"].min() + DT_NS) / 1e9


def test_single_sample_channel_uses_seconds_not_nanoseconds():
    """A lone sample has no dt; the fallback must be 0.1 s, not 1e8 s."""
    df = synthetic_df(n=200).filter(
        (pl.col("event") != "dtlb-load-misses:u")
        | (pl.col("timestamp_mono_ns") == pl.col("timestamp_mono_ns").min())
    )
    ps = to_progress(df, CHANNELS, T)
    assert np.isfinite(ps.durations).all()
    assert ps.durations.max() < 10.0


def test_count_conservation():
    df = synthetic_df()
    ps = to_progress(df, CHANNELS, T=T)
    assert np.allclose(
        (ps.rates * ps.durations).sum(axis=1), total_counts(df), rtol=1e-9
    )


def test_shape_and_positive_durations():
    ps = to_progress(synthetic_df(), CHANNELS, T=T)
    assert ps.rates.shape == (7, 128) and ps.durations.shape == (128,)
    assert (ps.durations > 0).all()


def test_plateau_spread_keeps_total_time():
    df = synthetic_df_with_instruction_plateau()
    ps = to_progress(df, CHANNELS, T=T)
    assert abs(ps.durations.sum() - wall_duration(df)) < 1e-6
    assert (ps.durations > 0).all()


def test_instructions_bin_counts_constant():
    ps = to_progress(synthetic_df(), CHANNELS, T=T)
    ic = ps.rates[CHANNELS.index("instructions:u")] * ps.durations
    assert np.allclose(ic, ps.i_total / 128, rtol=1e-9)


def test_two_machines_same_shape():
    a = to_progress(synthetic_df(seed=1), CHANNELS, T=T)
    b = to_progress(synthetic_df(seed=2), CHANNELS, T=T)
    assert a.rates.shape == b.rates.shape
