"""Progress-axis reparameterization: parquet rows -> ``ProgressSeries``.

Input: a polars DataFrame with perf sample rows (one run, all event groups).
Output: ``schemas.ProgressSeries`` on an equal-instruction progress axis.

Only monotone cumulative curves are interpolated, never rates.  Null counts are
bridged by the cumulative curve; ``coverage`` records the bridged fraction.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from perf_pred.data.channels import AXIS_CHANNEL
from perf_pred.data.events import norm_event
from perf_pred.data.schemas import ProgressSeries


def _channel_points(df: pl.DataFrame, ev: str):
    """Return (normalized time, cumulative counts, gap intervals in that time,
    median dt, wall span in seconds).

    Each event group is a separate perf run, so its monotonic clock starts at a
    different absolute time (groups are even run back to back). Absolute
    timestamps therefore cannot be compared across groups. Normalize each run
    to its own wall span, keeping 0 at the unobserved start (first sample minus
    one interval) and 1 at the last sample.
    """
    d = (
        df.with_columns(
            pl.col("event").map_elements(norm_event, return_dtype=pl.String).alias("ev")
        )
        .filter((pl.col("ev") == ev) & (pl.col("enabled_ns") > 0))
        .sort("timestamp_mono_ns")
    )
    t = d["timestamp_mono_ns"].to_numpy().astype(float) / 1e9
    en = d["enabled_ns"].to_numpy().astype(float) / 1e9
    v = d["value"].to_numpy()
    dt = np.diff(t)
    # t is already in seconds; a lone sample has no interval, so fall back to
    # the 100 ms sampling period (1e8 ns), not 1e8 seconds.
    dt0 = np.median(dt) if dt.size else 0.1
    span = float(t[-1] - t[0]) + dt0 if t.size > 1 else float(dt0)
    dt_full = np.concatenate([[dt0], dt])
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(np.isnan(v.astype(float)), np.nan, v.astype(float) * dt_full / en)
    keep = ~np.isnan(u)
    tp, up = t[keep], u[keep]
    v_pts = np.concatenate([[0.0], np.cumsum(up)])
    t_pts = np.concatenate([[0.0], (tp - t[0] + dt0) / span])
    gaps = []
    td = np.diff(tp)
    for i in np.where(td > 1.5 * dt0)[0]:
        # unobserved wall starts one median interval after the last kept point
        gaps.append(
            ((tp[i] + dt0 - t[0] + dt0) / span, (tp[i + 1] - t[0] + dt0) / span)
        )
    return t_pts, v_pts, gaps, dt0 / span, span


def _edge_times(t_pts: np.ndarray, v_pts: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Invert the monotone cumulative curve at progress edges; spread plateaus."""
    vals, first = np.unique(v_pts, return_index=True)
    raw = np.interp(edges, vals, t_pts[first])
    out = raw.copy()
    i = 0
    n = len(out)
    while i < n:
        j = i
        while j + 1 < n and out[j + 1] == out[i]:
            j += 1
        if j > i:
            nxt = out[j + 1] if j + 1 < n else t_pts[-1]
            if nxt > out[i]:
                m = j - i + 1
                out[i : j + 1] = np.linspace(out[i], nxt, m + 1)[:m]
        i = j + 1
    return out


def progress_from_parquet(
    df: pl.DataFrame, channels: list[str], T: int
) -> ProgressSeries:
    """Convert perf rows for one run into a per-instruction ``ProgressSeries``.

    Bins are equal-instruction, so counts per bin divided by ``i_total / T``
    give events per retired instruction directly.  No wall time is used.
    """
    pts = {c: _channel_points(df, c) for c in channels}
    pts[AXIS_CHANNEL] = _channel_points(df, AXIS_CHANNEL)
    it, iv, _, _, _ = pts[AXIS_CHANNEL]
    i_total = float(iv[-1])
    if i_total <= 0:
        raise ValueError("run retired no instructions: cannot build a progress axis")
    edges = np.arange(T + 1) / T * i_total
    tk = _edge_times(it, iv, edges)  # progress-fraction of the instructions run
    bin_width = 1.0 / T
    per_bin_instructions = i_total / T
    rates = np.empty((len(channels), T))
    coverage = np.empty((len(channels), T))
    for ci, c in enumerate(channels):
        tc, vc, gaps, _, _ = pts[c]
        v_at = np.interp(tk, tc, vc)
        # Equal instructions per bin: the denominator is constant, so the
        # source's magnitude scale survives and no wall time is involved.
        rates[ci] = (v_at[1:] - v_at[:-1]) / per_bin_instructions
        overlap = np.zeros(T)
        for gs, ge in gaps:
            overlap += np.clip(np.minimum(ge, tk[1:]) - np.maximum(gs, tk[:-1]), 0, None)
        coverage[ci] = 1.0 - overlap / bin_width
    meta = {
        "T": T,
        "channels": list(channels),
        "machine": df["machine"][0] if "machine" in df.columns else None,
    }
    return ProgressSeries(
        rates=rates, i_total=i_total, coverage=coverage, meta=meta
    )


# Historical name used by tests and plan 2/3 entry points.
to_progress = progress_from_parquet
