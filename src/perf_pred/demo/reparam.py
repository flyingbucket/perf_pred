"""Progress-axis reparameterization: C x T_i -> C x T.

See plans/2.minmal_demo.md Task 2 and section 1 for symbol definitions.
Only monotone cumulative curves are interpolated, never rates. Null counts
are bridged by the cumulative curve; coverage records the bridged fraction.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.demo.prep import CHANNELS, build_manifest, norm_event


@dataclass
class ProgressSeries:
    rates: np.ndarray  # (C, T) events per second, per copy
    durations: np.ndarray  # (T,) wall seconds per bin
    i_total: float  # total per-copy instructions of the run
    coverage: np.ndarray  # (C, T) fraction of bin wall time not bridged
    meta: dict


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
        df.with_columns(pl.col("event").map_elements(norm_event, return_dtype=pl.String).alias("ev"))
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
        gaps.append(((tp[i] + dt0 - t[0] + dt0) / span, (tp[i + 1] - t[0] + dt0) / span))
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


def to_progress(df: pl.DataFrame, channels: list[str], T: int) -> ProgressSeries:
    pts = {c: _channel_points(df, c) for c in channels}
    it, iv, _, _, span_s = pts["instructions:u"]
    i_total = float(iv[-1])
    edges = np.arange(T + 1) / T * i_total
    tk = _edge_times(it, iv, edges)  # progress-fraction of the instructions run
    d = np.diff(tk) * span_s  # wall seconds per progress bin
    rates = np.empty((len(channels), T))
    coverage = np.empty((len(channels), T))
    for ci, c in enumerate(channels):
        tc, vc, gaps, _, _ = pts[c]
        v_at = np.interp(tk, tc, vc)
        rates[ci] = (v_at[1:] - v_at[:-1]) / d
        overlap = np.zeros(T)
        for gs, ge in gaps:
            overlap += np.clip(np.minimum(ge, tk[1:]) - np.maximum(gs, tk[:-1]), 0, None) * span_s
        coverage[ci] = 1.0 - overlap / d
    meta = {
        "wall_total": float(span_s),
        "T": T,
        "channels": list(channels),
        "machine": df["machine"][0] if "machine" in df.columns else None,
    }
    return ProgressSeries(rates=rates, durations=d, i_total=i_total, coverage=coverage, meta=meta)


def _sample_df(processed_dir: Path, machine: str, benchmark: str, size: str, run_ids: dict) -> pl.DataFrame:
    df = pl.read_parquet(processed_dir / machine / f"{benchmark}_{size}.parquet")
    return df.filter(pl.col("run_id").is_in(list(run_ids.values())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--T", type=int, default=128)
    args = ap.parse_args()
    manifest = build_manifest(args.processed)
    args.out.mkdir(parents=True, exist_ok=True)
    worst = 1.0
    n = 0
    for p in manifest.pairs:
        if p["dropped_reason"]:
            continue
        src = to_progress(_sample_df(args.processed, "magi_desktop", p["benchmark"], p["size"], p["src_run_ids"]), CHANNELS, args.T)
        dst = to_progress(_sample_df(args.processed, "magi_tp", p["benchmark"], p["size"], p["dst_run_ids"]), CHANNELS, args.T)
        np.savez(
            args.out / f"{p['benchmark']}_{p['size']}.npz",
            src_rates=src.rates,
            src_dur=src.durations,
            src_cov=src.coverage,
            dst_rates=dst.rates,
            dst_dur=dst.durations,
            dst_cov=dst.coverage,
            meta=json.dumps({"pair": p, "src": src.meta, "dst": dst.meta}),
        )
        worst = min(worst, float(src.coverage.min()), float(dst.coverage.min()))
        n += 1
    print(f"wrote {n} pairs to {args.out}; min coverage = {worst:.4f}")


if __name__ == "__main__":
    main()
