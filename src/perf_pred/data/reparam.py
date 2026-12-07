"""Compatibility wrapper for the plan 2/3 name ``reparam``.

New code should import from ``perf_pred.data.progress`` (transformation) and
``perf_pred.data.schemas`` (the ``ProgressSeries`` type).  The CLI is kept here
so existing commands and tests continue to work.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from perf_pred.data.channels import CHANNELS
from perf_pred.data.prep import build_manifest
from perf_pred.data.progress import (
    _channel_points,
    _edge_times,
    progress_from_parquet,
    to_progress,
)
from perf_pred.data.schemas import ProgressSeries

__all__ = [
    "ProgressSeries",
    "to_progress",
    "progress_from_parquet",
    "_channel_points",
    "_edge_times",
    "main",
]


def _sample_df(
    processed_dir: Path, machine: str, benchmark: str, size: str, run_ids: dict
) -> "object":
    import polars as pl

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
        src = progress_from_parquet(
            _sample_df(
                args.processed,
                "magi_desktop",
                p["benchmark"],
                p["size"],
                p["src_run_ids"],
            ),
            CHANNELS,
            args.T,
        )
        dst = progress_from_parquet(
            _sample_df(
                args.processed, "magi_tp", p["benchmark"], p["size"], p["dst_run_ids"]
            ),
            CHANNELS,
            args.T,
        )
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
