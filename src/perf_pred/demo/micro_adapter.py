"""Adapter: perf_data processed micro parquet -> perf_pred progress-series npz.

perf_data owns collection and processing; perf_pred owns only this read-side
adapter plus the model. One benchmark name per knob config
(<family>_cfgNNN_r) keeps every variant distinct in processed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.demo.prep import CHANNELS
from perf_pred.demo.reparam import to_progress

_CFG_RE = re.compile(r"^(?P<family>.+)_cfg(?P<idx>\d+)_r$")


def build_micro_npz(
    processed_dir: Path,
    report_path: Path,
    out_dir: Path,
    machine: str = "magi_desktop",
    T_m: int = 32,
) -> dict:
    report = json.loads(report_path.read_text())
    by_idx = {r["idx"]: r for r in report["results"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted((processed_dir / machine).glob("*_cfg*_r.parquet")):
        m = _CFG_RE.match(f.stem)
        if not m:
            continue
        idx = int(m.group("idx"))
        df = pl.read_parquet(f)
        ps = to_progress(df, CHANNELS, T_m)
        rec = by_idx.get(idx, {})
        np.savez(
            out_dir / f"{m.group('family')}_cfg{idx:03d}.npz",
            rates=ps.rates,
            durations=ps.durations,
            coverage=ps.coverage,
            meta=json.dumps(
                {
                    "family": m.group("family"),
                    "idx": idx,
                    "knobs": rec.get("knobs"),
                    "loops": rec.get("loops"),
                    "machine": machine,
                    "gate": rec.get("gate"),
                }
            ),
        )
        n += 1
    return {"configs": n, "out": str(out_dir)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--machine", default="magi_desktop")
    ap.add_argument("--T", type=int, default=32)
    args = ap.parse_args()
    print(json.dumps(build_micro_npz(args.processed, args.report, args.out, args.machine, args.T)))


if __name__ == "__main__":
    main()
