"""Adapter: perf_data processed parquet -> perf_pred progress-series npz.

Stage::

    processed/<machine>/*_cfg*_r*_micro.parquet -> npz_io.write_progress
    raw/<machine>/hybrid_microbench/**/composition.json -> hybrid JSON copy

Two corpora share the same schema:

* pure-axis micro grid  ``micro_o2_native``  -> ``<family>_cfgNNN_r_micro``
* hybrid microbench     ``hybrid_microbench`` -> ``hybrid_cfgNNN_r_micro``

perf_data owns collection and processing; perf_pred owns only this read-side
adapter plus the model.  One npz per machine/benchmark stores the (7, 32)
progress series and a JSON meta blob.  Hybrid npz also stores the segment
composition measured at collection time (ground-truth mixture label).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.layout import DEFAULT_LAYOUT
from perf_pred.data.npz_io import write_progress
from perf_pred.data.progress import progress_from_parquet

_CFG_RE = re.compile(r"^(?P<family>.+)_cfg(?P<idx>\d+)_r(?:_(?P<size>[a-z]+))?$")


def _iter_cfg_files(machine_dir: Path, hybrid: bool):
    """Yield (bench, idx, path) for one machine, newest naming scheme or test."""
    for f in sorted(machine_dir.glob("*_cfg*_r*.parquet")):
        m = _CFG_RE.match(f.stem)
        if not m:
            continue
        is_hybrid = m.group("family") == "hybrid"
        if is_hybrid != hybrid:
            continue
        yield f.stem, int(m.group("idx")), f


def _knobs_from_raw(raw_dir: Path, machine: str, bench: str, config: str) -> dict:
    """Recover loops/knobs from meta.command.argv when the report lacks them."""
    base = raw_dir / machine / config / bench / "micro"
    for rd in sorted(base.glob("*")) if base.exists() else []:
        mp = rd / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        cmds = meta.get("command", {}).get("commands") or []
        if cmds:
            argv = cmds[0]["argv"]
            return {"loops": int(argv[1]), "knobs": [int(x) for x in argv[3:6]]}
    return {}


def _write_npz(out_dir: Path, name: str, ps32, ps128, meta: dict) -> None:
    """Store the 32-bin series for the micro encoder and the 128-bin series for
    translation pairs (plan 2 keeps the progress axis at T=128)."""
    write_progress(out_dir / f"{name}.npz", ps32, ps128, meta)


def build_micro_npz(
    processed_dir: Path,
    report_path: Path,
    out_dir: Path,
    machine: str = "magi_desktop",
    T_m: int = 32,
    raw_dir: Path | None = None,
) -> dict:
    """Pure-axis grid -> npz/<machine>/<family>_cfgNNN.npz."""
    report = (
        json.loads(report_path.read_text()) if report_path.exists() else {"results": []}
    )
    by_idx = {r["idx"]: r for r in report["results"]}
    target = out_dir / machine
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for bench, idx, f in _iter_cfg_files(processed_dir / machine, hybrid=False):
        m = _CFG_RE.match(bench)
        assert m is not None
        df = pl.read_parquet(f)
        ps = progress_from_parquet(df, CHANNELS, T_m)
        ps128 = progress_from_parquet(df, CHANNELS, 128)
        rec = by_idx.get(idx, {})
        if raw_dir is not None and not rec.get("knobs"):
            rec = {**_knobs_from_raw(raw_dir, machine, bench, "micro_o2_native"), **rec}
        _write_npz(
            target,
            f"{m.group('family')}_cfg{idx:03d}",
            ps,
            ps128,
            {
                "family": m.group("family"),
                "idx": idx,
                "knobs": rec.get("knobs"),
                "loops": rec.get("loops"),
                "machine": machine,
                "kind": "pure",
                "gate": rec.get("gate"),
            },
        )
        n += 1
    return {"configs": n, "out": str(target)}


def _composition_shares(doc: dict) -> dict:
    """Segment time shares by stress function (ms / total measured ms)."""
    segs = doc.get("segments", [])
    total = float(doc.get("total_ms") or sum(float(s.get("ms", 0)) for s in segs))
    shares: dict[str, float] = {}
    for s in segs:
        shares[s["name"]] = shares.get(s["name"], 0.0) + float(s.get("ms", 0)) / max(
            total, 1.0
        )
    return {k: v for k, v in shares.items() if v > 0}


def build_hybrid_npz(
    processed_dir: Path,
    composition_dir: Path,
    out_dir: Path,
    machine: str = "magi_desktop",
    T_m: int = 32,
) -> dict:
    """Hybrid runs -> npz/<machine>/hybrid_cfgNNN.npz including composition."""
    target = out_dir / machine
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    missing = []
    for bench, idx, f in _iter_cfg_files(processed_dir / machine, hybrid=True):
        df = pl.read_parquet(f)
        ps = progress_from_parquet(df, CHANNELS, T_m)
        ps128 = progress_from_parquet(df, CHANNELS, 128)
        comp_path = composition_dir / machine / f"hybrid_cfg{idx:03d}_r.json"
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else None
        if comp is None:
            missing.append(bench)
        _write_npz(
            target,
            f"hybrid_cfg{idx:03d}",
            ps,
            ps128,
            {
                "family": "hybrid",
                "idx": idx,
                "machine": machine,
                "kind": "hybrid",
                "composition": comp,
                "shares": _composition_shares(comp) if comp else None,
            },
        )
        n += 1
    return {"configs": n, "out": str(target), "missing_composition": missing}


def extract_compositions(raw_root: Path, out_root: Path, machine: str) -> dict:
    """Copy one composition.json per hybrid bench out of the raw tree.

    All event-group runs of a bench execute the same seed; prefer the base
    group so the stored segment timings come from the same run type on both
    machines."""
    src = raw_root / machine / "hybrid_microbench"
    target = out_root / machine
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for bench_dir in sorted(src.glob("hybrid_cfg*_r")):
        runs = sorted((bench_dir / "micro").glob("*/composition.json"))
        if not runs:
            continue
        base = [r for r in runs if "_base_" in str(r)]
        shutil.copy(base[0] if base else runs[0], target / f"{bench_dir.name}.json")
        n += 1
    return {"machine": machine, "compositions": n, "out": str(target)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("pure", "hybrid", "compositions"))
    ap.add_argument("--processed", type=Path, default=DEFAULT_LAYOUT.processed)
    ap.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_LAYOUT.demo / "micro_report_magi_desktop.json",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_LAYOUT.npz)
    ap.add_argument(
        "--composition-dir", type=Path, default=DEFAULT_LAYOUT.hybrid_composition
    )
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_LAYOUT.raw)
    ap.add_argument("--machine", type=str, default="magi_desktop")
    ap.add_argument("--T", type=int, default=32)
    args = ap.parse_args()
    if args.command == "pure":
        report = args.report.with_name(
            args.report.name.replace("magi_desktop", args.machine)
        )
        res = build_micro_npz(
            args.processed, report, args.out, args.machine, args.T, args.raw_root
        )
    elif args.command == "hybrid":
        res = build_hybrid_npz(
            args.processed, args.composition_dir, args.out, args.machine, args.T
        )
    else:
        res = extract_compositions(args.raw_root, args.composition_dir, args.machine)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
