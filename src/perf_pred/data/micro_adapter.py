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

from perf_pred.data.channels import CHANNELS, REQUIRED_EVENTS
from perf_pred.data.events import norm_event
from perf_pred.data.layout import DEFAULT_LAYOUT
from perf_pred.data.npz_io import write_progress
from perf_pred.data.progress import progress_from_parquet
from perf_pred.data.schemas import ProgressSeries

_CFG_RE = re.compile(r"^(?P<family>.+)_cfg(?P<idx>\d+)_r(?:_(?P<size>[a-z]+))?$")
_PROBE_RE = re.compile(r"^probe_(?P<name>.+)_r_micro$")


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


def _write_npz(
    out_dir: Path, name: str, series: dict[int, ProgressSeries], meta: dict
) -> None:
    """Store one progress series per requested bin width."""
    write_progress(out_dir / f"{name}.npz", series, meta)


def build_micro_npz(
    processed_dir: Path,
    report_path: Path,
    out_dir: Path,
    machine: str = "magi_desktop",
    bins: tuple[int, ...] = (32, 128),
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
        series = {t: progress_from_parquet(df, CHANNELS, t) for t in bins}
        rec = by_idx.get(idx, {})
        if raw_dir is not None and not rec.get("knobs"):
            rec = {**_knobs_from_raw(raw_dir, machine, bench, "micro_o2_native"), **rec}
        _write_npz(
            target,
            f"{m.group('family')}_cfg{idx:03d}",
            series,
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
    bins: tuple[int, ...] = (32, 128),
) -> dict:
    """Hybrid runs -> npz/<machine>/hybrid_cfgNNN.npz including composition."""
    target = out_dir / machine
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    missing = []
    for bench, idx, f in _iter_cfg_files(processed_dir / machine, hybrid=True):
        df = pl.read_parquet(f)
        series = {t: progress_from_parquet(df, CHANNELS, t) for t in bins}
        comp_path = composition_dir / machine / f"hybrid_cfg{idx:03d}_r.json"
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else None
        if comp is None:
            missing.append(bench)
        _write_npz(
            target,
            f"hybrid_cfg{idx:03d}",
            series,
            {
                "family": "hybrid",
                "idx": idx,
                "machine": machine,
                "kind": "hybrid",
                "composition": comp,
                "shares": _composition_shares(comp) if comp else None,
                "i_total": (series.get(32) or next(iter(series.values()))).i_total,
            },
        )
        n += 1
    return {"configs": n, "out": str(target), "missing_composition": missing}


def _probe_doc_from_raw(raw_dir: Path, machine: str, bench: str) -> dict:
    """Read the probe label stored next to the raw run (any event group)."""
    base = raw_dir / machine / "stress_probe" / bench / "micro"
    for rd in sorted(base.glob("*")) if base.exists() else []:
        p = rd / "probe.json"
        if p.exists():
            return json.loads(p.read_text())
    return {}


def _incomplete_channels(df: pl.DataFrame) -> list[str]:
    """Channels with no enabled samples; a probe series needs all of them."""
    seen = {
        norm_event(ev)
        for ev, enabled in zip(df["event"], df["enabled_ns"])
        if enabled and enabled > 0
    }
    return [c for c in REQUIRED_EVENTS if c not in seen]


def build_probe_npz(
    processed_dir: Path,
    out_dir: Path,
    machine: str = "magi_desktop",
    bins: tuple[int, ...] = (32, 128),
    raw_dir: Path | None = None,
    library_path: Path | None = None,
) -> dict:
    """Single-kernel probe runs -> npz plus the probe-library document.

    The collected probes *are* the library: every probe the collector ran has
    exactly one npz and one library entry, so no probe index can drift from
    what was measured.  A probe whose event groups did not all survive
    collection is reported in ``skipped_incomplete`` and left out of the
    library, because a probe series has to span all channels.
    """
    target = out_dir / machine
    target.mkdir(parents=True, exist_ok=True)
    probes: list[dict] = []
    n = 0
    missing: list[str] = []
    incomplete: list[dict] = []
    for f in sorted((processed_dir / machine).glob("probe_*_r_micro.parquet")):
        m = _PROBE_RE.match(f.stem)
        if not m:
            continue
        name = m.group("name")
        bench = f"probe_{name}_r"
        df = pl.read_parquet(f)
        missing_channels = _incomplete_channels(df)
        if missing_channels:
            incomplete.append({"bench": bench, "missing_channels": missing_channels})
            continue
        series = {t: progress_from_parquet(df, CHANNELS, t) for t in bins}
        doc = _probe_doc_from_raw(raw_dir, machine, bench) if raw_dir else {}
        if not doc:
            missing.append(bench)
        ps = series.get(32) or next(iter(series.values()))
        _write_npz(
            target,
            f"probe_{name}",
            series,
            {
                "family": f"probe_{name}",
                "name": name,
                "bench": bench,
                "machine": machine,
                "kind": "probe",
                "function": doc.get("name"),
                "params": doc.get("params"),
                "units": doc.get("units"),
                "iters": doc.get("iters"),
                "i_total": ps.i_total,
                "wall_total": ps.meta.get("wall_total"),
            },
        )
        probes.append(
            {
                "name": name,
                "bench": bench,
                "function": doc.get("name", "unknown"),
            }
        )
        n += 1
    probes.sort(key=lambda p: p["name"])
    library = {
        "version": 1,
        "probes": probes,
        "functions": sorted({p["function"] for p in probes}),
        "n": len(probes),
    }
    if library_path is not None and probes:
        library_path.parent.mkdir(parents=True, exist_ok=True)
        library_path.write_text(json.dumps(library, indent=2) + "\n")
    return {
        "configs": n,
        "out": str(target),
        "library": str(library_path) if library_path else None,
        "missing_probe_json": missing,
        "skipped_incomplete": incomplete,
    }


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
    ap.add_argument("command", choices=("pure", "hybrid", "probe", "compositions"))
    ap.add_argument("--processed", type=Path, default=DEFAULT_LAYOUT.processed)
    ap.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_LAYOUT.demo / "micro_report_magi_desktop.json",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_LAYOUT.npz)
    ap.add_argument("--library", type=Path, default=DEFAULT_LAYOUT.library)
    ap.add_argument(
        "--composition-dir", type=Path, default=DEFAULT_LAYOUT.hybrid_composition
    )
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_LAYOUT.raw)
    ap.add_argument("--machine", type=str, default="magi_desktop")
    ap.add_argument("--bins", type=str, default="32,128")
    args = ap.parse_args()
    bins = tuple(int(x) for x in args.bins.split(","))
    if args.command == "pure":
        report = args.report.with_name(
            args.report.name.replace("magi_desktop", args.machine)
        )
        res = build_micro_npz(
            args.processed, report, args.out, args.machine, bins, args.raw_root
        )
    elif args.command == "hybrid":
        res = build_hybrid_npz(
            args.processed, args.composition_dir, args.out, args.machine, bins
        )
    elif args.command == "probe":
        res = build_probe_npz(
            args.processed, args.out, args.machine, bins, args.raw_root, args.library
        )
    else:
        res = extract_compositions(args.raw_root, args.composition_dir, args.machine)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
