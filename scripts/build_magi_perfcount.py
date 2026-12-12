#!/usr/bin/env python
"""Convert magi long-form stat parquet into PerfCount wide interval CSV.

Input
-----
``processed/<machine>/<bench>_<size>.parquet`` for SPEC,
``<probe_processed>/<machine>/probe_<name>_r_micro.parquet`` for stress probes,
and ``<hybrid_processed>/<machine>/hybrid_cfgNNN_r_micro.parquet`` for hybrid
mixes.  Hybrid has its own tree because it was re-collected after SPEC, and
its composition labels live with that collection.  Each file is one
benchmark's long-form perf rows: one row per ``(run_id, event, timestamp)``.
Each hybrid mix also gets its ``composition.json`` copied from the raw tree,
because the CSV holds counters only and no mixture label.

Output
------
One wide CSV per benchmark, laid out like a PerfCount ``aligned_*.csv``:
one row per ``--step`` retired instructions (default 10M), one column per
event name.  A trailing block shorter than ``--step`` is kept as a final
short row, never dropped or scaled.  Event groups are separate perf runs, so
each group is mapped onto the base group's instruction progress by its own
normalized wall-time span.  Counts are summed from the raw ``value`` column,
not from a per-instruction rate.  Wall-clock channels (``task-clock``) are
dropped: PerfCount has no such column.

Example::

    uv run python scripts/build_magi_perfcount.py --dry-run
    uv run python scripts/build_magi_perfcount.py \
        --out-root /tmp/opencode/magi_perfcount
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.events import norm_event

STEP_DEFAULT = 10_000_000

# Estimated average operating frequency, from ``cycles / user-mode wall time``
# over every base-group run of the collection (median of per-run ratios,
# rounded to 0.1 GHz).  Magi runs record no nominal frequency, so this label
# is provenance only: it must never be used as a cross-machine pairing key,
# because two machines of one architecture will always differ slightly.
MACHINE_FREQ = {
    "magi_tp": "4.2GHz",  # 4.157 GHz median, i5-12500H P-cores, powersave governor
    "magi_desktop": "4.8GHz",  # 4.831 GHz median, Ryzen 7 8700F, performance governor
}

SIZE_TO_PHASE = {"train": 0, "test": 1, "ref": 2}
_REPEAT_RE = re.compile(r"_r(\d+)$")
_SPEC_RE = re.compile(r"^(?P<bench>.+)_(?P<size>train|test|ref)$")
_PROBE_RE = re.compile(r"^probe_(?P<name>.+)_r_micro$")
_HYBRID_RE = re.compile(r"^hybrid_(?P<name>cfg\d+)_r_micro$")

# Wall-clock duration counters.  PerfCount CSVs carry no time column, so these
# would be meaningless (and machine-dependent) extra columns.
DROP_COLUMNS = frozenset({"task_clock", "cpu_clock", "duration_time"})

# Canonical PerfCount spellings for events whose names differ only by
# punctuation.  Everything else is sanitized to lower_snake_case.
COLUMN_ALIASES = {
    "instructions": "instructions",
    "cycles": "cpu_cycles",
    "branches": "branches",
    "branch-misses": "branch_misses",
    "l1-dcache-loads": "l1_dcache_loads",
    "l1-dcache-load-misses": "l1_dcache_load_misses",
    "l1-icache-loads": "l1_icache_loads",
    "l1-icache-load-misses": "l1_icache_load_misses",
    "dtlb-loads": "dtlb_loads",
    "dtlb-load-misses": "dtlb_load_misses",
    "itlb-loads": "itlb_loads",
    "itlb-load-misses": "itlb_load_misses",
    "cache-references": "cache_references",
    "cache-misses": "cache_misses",
    "ref-cycles": "ref_cycles",
    "bus-cycles": "bus_cycles",
    "stalled-cycles-frontend": "stalled_cycles_frontend",
    "stalled-cycles-backend": "stalled_cycles_backend",
    "page-faults": "page_faults",
    "major-faults": "major_faults",
    "minor-faults": "minor_faults",
    "context-switches": "context_switches",
    "cpu-migrations": "cpu_migrations",
    "alignment-faults": "alignment_faults",
    "emulation-faults": "emulation_faults",
    "cpu-clock": "cpu_clock",
    "task-clock": "task_clock",
}


@dataclass(frozen=True)
class Job:
    source: Path
    machine: str
    out_path: Path
    benchmark: str
    size: str
    phase: int
    kind: str = "spec"
    freq: str = ""


def machine_freq(machine: str) -> str:
    """Frequency label for one machine; refuses to guess."""
    try:
        return MACHINE_FREQ[machine]
    except KeyError:
        raise KeyError(
            f"{machine}: no estimated frequency; add it to MACHINE_FREQ "
            "(cycles / user-mode wall time over the collection)"
        ) from None


def _repeat_index(run_id: str) -> int:
    match = _REPEAT_RE.search(run_id)
    return int(match.group(1)) if match else 0


def select_r01(df: pl.DataFrame) -> pl.DataFrame:
    """One run per event group: r01 when present, else lowest repeat index."""
    frames = []
    for group in sorted(df["event_group"].unique().to_list()):
        group_df = df.filter(pl.col("event_group") == group)
        run_ids = sorted(group_df["run_id"].unique().to_list(), key=_repeat_index)
        frames.append(group_df.filter(pl.col("run_id") == run_ids[0]))
    if not frames:
        return df.head(0)
    return pl.concat(frames, how="vertical")


def _event_leaf(event: str) -> str:
    name = norm_event(event)
    name = re.sub(r":[uk]$", "", name)
    return name.rsplit("/", 1)[-1].lower()


def event_column(event: str) -> str:
    leaf = _event_leaf(event)
    if leaf in COLUMN_ALIASES:
        return COLUMN_ALIASES[leaf]
    return re.sub(r"[^0-9a-zA-Z]+", "_", leaf).strip("_").lower()


def _curve(df: pl.DataFrame, event: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalized-time cumulative count for one event inside one event group.

    ``value`` is the interval count emitted by ``perf stat -I``; no wall-time
    division is applied.  The first point is (0, 0), matching the unobserved
    interval before the first sample.
    """
    d = (
        df.filter((pl.col("event") == event) & (pl.col("enabled_ns") > 0))
        .sort("timestamp_mono_ns")
    )
    if d.height == 0:
        return None
    t = d["timestamp_mono_ns"].to_numpy().astype(np.float64) / 1e9
    v = d["value"].cast(pl.Float64).fill_null(0.0).to_numpy()
    dt = np.diff(t)
    dt0 = float(np.median(dt)) if dt.size else 0.1
    span = float(t[-1] - t[0] + dt0) if t.size > 1 else float(dt0)
    t_pts = np.concatenate([[0.0], (t - t[0] + dt0) / span])
    v_pts = np.concatenate([[0.0], np.cumsum(v)])
    return t_pts, v_pts


def _edge_times(t_pts: np.ndarray, v_pts: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Invert a monotone cumulative curve; spread plateaus over their span."""
    values, first = np.unique(v_pts, return_index=True)
    out = np.interp(edges, values, t_pts[first])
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


def convert_file(
    source: Path, step: int
) -> tuple[pl.DataFrame, dict]:
    """One long-form magi parquet -> one PerfCount-style wide table."""
    df = select_r01(pl.read_parquet(source))
    if df.height == 0:
        raise ValueError("empty parquet")

    candidates: dict[str, list[tuple[str, str, tuple[np.ndarray, np.ndarray]]]] = {}
    for event in sorted(df["event"].unique().to_list()):
        event_groups = df.filter(pl.col("event") == event)["event_group"].unique().to_list()
        if len(event_groups) > 1:
            raise ValueError(
                f"event {event!r} appears in groups {sorted(event_groups)} in {source}"
            )
        curve = _curve(df, event)
        if curve is None:
            continue
        column = event_column(event)
        candidates.setdefault(column, []).append((event, event_groups[0], curve))

    # Some files contain the same counter under several spellings
    # (``dTLB-load-misses`` vs ``dtlb-load-misses``).  Keep one curve per
    # PerfCount column: lower-case spelling first, then the longer series.
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    groups: dict[str, list[str]] = {}
    merged: dict[str, dict[str, object]] = {}
    dropped_columns: list[str] = []
    for column, items in sorted(candidates.items()):
        if column in DROP_COLUMNS:
            dropped_columns.extend(item[0] for item in items)
            continue
        items.sort(key=lambda item: (item[0] != item[0].lower(), -item[2][1].size, item[0]))
        event, group, curve = items[0]
        curves[column] = curve
        groups[column] = [group]
        if len(items) > 1:
            merged[column] = {
                "chosen": event,
                "dropped": [item[0] for item in items[1:]],
            }

    if "instructions" not in curves:
        raise ValueError(f"{source}: no instructions:u event")

    t_inst, v_inst = curves.pop("instructions")
    groups.pop("instructions", None)
    i_total = float(v_inst[-1])
    if i_total <= 0:
        raise ValueError(f"{source}: no retired instructions")
    # Keep the trailing partial block: it becomes a short final row.
    rows = int(np.ceil(i_total / step))
    edges = np.arange(1, rows + 1, dtype=np.float64) * step
    edges[-1] = i_total
    tk = _edge_times(t_inst, v_inst, edges)
    block = np.diff(np.concatenate([[0.0], edges])).round().astype(np.int64)

    data: dict[str, np.ndarray] = {
        "sample_index": np.arange(rows, dtype=np.int64),
        "instructions": block,
    }
    for column, (t_pts, v_pts) in sorted(curves.items()):
        at = np.interp(tk, t_pts, v_pts)
        # Round the cumulative curve, not each interval: a rare event (a few
        # counts over the whole run) yields sub-1 increments per row and would
        # otherwise round to zero everywhere.
        counts = np.diff(np.rint(np.concatenate([[0.0], at])))
        data[column] = counts.clip(0).astype(np.int64)

    ordered = ["sample_index"] + sorted(k for k in data if k != "sample_index")
    table = pl.DataFrame({k: data[k] for k in ordered})
    meta = {
        "source": str(source),
        "rows": rows,
        "step": step,
        "i_total": i_total,
        "last_block": int(block[-1]),
        "columns": ordered,
        "event_groups": {k: v[0] for k, v in sorted(groups.items())},
        "merged_events": merged,
        "dropped_wall_clock": sorted(dropped_columns),
        "run_ids": sorted(df["run_id"].unique().to_list()),
    }
    return table, meta


def _spec_jobs(processed: Path, out_root: Path, machine: str) -> list[Job]:
    freq = machine_freq(machine)
    jobs = []
    for source in sorted((processed / machine).glob("*.parquet")):
        if source.stem.startswith("probe_") or source.stem.endswith("_micro"):
            continue
        match = _SPEC_RE.match(source.stem)
        if match is None:
            continue
        benchmark = match.group("bench")
        size = match.group("size")
        phase = SIZE_TO_PHASE[size]
        out_path = (
            out_root
            / machine
            / "spec_2017"
            / f"spec_2017_{freq}"
            / f"aligned_spec_{benchmark}_{freq}_phase{phase}.csv"
        )
        jobs.append(
            Job(source, machine, out_path, benchmark, size, phase, freq=freq)
        )
    return jobs


def _probe_jobs(processed: Path, out_root: Path, machine: str) -> list[Job]:
    freq = machine_freq(machine)
    jobs = []
    for source in sorted((processed / machine).glob("probe_*_r_micro.parquet")):
        match = _PROBE_RE.match(source.stem)
        if match is None:
            continue
        name = match.group("name")
        out_path = (
            out_root
            / machine
            / "probe"
            / f"probe_{freq}"
            / f"aligned_probe_{name}_{freq}_phase0.csv"
        )
        jobs.append(
            Job(
                source,
                machine,
                out_path,
                f"probe_{name}",
                "micro",
                0,
                "probe",
                freq=freq,
            )
        )
    return jobs


def _hybrid_jobs(processed: Path, out_root: Path, machine: str) -> list[Job]:
    """Hybrid mixes: one CSV per cfg, no train/test/ref split, phase fixed 0."""
    freq = machine_freq(machine)
    jobs = []
    for source in sorted((processed / machine).glob("hybrid_cfg*_r_micro.parquet")):
        match = _HYBRID_RE.match(source.stem)
        if match is None:
            continue
        name = match.group("name")
        out_path = (
            out_root
            / machine
            / "hybrid"
            / f"hybrid_{freq}"
            / f"aligned_hybrid_{name}_{freq}_phase0.csv"
        )
        jobs.append(
            Job(
                source,
                machine,
                out_path,
                f"hybrid_{name}",
                "micro",
                0,
                "hybrid",
                freq=freq,
            )
        )
    return jobs


def copy_compositions(
    raw_root: Path, out_root: Path, machine: str, names: list[str]
) -> dict[str, str]:
    """Copy one ``composition.json`` per hybrid cfg into the output tree.

    Every event group of a cfg is a separate perf run that writes its own copy
    of the mixture label.  The copies must agree; otherwise the label is
    ambiguous and we refuse to guess.
    """
    dest_dir = (
        out_root / machine / "hybrid" / f"hybrid_{machine_freq(machine)}" / "composition"
    )
    copied: dict[str, str] = {}
    for name in names:
        run_dir = raw_root / machine / "hybrid_microbench" / f"hybrid_{name}_r" / "micro"
        sources = sorted(run_dir.glob("*/composition.json"))
        if not sources:
            raise FileNotFoundError(f"{name}: no composition.json under {run_dir}")
        blobs = {path.read_bytes() for path in sources}
        if len(blobs) != 1:
            raise ValueError(f"{name}: composition.json differs across runs in {run_dir}")
        dest = dest_dir / f"{name}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_bytes(blobs.pop())
        tmp.replace(dest)
        copied[name] = str(dest.relative_to(out_root))
    return copied


def _write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _run_job(job: Job, step: int, out_root: Path) -> dict:
    """Convert one job and write its CSV atomically."""
    table, meta = convert_file(job.source, step)
    job.out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.out_path.with_suffix(".csv.tmp")
    table.write_csv(tmp)
    tmp.replace(job.out_path)
    return {
        **meta,
        "machine": job.machine,
        "kind": job.kind,
        "benchmark": job.benchmark,
        "size": job.size,
        "phase": job.phase,
        "freq": job.freq,
        "output": str(job.out_path.relative_to(out_root)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec-processed",
        type=Path,
        default=Path("data/processed"),
        help="processed tree containing SPEC parquet (default: data/processed)",
    )
    parser.add_argument(
        "--probe-processed",
        type=Path,
        default=Path(
            "/home/lml/nas/nas_10g/DataStore/perf_data_collect/data/processed"
        ),
        help="processed tree containing probe_*.parquet",
    )
    parser.add_argument(
        "--hybrid-processed",
        type=Path,
        default=Path(
            "/home/lml/nas/nas_10g/DataStore/perf_data_collect/data/processed"
        ),
        help="processed tree containing hybrid_cfg*.parquet (same vintage as raw compositions)",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/home/lml/nas/nas_10g/DataStore/perf_data_collect/data/raw"),
        help="raw tree holding hybrid composition.json files",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/PerfCount_processed"),
        help="PerfCount-style output root",
    )
    parser.add_argument(
        "--machines",
        default="magi_tp,magi_desktop",
        help="comma-separated machine list",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=STEP_DEFAULT,
        help="retired instructions per output row",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="convert at most N SPEC and N probe files per machine",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel worker processes (default: 1)",
    )
    args = parser.parse_args()

    machines = [m.strip() for m in args.machines.split(",") if m.strip()]
    all_jobs: list[Job] = []
    for machine in machines:
        jobs = _spec_jobs(args.spec_processed, args.out_root, machine)
        jobs += _hybrid_jobs(args.hybrid_processed, args.out_root, machine)
        jobs += _probe_jobs(args.probe_processed, args.out_root, machine)
        if args.limit is not None:
            kept = []
            for kind in ("spec", "hybrid", "probe"):
                kept += [j for j in jobs if j.kind == kind][: args.limit]
            jobs = kept
        counts = {
            kind: sum(1 for j in jobs if j.kind == kind)
            for kind in ("spec", "hybrid", "probe")
        }
        print(
            f"{machine}: {len(jobs)} jobs"
            f" (spec={counts['spec']} hybrid={counts['hybrid']}"
            f" probe={counts['probe']})",
            flush=True,
        )
        all_jobs.extend(jobs)

    if args.dry_run:
        for job in all_jobs:
            print(f"  {job.source} -> {job.out_path}")
        return 0

    entries: list[dict] = []
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(_run_job, job, args.step, args.out_root)
                for job in all_jobs
            ]
            for future in futures:
                entries.append(future.result())
    else:
        for job in all_jobs:
            entries.append(_run_job(job, args.step, args.out_root))

    compositions: dict[tuple[str, str], str] = {}
    for machine in machines:
        names = sorted(
            job.benchmark.removeprefix("hybrid_")
            for job in all_jobs
            if job.machine == machine and job.kind == "hybrid"
        )
        if names:
            copied = copy_compositions(
                args.raw_root, args.out_root, machine, names
            )
            compositions.update(
                {(machine, name): path for name, path in copied.items()}
            )
    for entry in entries:
        if entry["kind"] == "hybrid":
            name = entry["benchmark"].removeprefix("hybrid_")
            entry["composition"] = compositions[(entry["machine"], name)]

    for entry in entries:
        print(
            f"  {entry['output']}: rows={entry['rows']}"
            f" cols={len(entry['columns'])} last_block={entry['last_block']}",
            flush=True,
        )

    if entries:
        manifest = {
            "version": 4,
            "step": args.step,
            "freq": {m: machine_freq(m) for m in machines},
            "entries": entries,
        }
        manifest_path = args.out_root / "magi_conversion_manifest.json"
        _write_manifest(manifest_path, manifest)
        print(f"wrote {len(entries)} files; manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
