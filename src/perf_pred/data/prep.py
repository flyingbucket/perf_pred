"""Data preparation: repeat collapse, quality gate, pair manifest.

See plans/2.minmal_demo.md Task 1. Null counts mean "not counted", never zero;
runs failing the quality gate are dropped whole, never imputed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

CHANNELS = [
    "cycles:u",
    "instructions:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
]
TARGET_CHANNELS = [
    "cycles:u",
    "branches:u",
    "branch-misses:u",
    "l1-dcache-loads:u",
    "l1-dcache-load-misses:u",
    "dtlb-load-misses:u",
]

MAX_NULL_FRAC = 0.05
# A progress series needs wall time to bin. SPEC "test" workloads finish in
# milliseconds and yield a handful of samples, so their per-bin durations carry
# no signal. Require real runtime and enough samples for T=128 bins.
MIN_RUN_SPAN_S = 5.0
MIN_RUN_ROWS = 200
_REPEAT_RE = re.compile(r"_r(\d+)$")
_CLASS_RE = re.compile(r"_(rate_single|rate_multi|speed_single|speed_multi)_")


def norm_event(e: str) -> str:
    """Normalize vendor PMU prefixes so both machines share event names."""
    e = re.sub(r"^cpu_core/", "", e)
    return re.sub(r"/u$", ":u", e)


def _norm_expr() -> pl.Expr:
    return (
        pl.col("event")
        .str.replace(r"^cpu_core/", "", literal=False)
        .str.replace(r"/u$", ":u", literal=False)
    )


def select_run(run_ids: list[str]) -> str:
    """One run per group: prefer r01, else the lowest repeat index present."""
    def idx(r: str) -> int:
        m = _REPEAT_RE.search(r)
        return int(m.group(1)) if m else 0

    return min(run_ids, key=idx)


def quality_gate(df: pl.DataFrame, channels: list[str]) -> bool:
    """True iff the run spans at least MIN_RUN_SPAN_S with MIN_RUN_ROWS samples,
    has no multiplexing, enabled-zero row fraction
    <= MAX_NULL_FRAC, and every target channel it carries has null fraction
    <= MAX_NULL_FRAC. A run only
    carries its own event group's channels; full channel coverage across the
    chosen runs is enforced by build_manifest."""
    if df.height == 0:
        return False
    if df.height < MIN_RUN_ROWS:
        return False
    span_s = (df["timestamp_mono_ns"].max() - df["timestamp_mono_ns"].min()) / 1e9
    if span_s < MIN_RUN_SPAN_S:
        return False
    if not (df["enabled_ns"] == df["running_ns"]).all():
        return False
    if (df["enabled_ns"] == 0).mean() > MAX_NULL_FRAC:
        return False
    d = df.with_columns(_norm_expr().alias("ev"))
    present = set(d["ev"].unique()) & set(channels)
    if not present:
        return False
    for c in sorted(present):
        s = d.filter(pl.col("ev") == c)
        if s["value"].null_count() / s.height > MAX_NULL_FRAC:
            return False
    return True


def bridge_nulls(df: pl.DataFrame, channels: list[str]) -> pl.DataFrame:
    """Drop enabled-zero rows and sort; null counts stay null so that the
    reparameterization (Task 2) bridges them on the cumulative curve."""
    return (
        df.filter(pl.col("enabled_ns") > 0)
        .sort(["run_id", "event", "timestamp_mono_ns"])
    )


@dataclass
class Manifest:
    pairs: list[dict] = field(default_factory=list)


def _workload_class(run_id: str) -> str:
    m = _CLASS_RE.search(run_id)
    return m.group(1) if m else "unknown"


def _select_good_runs(df: pl.DataFrame) -> tuple[dict[str, str], list[str]]:
    """Per event group pick the lowest-index run passing the quality gate."""
    chosen: dict[str, str] = {}
    failed: list[str] = []
    groups = df["event_group"].unique().to_list()
    for g in sorted(groups):
        gd = df.filter(pl.col("event_group") == g)
        carried = set(gd.with_columns(_norm_expr().alias("ev"))["ev"].unique()) & set(CHANNELS)
        if not carried:
            continue  # group carries none of our channels: irrelevant, not a failure
        ids = sorted(gd["run_id"].unique().to_list(), key=lambda r: int(_REPEAT_RE.search(r).group(1)))
        pick = None
        for rid in ids:
            if quality_gate(gd.filter(pl.col("run_id") == rid), CHANNELS):
                pick = rid
                break
        if pick is None:
            failed.append(g)
        else:
            chosen[g] = pick
    if chosen:
        covered = set(
            df.filter(pl.col("run_id").is_in(list(chosen.values())))
            .with_columns(_norm_expr().alias("ev"))["ev"]
            .unique()
        )
        missing = set(CHANNELS) - covered
        if missing:
            failed.append("missing:" + ",".join(sorted(missing)))
    return chosen, failed


def build_manifest(
    processed_dir: Path, sizes: tuple[str, ...] | None = ("ref", "test")
) -> Manifest:
    """One pair per (benchmark, size); drop pairs whose either machine has no
    quality-passing run for some event group.

    The processed tree also holds micro/hybrid corpora (size ``micro``).
    ``sizes`` keeps big-program pairing separate from those corpora.
    """
    per_machine: dict[tuple[str, str, str], dict] = {}
    for f in sorted(processed_dir.glob("*/*.parquet")):
        machine = f.parent.name
        benchmark, size = f.stem.rsplit("_", 1)
        if sizes is not None and size not in sizes:
            continue
        df = pl.read_parquet(f)
        chosen, failed = _select_good_runs(df)
        rid = next(iter(chosen.values()), df["run_id"][0])
        per_machine[(machine, benchmark, size)] = {
            "run_ids": chosen,
            "failed_groups": failed,
            "workload_class": _workload_class(rid),
        }
    pairs = []
    keys = sorted({(b, s) for (_, b, s) in per_machine})
    for b, s in keys:
        src = per_machine.get(("magi_desktop", b, s))
        dst = per_machine.get(("magi_tp", b, s))
        reason = None
        if src is None or dst is None:
            reason = "missing machine file"
        elif src["failed_groups"] or dst["failed_groups"]:
            bad = []
            if src["failed_groups"]:
                bad.append(f"magi_desktop:{','.join(src['failed_groups'])}")
            if dst["failed_groups"]:
                bad.append(f"magi_tp:{','.join(dst['failed_groups'])}")
            reason = "no quality-passing run for groups " + "; ".join(bad)
        pairs.append(
            {
                "benchmark": b,
                "size": s,
                "workload_class": (src or dst)["workload_class"],
                "src_run_ids": src["run_ids"] if src else {},
                "dst_run_ids": dst["run_ids"] if dst else {},
                "dropped_reason": reason,
            }
        )
    return Manifest(pairs=pairs)
