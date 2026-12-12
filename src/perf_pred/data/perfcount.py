"""PerfCount static machine corpus: per-instruction interval counts.

This is the only place that knows how the PerfCount artifact CSV is laid out.
Each row is one fixed-instruction interval of interval counts, so a progress
series is built by grouping consecutive rows into ``T`` equal-count segments
and dividing summed counts by summed instructions.  No wall time exists in this
corpus, which is exactly why every other series is per instruction too.

The artifact carries no probe measurement, so this corpus is used with the
static hardware vector only.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.dataset import pair_mask
from perf_pred.data.features import FEATURE_ORDER, vector
from perf_pred.data.schemas import Pair, ProgressSeries

#: PerfCount hosts, grouped by instruction-set architecture.  Cross-architecture
#: pairs are never built: cycles per instruction do not transfer between them.
ARCH_MACHINES: dict[str, tuple[str, ...]] = {
    "x86": ("x86_server", "x86_desktop_heterogeneous"),
    "arm": ("arm_server", "arm_desktop", "arm_edge_heterogeneous"),
}
PERFCOUNT_MACHINES: tuple[str, ...] = ARCH_MACHINES["x86"] + ARCH_MACHINES["arm"]
MAGI_MACHINES: tuple[str, ...] = ("magi_tp", "magi_desktop")

# PerfCount has no cache ways for any machine; keeping them would make magi
# (ways 8/10/12/16) an out-of-distribution input.
STATIC_FEATURES: list[str] = [f for f in FEATURE_ORDER if "ways" not in f]
_STATIC_IDX = [FEATURE_ORDER.index(f) for f in STATIC_FEATURES]
STATIC_DIM = len(STATIC_FEATURES)

PERFCOUNT_COLUMNS: dict[str, tuple[str, ...]] = {
    "cycles:u": ("cpu_cycles",),
    "branches:u": ("branches",),
    "branch-misses:u": ("branch_misses",),
    "l1-dcache-loads:u": ("l1_dcache_loads", "l1-dcache-loads"),
    "l1-dcache-load-misses:u": ("l1_dcache_load_misses", "l1-dcache-load-misses"),
    "dtlb-load-misses:u": ("dtlb_load_misses", "dtlb-load-misses"),
}

_PC_RE = re.compile(
    r"aligned_(?P<bench>.+?)_(?P<freq>[0-9.]+)GHz(?:_cpu(?P<cpu>\d+))?_phase(?P<phase>\d+)"
)
_PC_KEY = tuple[str, str]


# --------------------------------------------------------------------------- #
# static condition


def static_vector(
    machine: str, machines_root: Path = Path("data/machines")
) -> np.ndarray:
    """(STATIC_DIM,) static vector; size fields stay log1p-transformed."""
    full = vector(Path(machines_root) / machine / "static.toml")
    return np.asarray(full, dtype=np.float64)[_STATIC_IDX]


def static_stats(
    machines: Sequence[str], machines_root: Path = Path("data/machines")
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled (mean, std) over machines; std floored at 1e-6.

    Callers compute this once before pretraining and pin it: refitting it per
    stage would silently move the condition under the model.
    """
    x = np.stack([static_vector(m, machines_root) for m in machines])
    return x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)


def _z(
    machine: str,
    stats: tuple[np.ndarray, np.ndarray],
    machines_root: Path,
) -> np.ndarray:
    mean, std = stats
    return (static_vector(machine, machines_root) - mean) / std


def cond_pair(
    src: str,
    dst: str,
    stats: tuple[np.ndarray, np.ndarray],
    machines_root: Path = Path("data/machines"),
) -> np.ndarray:
    """(3 * STATIC_DIM,) = [z(src), z(dst), z(dst) - z(src)]."""
    a = _z(src, stats, machines_root)
    b = _z(dst, stats, machines_root)
    return np.concatenate([a, b, b - a]).astype(np.float64)


COND_DIM = 3 * STATIC_DIM


# --------------------------------------------------------------------------- #
# PerfCount CSV


def _parse_pc_name(path: Path) -> tuple[str, str, float, int] | None:
    m = _PC_RE.match(path.stem)
    if not m:
        return None
    return (
        m.group("bench"),
        m.group("phase"),
        float(m.group("freq")),
        int(m.group("cpu")) if m.group("cpu") is not None else -1,
    )


def program_name(pc_bench: str) -> str:
    """PerfCount benchmark -> the shared program name used by magi."""
    return pc_bench[len("spec_") :] if pc_bench.startswith("spec_") else pc_bench


def perfcount_index(
    machine: str, root: Path = Path("data/PerfCount_processed")
) -> dict[_PC_KEY, Path]:
    """(benchmark, phase) -> CSV. One file per key: prefer cpu0, then max GHz."""
    best: dict[_PC_KEY, tuple[tuple[int, float], Path]] = {}
    for path in sorted((Path(root) / machine).rglob("*.csv")):
        parsed = _parse_pc_name(path)
        if parsed is None:
            continue
        bench, phase, freq, cpu = parsed
        rank = (0 if cpu == 0 else 1, -freq)
        key = (bench, phase)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, path)
    return {k: v[1] for k, v in best.items()}


def _pick_column(available: set[str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in available:
            return c
    return None


def perfcount_series(path: Path, T: int, machine: str) -> ProgressSeries:
    """One wide interval-count CSV -> per-instruction ``ProgressSeries``."""
    schema = pl.read_csv(path, n_rows=0).columns
    available = set(schema)
    wanted = ["instructions"]
    for candidates in PERFCOUNT_COLUMNS.values():
        col = _pick_column(available, candidates)
        if col is not None and col not in wanted:
            wanted.append(col)
    df = pl.read_csv(path, columns=wanted)
    inst = df["instructions"].cast(pl.Float64).fill_null(0.0).to_numpy()
    n = int(inst.size)
    if n == 0:
        raise ValueError(f"{path}: no rows")
    edges = np.linspace(0, n, T + 1)
    edges = np.clip(np.round(edges).astype(int), 0, n)
    edges[-1] = n
    rates = np.zeros((len(CHANNELS), T), dtype=np.float64)
    coverage = np.zeros((len(CHANNELS), T), dtype=np.float64)
    for ci, ch in enumerate(CHANNELS):
        col = _pick_column(available, PERFCOUNT_COLUMNS[ch])
        if col is None:
            continue
        v = df[col].cast(pl.Float64).fill_null(0.0).to_numpy()
        for b in range(T):
            lo, hi = edges[b], edges[b + 1]
            if hi <= lo:
                continue
            denom = float(inst[lo:hi].sum())
            rates[ci, b] = float(v[lo:hi].sum()) / denom if denom > 0 else 0.0
            coverage[ci, b] = 1.0
    i_total = float(inst.sum())
    return ProgressSeries(
        rates=rates,
        i_total=i_total,
        coverage=coverage,
        meta={"machine": machine, "perfcount": True, "source": str(path)},
    )


# --------------------------------------------------------------------------- #
# parsed-series cache
#
# One file per (machine, T) instead of one per CSV: the corpus is ~300 files and
# opening each of them costs more than the arithmetic inside.  The cache is a
# pure function of the CSVs, so it is invalidated by comparing mtimes rather
# than by trusting the file.

_BUNDLE_KEYS = ("keys", "files", "mtime", "rates", "coverage", "i_total")


def _bundle_path(cache_dir: Path, machine: str, T: int) -> Path:
    return Path(cache_dir) / "perfcount" / f"{machine}_T{T}.npz"


def _read_bundle(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        z = np.load(path)
        missing = [k for k in _BUNDLE_KEYS if k not in z]
        if missing:
            return None
        return {
            "keys": [str(k) for k in z["keys"]],
            "files": [str(f) for f in z["files"]],
            "mtime": z["mtime"].astype(np.float64),
            "rates": z["rates"],
            "coverage": z["coverage"],
            "i_total": z["i_total"],
        }
    except (OSError, ValueError):
        # A truncated or half-written bundle is a cache miss, not a failure.
        return None


def _write_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        keys=np.array(bundle["keys"]),
        files=np.array(bundle["files"]),
        mtime=np.asarray(bundle["mtime"], dtype=np.float64),
        rates=bundle["rates"],
        coverage=bundle["coverage"],
        i_total=np.asarray(bundle["i_total"], dtype=np.float64),
    )
    tmp.replace(path)


def _series_from_bundle(bundle: dict, i: int, machine: str) -> ProgressSeries:
    return ProgressSeries(
        rates=bundle["rates"][i],
        i_total=float(bundle["i_total"][i]),
        coverage=bundle["coverage"][i],
        meta={"machine": machine, "perfcount": True, "source": bundle["files"][i]},
    )


def series_bundle(
    machine: str,
    T: int,
    cache_dir: Path | None = None,
    root: Path = Path("data/PerfCount_processed"),
) -> dict[_PC_KEY, ProgressSeries]:
    """Every ``(benchmark, phase)`` series of one machine, parsed once.

    ``cache_dir`` turns the parse into a one-time cost: the bundle is rebuilt
    only for the files whose mtime changed, and reused verbatim otherwise.
    """
    index = perfcount_index(machine, root)
    tag = lambda key: f"{key[0]}|{key[1]}"  # noqa: E731 - short local helper
    if cache_dir is None:
        return {key: perfcount_series(path, T, machine) for key, path in index.items()}

    path = _bundle_path(cache_dir, machine, T)
    bundle = _read_bundle(path)
    slots: dict[str, int] = {}
    if bundle is not None:
        slots = {k: i for i, k in enumerate(bundle["keys"])}
    stored = {} if bundle is None else {k: i for i, k in enumerate(bundle["keys"])}
    mtimes = {} if bundle is None else {
        k: float(m) for k, m in zip(bundle["keys"], bundle["mtime"])
    }
    files = {} if bundle is None else dict(zip(bundle["keys"], bundle["files"]))

    changed = [
        key
        for key, file in index.items()
        if tag(key) not in stored
        or files.get(tag(key)) != str(file)
        or not file.exists()
        or float(file.stat().st_mtime) != mtimes.get(tag(key))
    ]
    if bundle is None or changed:
        rows: dict[str, ProgressSeries] = {}
        if bundle is not None:
            for i, key in enumerate(bundle["keys"]):
                rows[key] = _series_from_bundle(bundle, i, machine)
        for key in changed:
            rows[tag(key)] = perfcount_series(index[key], T, machine)
        # Drop entries whose CSV disappeared from the index.
        wanted = [tag(key) for key in index]
        rows = {k: rows[k] for k in wanted if k in rows}
        ordered = rows
        bundle = {
            "keys": list(ordered),
            "files": [str(index[key]) for key in index if tag(key) in ordered],
            "mtime": [float(index[key].stat().st_mtime) for key in index if tag(key) in ordered],
            "rates": np.stack([ordered[k].rates for k in ordered]),
            "coverage": np.stack([ordered[k].coverage for k in ordered]),
            "i_total": np.array([ordered[k].i_total for k in ordered], dtype=np.float64),
        }
        _write_bundle(path, bundle)
        slots = {k: i for i, k in enumerate(bundle["keys"])}

    out: dict[_PC_KEY, ProgressSeries] = {}
    for key in index:
        i = slots.get(tag(key))
        if i is not None:
            out[key] = _series_from_bundle(bundle, i, machine)
    return out


def available_channels(path: Path) -> list[str]:
    """Channels this PerfCount file actually exports."""
    schema = set(pl.read_csv(path, n_rows=0).columns)
    return [c for c in CHANNELS if _pick_column(schema, PERFCOUNT_COLUMNS[c])]


def arch_of(machine: str) -> str:
    for arch, members in ARCH_MACHINES.items():
        if machine in members:
            return arch
    raise ValueError(f"unknown PerfCount machine {machine!r}")


def within_arch_pairs(
    machines: Sequence[str],
) -> list[tuple[str, str]]:
    """All ordered same-architecture pairs, both directions."""
    out = []
    for src in machines:
        for dst in machines:
            if src == dst:
                continue
            if arch_of(src) != arch_of(dst):
                continue
            out.append((src, dst))
    return out


def load_perfcount_pairs(
    machines: Sequence[str],
    src_filter: Callable[[str], bool] | None = None,
    dst_filter: Callable[[str], bool] | None = None,
    T: int = 64,
    root: Path = Path("data/PerfCount_processed"),
    machines_root: Path = Path("data/machines"),
    stats: tuple[np.ndarray, np.ndarray] | None = None,
    max_keys: int | None = None,
    series_cache: dict | None = None,
    cache_dir: Path | None = None,
) -> list[Pair]:
    """All ordered machine pairs whose endpoints pass the filters.

    Only same-architecture pairs are produced; the filters narrow that further.
    Series are cached per ``(machine, key)`` so the 5-machine corpus is read
    once per key.  ``stats`` pins the static normalization to a fixed pooled
    constant; when omitted, the machines seen here define it.
    """
    machines = tuple(machines)
    if stats is None:
        stats = static_stats(machines, machines_root)
    indexes = {m: perfcount_index(m, root) for m in machines}
    common = sorted(set.intersection(*(set(idx) for idx in indexes.values())))
    if max_keys is not None:
        common = common[:max_keys]
    cache: dict = {} if series_cache is None else series_cache
    bundles: dict[str, dict] = {}
    for machine in machines:
        slot = (machine, "bundle", T)
        if slot not in cache:
            cache[slot] = series_bundle(machine, T, cache_dir=cache_dir, root=root)
        bundles[machine] = cache[slot]

    def series(machine: str, key: _PC_KEY) -> ProgressSeries:
        return bundles[machine][key]

    src_filter = src_filter or (lambda _m: True)
    dst_filter = dst_filter or (lambda _m: True)
    pairs: list[Pair] = []
    for src, dst in within_arch_pairs(machines):
        if not src_filter(src) or not dst_filter(dst):
            continue
        cond = cond_pair(src, dst, stats, machines_root)
        for key in common:
            pairs.append(
                Pair(
                    src=series(src, key),
                    dst=series(dst, key),
                    cond=cond,
                    benchmark=program_name(key[0]),
                    size=f"phase{key[1]}",
                )
            )
    return pairs


def pair_cover_mask(pair: Pair) -> np.ndarray:
    """(C, T) bins scored in both series.

    PerfCount machines do not all export the same hardware events: an event
    that a machine never counted is stored as zero with zero coverage.  Scoring
    those bins would ask the model to invent a ratio from "not counted", so the
    mask is the intersection of source and destination coverage.
    """
    return pair_mask(pair.src) * pair_mask(pair.dst)
