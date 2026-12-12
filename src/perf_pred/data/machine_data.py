"""Assemble one machine's collection into a ``MachineData``.

``load_machine`` scans the tree, keeps the files of one machine, decodes each
spec/hybrid series on the ``bins[kind]`` axis and each probe series on the
``bins["probe"]`` axis, then attaches the static hardware vector of that
machine.  A series is dropped when a selected channel is absent or decoding
fails (``missing``) or when it cannot fill the requested bins
(``ShortSeries``, ``short``).

``load_data`` is the single entry point pipelines call: it loads every machine
named by the configuration, in order, and warns about (then skips) each machine
that yields no usable data.

The two drop reasons mean different things.  ``missing`` is a configuration or
data-integrity problem, so it counts toward ``max_missing_frac`` and can drop
the whole machine.  ``short`` is a collection-length problem (real phase-1 runs
are only 2-188 ten-million-instruction blocks), so those series are dropped
individually and never count toward the machine threshold; a single warning
fires only when their share also exceeds ``max_missing_frac``.

Only successfully assembled machines are cached, at
``<cache_dir>/<machine>/<tag>.npz`` with the tag of ``machinedata_cache``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from polars.exceptions import PolarsError

from perf_pred.data import features, index, machinedata_cache, paths
from perf_pred.data.channels import order, resolve
from perf_pred.data.decoder import ShortSeries, decode
from perf_pred.data.index import ParsedFile
from perf_pred.data.schemas import MachineData, ProgressSeries

SeriesTree = dict[str, dict[str, dict[int, ProgressSeries]]]


@dataclass
class DropReport:
    """Series dropped while assembling one machine.

    ``missing`` holds ``(file, reason)`` for absent channels and decode errors;
    ``short`` holds them for ``ShortSeries``.  ``total`` is the number of files
    the machine contributed, so both ratios share one denominator.
    """

    missing: list[tuple[ParsedFile, str]] = field(default_factory=list)
    short: list[tuple[ParsedFile, str]] = field(default_factory=list)
    total: int = 0


def _widths(bins: Mapping[str, int]) -> dict[str, int]:
    """Normalize ``bins`` and enforce the one-array rule of the cache."""
    widths = {str(kind): int(width) for kind, width in bins.items()}
    if (
        "spec" in widths
        and "hybrid" in widths
        and widths["spec"] != widths["hybrid"]
    ):
        raise ValueError(
            f"bins['spec']={widths['spec']} and bins['hybrid']={widths['hybrid']} "
            "must be equal: both kinds stack into one (N, C, T) array"
        )
    return widths


def _check_kinds(files: Sequence[ParsedFile], widths: Mapping[str, int]) -> None:
    for kind in sorted({file.kind for file in files}):
        if kind not in widths:
            raise ValueError(f"bins has no width for kind {kind!r}")


def _decode(
    files: Sequence[ParsedFile],
    headers: dict[str, str],
    widths: Mapping[str, int],
    report: DropReport,
) -> tuple[SeriesTree, SeriesTree, dict[tuple[str, str, int], str]]:
    """Decode every file into its tree, recording drops instead of raising."""
    data: SeriesTree = {}
    probe_library: SeriesTree = {}
    kinds: dict[tuple[str, str, int], str] = {}
    for file in files:
        try:
            series = decode(file.path, headers, widths[file.kind])
        except ShortSeries as exc:
            report.short.append((file, str(exc)))
            continue
        except (KeyError, OSError, PolarsError) as exc:
            report.missing.append((file, str(exc)))
            continue

        target = probe_library if file.kind == "probe" else data
        phases = target.setdefault(file.bench, {}).setdefault(file.freq, {})
        if file.phase in phases:
            raise ValueError(
                f"duplicate series for bench={file.bench!r} freq={file.freq!r} "
                f"phase={file.phase}: {file.path}"
            )
        phases[file.phase] = series
        if target is data:
            kinds[(file.bench, file.freq, file.phase)] = file.kind
    return data, probe_library, kinds


def _warn(report: DropReport, machine: str, max_missing_frac: float) -> bool:
    """Warn about the report; return ``True`` when the machine must be dropped."""
    if not report.total:
        return False
    missing_ratio = len(report.missing) / report.total
    if missing_ratio > max_missing_frac:
        first = report.missing[0][1]
        warnings.warn(
            f"{machine} dropped: {len(report.missing)}/{report.total} series are "
            f"missing (ratio {missing_ratio:.3f} > max_missing_frac "
            f"{max_missing_frac}); first: {first}",
            RuntimeWarning,
            stacklevel=3,
        )
        return True

    for file, reason in report.missing:
        warnings.warn(
            f"{machine}: dropping {file.path.name}: {reason}",
            RuntimeWarning,
            stacklevel=3,
        )

    if report.short:
        short_ratio = len(report.short) / report.total
        if short_ratio > max_missing_frac:
            warnings.warn(
                f"{machine}: {len(report.short)}/{report.total} series are short "
                f"(ratio {short_ratio:.3f} > max_missing_frac {max_missing_frac}); "
                "T may be too large, so those series were dropped",
                RuntimeWarning,
                stacklevel=3,
            )
    return False


def load_machine(
    root: Path,
    machine: str,
    *,
    channels: Sequence[str],
    bins: Mapping[str, int],
    cache_dir: Path,
    max_missing_frac: float = 0.1,
) -> MachineData | None:
    """Assemble one machine, or return ``None`` when it has no usable data.

    ``bins`` gives the progress width per kind (``spec``/``hybrid`` share one
    width; probe series use ``bins["probe"]``).  ``channels`` are canonical
    event names, resolved to this machine's CSV headers.  A cache hit under
    ``cache_dir`` skips decoding; a dropped machine is never cached.
    """
    files = [file for file in index.scan(root) if file.machine == machine]
    if not files:
        return None

    selected = order(channels)
    widths = _widths(bins)
    _check_kinds(files, widths)

    host = files[0].host
    headers = resolve(host, selected)
    probe_T = widths.get("probe", 0)
    tag = machinedata_cache.cache_tag(
        selected, widths, probe_T, machinedata_cache.fingerprint(files)
    )
    cache_path = Path(cache_dir) / machine / f"{tag}.npz"
    meta = {
        "tag": tag,
        "channels": list(selected),
        "bins": widths,
        "probe_T": probe_T,
        "source": str(root / host),
    }
    cached = machinedata_cache.load(cache_path, meta)
    if cached is not None:
        return cached

    report = DropReport(total=len(files))
    data, probe_library, kinds = _decode(files, headers, widths, report)
    if _warn(report, machine, max_missing_frac):
        return None

    first = files[0]
    core_group = features.group_for_cpu(paths.machine_toml(first.host), first.cpu)
    md = MachineData(
        machine=machine,
        data=data,
        static=features.vector(paths.static_toml(first.host), core_group),
        probe_library=probe_library,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    machinedata_cache.save(cache_path, md, {**meta, "kinds": kinds})
    return md


def load_data(cfg, *, machines: Sequence[str] | None = None) -> list[MachineData]:
    """Load every configured machine, in config order, skipping dropped ones.

    ``cfg`` is duck-typed on ``perfcount_root``, ``channels``, ``machines``,
    ``bins``, ``cache_dir`` and ``max_missing_frac``.  ``machines`` overrides the
    configured list for a protocol that needs a machine outside the run's own
    selection.  Loading only: no pairing, no torch, and no import of
    ``perf_pred.training``.
    """
    loaded: list[MachineData] = []
    for machine in cfg.machines if machines is None else machines:
        md = load_machine(
            cfg.perfcount_root,
            machine,
            channels=cfg.channels,
            bins=cfg.bins,
            cache_dir=cfg.cache_dir,
            max_missing_frac=cfg.max_missing_frac,
        )
        if md is None:
            warnings.warn(
                f"{machine} dropped: load_machine returned no usable data",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        loaded.append(md)
    return loaded
