"""Scan, decode, filter and assemble one machine's ``MachineData``.

A series is dropped when a selected channel is missing, when decoding fails, or
when it is too short to fill ``T`` equal-instruction bins.  Missing/broken
series count against ``max_missing_frac``; short series never drop the machine,
because a short run is a collection property, not a config error.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from perf_pred.data.channels import validate
from perf_pred.data.decoder import ShortSeries, decode
from perf_pred.data.index import ParsedFile, scan
from perf_pred.data.machinedata_cache import cache_tag, fingerprint, load, save
from perf_pred.data.machines import host_of
from perf_pred.data.paths import MACHINES_ROOT, machine_toml, static_toml
from perf_pred.data.resolve_static import group_for_cpu, vector
from perf_pred.data.schemas import MachineData, ProbeLibrary, SeriesTree


@dataclass(frozen=True)
class DropReport:
    """Per-machine filter outcome: unusable series and too-short series."""

    missing: list[tuple[ParsedFile, str]] = field(default_factory=list)
    short: list[tuple[ParsedFile, str]] = field(default_factory=list)
    total: int = 0

    @property
    def dropped(self) -> int:
        return len(self.missing) + len(self.short)

    @property
    def missing_fraction(self) -> float:
        return len(self.missing) / self.total if self.total else 0.0

    @property
    def short_fraction(self) -> float:
        return len(self.short) / self.total if self.total else 0.0


def load_machine(
    root: Path,
    machine: str,
    *,
    channels: Sequence[str],
    bins: Mapping[str, int],
    cache_dir: Path,
    max_missing_frac: float = 0.1,
    machines_root: Path = MACHINES_ROOT,
    probe_names: Sequence[str] | None = None,
    schemes: Sequence[str] | None = None,
) -> MachineData | None:
    """Load one machine, or ``None`` when no file exists or the drop limit hits.

    ``bins["spec"]`` and ``bins["hybrid"]`` must match: cached rates are one
    three-dimensional array.  Probe series use ``bins["probe"]``.
    """
    spec_T = int(bins["spec"])
    hybrid_T = int(bins["hybrid"])
    if spec_T != hybrid_T:
        raise ValueError(
            f"bins['hybrid']={hybrid_T} must equal bins['spec']={spec_T}: "
            "cached rates are one array"
        )
    probe_T = int(bins["probe"])

    host = host_of(machine)
    files = [
        file
        for file in scan(root)
        if file.machine == machine and (schemes is None or file.scheme in schemes)
    ]
    if probe_names is not None:
        selected = set(probe_names)
        files = [
            file for file in files if file.kind != "probe" or file.bench in selected
        ]
    if not files:
        return None
    seen_hosts = {file.host for file in files}
    if seen_hosts != {host}:
        raise ValueError(
            f"machine {machine!r} maps to host {host!r}, but scan found "
            f"{sorted(seen_hosts)}"
        )
    validate(host, channels)

    static_path = static_toml(machines_root, host)
    machine_path = machine_toml(machines_root, host)
    tag = cache_tag(
        channels,
        bins,
        probe_T,
        fingerprint(files, extra=(static_path, machine_path)),
        max_missing_frac,
    )
    meta = {
        "tag": tag,
        "channels": list(channels),
        "bins": dict(bins),
        "probe_T": probe_T,
        "max_missing_frac": max_missing_frac,
        "source": str(Path(root) / host),
    }
    path = Path(cache_dir) / "machine_data" / machine / f"{tag}.npz"
    cached = load(path, meta)
    if cached is not None:
        return cached

    report = DropReport(total=len(files))
    data: SeriesTree = {}
    probe: SeriesTree = {}
    seen: dict[tuple[str, str, int], ParsedFile] = {}
    for file in files:
        key = (file.bench, file.freq, file.phase)
        if key in seen:
            raise ValueError(f"duplicate key {key}: {seen[key].path} and {file.path}")
        seen[key] = file
        try:
            series = decode(
                file.path, host, channels, probe_T if file.kind == "probe" else spec_T
            )
        except ShortSeries as exc:
            report.short.append((file, str(exc)))
            continue
        except (KeyError, ValueError, OSError) as exc:
            report.missing.append((file, str(exc)))
            continue
        tree = probe if file.kind == "probe" else data
        tree.setdefault(file.bench, {}).setdefault(file.freq, {})[file.phase] = series

    if report.missing and report.missing_fraction > max_missing_frac:
        warnings.warn(
            f"machine {machine!r} dropped: {len(report.missing)}/{report.total} "
            f"series unusable (limit {max_missing_frac:.0%})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if report.missing:
        warnings.warn(
            f"machine {machine!r}: {_summary(report.missing, report.total)}",
            RuntimeWarning,
            stacklevel=2,
        )
    if report.short and report.short_fraction > max_missing_frac:
        warnings.warn(
            f"machine {machine!r}: {len(report.short)}/{report.total} series "
            f"are short (T={spec_T})",
            RuntimeWarning,
            stacklevel=2,
        )

    static = vector(static_path, group_for_cpu(machine_path, files[0].cpu))
    loaded = MachineData(
        machine=machine,
        data=data,
        static=static,
        probe_library=ProbeLibrary(probe),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, loaded, meta)
    return loaded


def _summary(dropped: list[tuple[ParsedFile, str]], total: int) -> str:
    reasons = "; ".join(f"{file.path.name}: {why}" for file, why in dropped)
    return f"{len(dropped)}/{total} series dropped ({reasons})"


def _scale_tree(tree: SeriesTree, scale: float | np.ndarray) -> SeriesTree:
    with np.errstate(over="raise"):
        return {
            name: {
                freq: {
                    phase: replace(series, rates=series.rates * scale)
                    for phase, series in phases.items()
                }
                for freq, phases in frequencies.items()
            }
            for name, frequencies in tree.items()
        }


def load_data(cfg) -> list[MachineData]:
    """Load every machine named by ``cfg`` in order; warn and skip drops.

    This is the data layer's only entry point.  It does not pair, does not
    touch torch, and does not import anything from ``perf_pred.training``.
    """
    loaded: list[MachineData] = []
    scale = getattr(cfg, "rate_scale", 1.0)
    factors = getattr(cfg, "channel_scales", {})
    if factors:
        scale = np.asarray([factors[c] for c in cfg.channels], dtype=np.float32)[
            :, None
        ]
    for machine in cfg.machines:
        machine_data = load_machine(
            cfg.perfcount_root,
            machine,
            channels=cfg.channels,
            bins=cfg.bins,
            cache_dir=cfg.cache_dir,
            max_missing_frac=cfg.max_missing_frac,
            machines_root=cfg.machines_root,
            probe_names=getattr(cfg, "probe_names", None),
            schemes=getattr(cfg, "schemes", None),
        )
        if machine_data is None:
            warnings.warn(
                f"machine {machine!r} produced no data; skipping",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            if factors or scale != 1.0:
                machine_data = replace(
                    machine_data,
                    data=_scale_tree(machine_data.data, scale),
                    probe_library=ProbeLibrary(
                        _scale_tree(machine_data.probe_library.series, scale)
                    ),
                )
            loaded.append(machine_data)
    return loaded
