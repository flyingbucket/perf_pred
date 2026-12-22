"""The ``[data]`` config block: paths, channels, machines, bins and threshold.

This module owns the only config the data layer consumes.  It validates every
value before a CSV is touched, so a typo fails with the field name instead of a
partial load.  ``perf_pred.data`` never imports this module; ``load_data``
reads attributes off the object it is given.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from perf_pred.data.channels import order
from perf_pred.data.index import KINDS
from perf_pred.data.machines import MACHINES

DEFAULT_CHANNELS: tuple[str, ...] = (
    "cycles",
    "branches",
    "branch_misses",
    "l1_dcache_loads",
    "l1_dcache_load_misses",
    "dtlb_load_misses",
)
DEFAULT_BINS: dict[str, int] = {"spec": 1024, "hybrid": 1024, "probe": 64}
DATA_KEYS = (
    "perfcount_root",
    "machines_root",
    "cache_dir",
    "channels",
    "machines",
    "bins",
    "max_missing_frac",
    "probe_names",
    "rate_scale",
    "channel_scales",
    "schemes",
)


def _path(name: str, value: Any) -> Path:
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        return Path(value)
    raise ValueError(f"{name} must be a path string, got {value!r}")


def _bins(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise TypeError(f"bins must be a table, got {value!r}")
    missing = [kind for kind in DEFAULT_BINS if kind not in value]
    unknown = sorted(set(value) - set(DEFAULT_BINS))
    if missing or unknown:
        raise ValueError(
            f"bins must have exactly {sorted(DEFAULT_BINS)}; "
            f"missing {missing}, unknown {unknown}"
        )
    widths: dict[str, int] = {}
    for kind, width in value.items():
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(
                f"bins[{kind!r}] must be a positive integer, got {width!r}"
            )
        widths[kind] = width
    if widths["spec"] != widths["hybrid"]:
        raise ValueError(
            f"bins['hybrid']={widths['hybrid']} must equal bins['spec']="
            f"{widths['spec']}: cached rates are one array"
        )
    return widths


def _machines(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"machines must be a list of ids, got {value!r}")
    ordered = tuple(dict.fromkeys(str(machine) for machine in value))
    unknown = [machine for machine in ordered if machine not in MACHINES]
    if unknown:
        raise ValueError(f"unknown machine(s) {unknown}; choose from {list(MACHINES)}")
    return ordered


def _frac(value: Any) -> float:
    try:
        frac = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"max_missing_frac must be a number in [0, 1], got {value!r}"
        ) from None
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"max_missing_frac must be in [0, 1], got {frac:g}")
    return frac


@dataclass(frozen=True)
class DataCfg:
    """Everything ``load_data`` reads; frozen so a run snapshot is stable."""

    perfcount_root: Path = Path("data/PerfCount_processed")
    machines_root: Path = Path("data/machines")
    cache_dir: Path = Path("data/cache")
    channels: tuple[str, ...] = DEFAULT_CHANNELS
    machines: tuple[str, ...] = ()
    bins: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_BINS))
    max_missing_frac: float = 0.1
    probe_names: tuple[str, ...] | None = None
    rate_scale: float = 1.0
    schemes: tuple[str, ...] | None = None
    channel_scales: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schemes is not None:
            if (
                not isinstance(self.schemes, (list, tuple))
                or not self.schemes
                or any(name not in KINDS for name in self.schemes)
            ):
                raise ValueError(
                    f"schemes must be a non-empty list drawn from {sorted(KINDS)}"
                )
            object.__setattr__(self, "schemes", tuple(dict.fromkeys(self.schemes)))
        object.__setattr__(
            self, "perfcount_root", _path("perfcount_root", self.perfcount_root)
        )
        object.__setattr__(
            self, "machines_root", _path("machines_root", self.machines_root)
        )
        object.__setattr__(self, "cache_dir", _path("cache_dir", self.cache_dir))
        object.__setattr__(self, "channels", order(self.channels))
        object.__setattr__(self, "machines", _machines(self.machines))
        object.__setattr__(self, "bins", _bins(self.bins))
        object.__setattr__(self, "max_missing_frac", _frac(self.max_missing_frac))
        scale = self.rate_scale
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("rate_scale must be a finite positive number")
        object.__setattr__(self, "rate_scale", float(scale))
        if not isinstance(self.channel_scales, Mapping):
            raise TypeError("channel_scales must be a table")
        if self.channel_scales:
            if set(self.channel_scales) != set(self.channels):
                raise ValueError(
                    "channel_scales must specify each selected channel by name"
                )
            if self.rate_scale != 1:
                raise ValueError("choose channel_scales or a global rate_scale")
            for name, factor in self.channel_scales.items():
                if (
                    type(factor) not in (int, float)
                    or not math.isfinite(factor)
                    or factor < 1
                ):
                    raise ValueError(
                        f"channel_scales[{name!r}] must be finite and >= 1"
                    )
        if self.probe_names is not None:
            names = self.probe_names
            if not isinstance(names, (list, tuple)) or any(
                not isinstance(name, str) or not name.strip() for name in names
            ):
                raise ValueError("probe_names must be a list of non-empty names")
            object.__setattr__(self, "probe_names", tuple(dict.fromkeys(names)))


def parse_data_cfg(mapping: Mapping[str, Any] | None) -> DataCfg:
    """Build a ``DataCfg`` from a ``[data]`` table, rejecting unknown keys."""
    block = dict(mapping or {})
    unknown = sorted(set(block) - set(DATA_KEYS))
    if unknown:
        raise ValueError(
            f"unknown [data] key(s) {unknown}; known keys: {list(DATA_KEYS)}"
        )
    return DataCfg(**block)


def load_data_cfg(path: Path | str) -> DataCfg:
    """Read the ``[data]`` table of a run TOML; absent means defaults."""
    path = Path(path)
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return parse_data_cfg(doc.get("data"))
