"""Filesystem layout for the data DAG.

Deprecated: use :mod:`perf_pred.data.paths` instead.  ``DataLayout.raw`` points
at a host path that no longer exists, and the remaining consumers are removed in
the final data-layer refactor, after which this module is deleted.  Until then
``DataLayout`` and ``DEFAULT_LAYOUT`` stay importable.

Every ``data/...`` path used by a stage lives here.  Tests and alternate hosts
can construct a ``DataLayout`` with temporary roots instead of editing code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataLayout:
    processed: Path = Path("data/processed")
    demo: Path = Path("data/demo")
    npz: Path = Path("data/demo/micro_npz")
    hybrid_composition: Path = Path("data/demo/hybrid_composition")
    micros: Path = Path("data/demo/micros")
    machines: Path = Path("data/machines")
    raw: Path = Path("/home/flyingbucket/CODE/perf_data/data/raw")
    library: Path = Path("data/demo/probe_library.json")
    audit: Path = Path("data/demo/probe_audit.json")

    def machine_processed(self, machine: str) -> Path:
        return self.processed / machine

    def machine_npz(self, machine: str) -> Path:
        return self.npz / machine

    def machine_static(self, machine: str) -> Path:
        return self.machines / machine / "static.toml"

    def machine_composition(self, machine: str) -> Path:
        return self.hybrid_composition / machine


DEFAULT_LAYOUT = DataLayout()
"""Defaults matching the repository's current on-disk tree."""
