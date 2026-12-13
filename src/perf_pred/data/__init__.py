"""PerfCount data layer: raw CSV corpus -> ``MachineData``.

Public surface only.  Pairing, condition encoding and training tensors live
outside this package.  Nothing here imports torch or ``perf_pred.training``.
"""

from __future__ import annotations

from perf_pred.data.machine_data import DropReport, load_data, load_machine
from perf_pred.data.schemas import (
    COND_DIM,
    STATIC_DIM,
    MachineData,
    Pair,
    ProbeLibrary,
    ProgressSeries,
)

__all__ = [
    "COND_DIM",
    "STATIC_DIM",
    "DropReport",
    "MachineData",
    "Pair",
    "ProbeLibrary",
    "ProgressSeries",
    "load_data",
    "load_machine",
]
