"""Single codec for progress-series npz files.

This is the only place that knows the on-disk key schema::

    rates / durations / coverage                  # T=32, MicroEncoder
    rates128 / durations128 / coverage128          # T=128, translation/signature
    meta                                           # JSON blob

``micro_adapter`` writes through this module and ``corpus`` reads through it,
so the key names cannot drift between producer and consumer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from perf_pred.data.schemas import FloatArray, ProgressSeries


def write_progress(
    path: Path,
    ps32: ProgressSeries,
    ps128: ProgressSeries,
    meta: dict,
) -> None:
    """Write one progress pair (T=32 and T=128) to ``path``.

    The parent directory must already exist; this intentionally preserves the
    adapter's previous behavior.
    """
    np.savez(
        path,
        rates=ps32.rates,
        durations=ps32.durations,
        coverage=ps32.coverage,
        rates128=ps128.rates,
        durations128=ps128.durations,
        coverage128=ps128.coverage,
        meta=json.dumps(meta),
    )


def read_progress(path: Path, T: int = 32) -> tuple[ProgressSeries, dict]:
    """Read one progress series.  ``T=32`` uses the unsuffixed keys."""
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    suffix = "" if T == 32 or f"rates{T}" not in z else str(T)
    rates: FloatArray = np.asarray(z[f"rates{suffix}"], dtype=np.float64)
    ps = ProgressSeries(
        rates=rates,
        durations=np.asarray(z[f"durations{suffix}"], dtype=np.float64),
        i_total=float(meta.get("i_total") or 1.0),
        coverage=np.asarray(z[f"coverage{suffix}"], dtype=np.float64),
        meta=meta,
    )
    return ps, meta
