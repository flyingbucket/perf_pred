"""Single codec for progress-series npz files.

This is the only place that knows the on-disk key schema::

    rates / durations / coverage                  # 32 bins
    rates{T} / durations{T} / coverage{T}         # any other width T
    meta                                          # JSON blob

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
    series: dict[int, ProgressSeries],
    meta: dict,
) -> None:
    """Write one progress series per requested bin width to ``path``.

    The parent directory must already exist; this intentionally preserves the
    adapter's previous behavior.
    """
    arrays = {}
    for t, ps in series.items():
        suffix = "" if t == 32 else str(t)
        arrays[f"rates{suffix}"] = ps.rates
        arrays[f"durations{suffix}"] = ps.durations
        arrays[f"coverage{suffix}"] = ps.coverage
    arrays["meta"] = json.dumps(meta)
    np.savez(path, **arrays)


def read_progress(path: Path, T: int = 32) -> tuple[ProgressSeries, dict]:
    """Read one progress series.  ``T=32`` uses the unsuffixed keys."""
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    suffix = "" if T == 32 else str(T)
    if f"rates{suffix}" not in z:
        raise KeyError(
            f"{path}: missing rates{suffix}; rebuild npz with --bins including {T}"
        )
    rates: FloatArray = np.asarray(z[f"rates{suffix}"], dtype=np.float64)
    ps = ProgressSeries(
        rates=rates,
        durations=np.asarray(z[f"durations{suffix}"], dtype=np.float64),
        i_total=float(meta.get("i_total") or 1.0),
        coverage=np.asarray(z[f"coverage{suffix}"], dtype=np.float64),
        meta=meta,
    )
    return ps, meta
