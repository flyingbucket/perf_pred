"""Cache one ``MachineData`` as a tagged npz plus a JSON sidecar.

The cache is keyed by ``cache_tag(channels, bins, probe_T, fingerprint)``.  The
tag covers the channel order, every bin width, the probe width and the source
file fingerprint, so a change to any of them produces a different key and the
old file can never feed a differently shaped model.

On disk::

    <path>.npz    kind, bench, freq, phase, rates, probe_name, probe_freq,
                  probe_phase, probe_rates, static
    <path>.json   schema_version, machine, tag, channels, bins, probe_T, source

``kind`` is stored per data row because one ``(bench, phase)`` can have both a
spec and a hybrid curve.  ``rates`` is a single ``(N, C, T)`` float32 array, so
every stored row must share the same width.  ``save`` raises ``ValueError``
rather than write a file whose widths disagree with its own ``bins``.

``meta`` is the caller's cache identity.  Recognized keys:

- ``tag``: the ``cache_tag`` value, stored in the sidecar and compared on load.
- ``channels``: selected canonical event names, in row order.
- ``bins``: the whole kind -> width mapping (usually including ``probe``).
- ``probe_T``: probe series width.
- ``source``: provenance string (root or fingerprint input description).
- ``kinds``: optional ``(bench, freq, phase) -> kind`` mapping for data rows;
  rows default to ``spec`` (or to the only kind present in ``bins``).

A sidecar written without ``channels`` is still safe to reuse when its tag
matches: the tag itself commits to the channel list.  The explicit fields are a
second line of defence when both sides record them.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from perf_pred.data.index import ParsedFile
from perf_pred.data.schemas import MachineData, ProgressSeries

SCHEMA_VERSION = 1
"""Sidecar schema version; a different value makes ``load`` miss."""

_ROW_KINDS = ("spec", "hybrid")


def cache_tag(
    channels: Sequence[str],
    bins: Mapping[str, int],
    probe_T: int,
    fingerprint: str,
) -> str:
    """Return the sha1 tag of one cache identity.

    The whole ``bins`` mapping is hashed, so adding or changing any kind width
    produces a new tag.  Mapping insertion order does not matter.
    """
    payload = json.dumps(
        {
            "channels": list(channels),
            "bins": {str(kind): int(width) for kind, width in bins.items()},
            "probe_T": int(probe_T),
            "fingerprint": fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def fingerprint(files: Sequence[ParsedFile]) -> str:
    """Hash each file's path, size and mtime in the given order."""
    digest = hashlib.sha1()
    for file in files:
        stat = file.path.stat()
        digest.update(
            f"{file.path}\x00{stat.st_size}\x00{stat.st_mtime_ns}\n".encode("utf-8")
        )
    return digest.hexdigest()


def _kind_for(
    key: tuple[str, str, int],
    kinds: Mapping[tuple[str, str, int], str],
    bins: Mapping[str, int],
) -> str:
    kind = kinds.get(key)
    if kind is not None:
        return str(kind)
    if "spec" not in bins and "hybrid" in bins:
        return "hybrid"
    return "spec"


def _data_rows(
    md: MachineData,
    kinds: Mapping[tuple[str, str, int], str],
    bins: Mapping[str, int],
) -> list[tuple[str, str, str, int, np.ndarray]]:
    rows: list[tuple[str, str, str, int, np.ndarray]] = []
    for bench, freqs in md.data.items():
        for freq, phases in freqs.items():
            for phase, series in phases.items():
                key = (bench, freq, int(phase))
                rates = np.asarray(series.rates)
                if rates.ndim != 2:
                    raise ValueError(
                        f"series {key} has shape {rates.shape}, expected (C, T)"
                    )
                rows.append(
                    (_kind_for(key, kinds, bins), bench, freq, int(phase), rates)
                )
    rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return rows


def _probe_rows(
    md: MachineData,
) -> list[tuple[str, str, int, np.ndarray]]:
    rows: list[tuple[str, str, int, np.ndarray]] = []
    for name, freqs in md.probe_library.items():
        for freq, phases in freqs.items():
            for phase, series in phases.items():
                rates = np.asarray(series.rates)
                if rates.ndim != 2:
                    raise ValueError(
                        f"probe {name!r} {freq} phase {phase} has shape "
                        f"{rates.shape}, expected (C, T)"
                    )
                rows.append((name, freq, int(phase), rates))
    rows.sort(key=lambda row: (row[0], row[1], row[2]))
    return rows


def _check_channel_count(rows: list[tuple], probes: list[tuple]) -> int:
    counts = {rates.shape[0] for *_, rates in rows + probes}
    if len(counts) > 1:
        raise ValueError(f"series have inconsistent channel counts: {sorted(counts)}")
    return counts.pop() if counts else 0


def _infer_bins(
    rows: list[tuple[str, str, str, int, np.ndarray]],
) -> dict[str, int]:
    widths: dict[str, int] = {}
    for kind, bench, freq, phase, rates in rows:
        width = rates.shape[1]
        if kind in widths and widths[kind] != width:
            raise ValueError(
                f"series {(bench, freq, phase)} width {width} differs from the "
                f"earlier {kind!r} width {widths[kind]}"
            )
        widths[kind] = width
    if len(set(widths.values())) > 1:
        raise ValueError(
            f"stored kinds have different widths, but rates is one array: {widths}"
        )
    if not widths:
        return {}
    width = next(iter(widths.values()))
    bins = dict(widths)
    if any(kind in bins for kind in _ROW_KINDS):
        bins["spec"] = width
        bins["hybrid"] = width
    return bins


def _provided_bins(
    bins: Mapping[str, int],
    rows: list[tuple[str, str, str, int, np.ndarray]],
) -> dict[str, int]:
    result = {str(kind): int(width) for kind, width in bins.items()}
    if (
        "spec" in result
        and "hybrid" in result
        and result["spec"] != result["hybrid"]
    ):
        raise ValueError(
            f"bins['spec']={result['spec']} and bins['hybrid']={result['hybrid']} "
            "must be equal: rates is one array with one width"
        )
    for kind, bench, freq, phase, rates in rows:
        width = rates.shape[1]
        if kind not in result:
            raise ValueError(f"bins has no width for kind {kind!r}")
        if width != result[kind]:
            raise ValueError(
                f"series {(bench, freq, phase)} width {width} differs from "
                f"bins[{kind!r}]={result[kind]}"
            )
    return result


def _probe_width(
    probes: list[tuple[str, str, int, np.ndarray]],
    bins: Mapping[str, int],
    meta: Mapping,
) -> int:
    widths = {rates.shape[1] for *_, rates in probes}
    if len(widths) > 1:
        raise ValueError(f"probe series have inconsistent widths: {sorted(widths)}")
    derived = widths.pop() if widths else None

    provided = meta.get("probe_T")
    if provided is not None:
        probe_T = int(provided)
        if derived is not None and derived != probe_T:
            raise ValueError(
                f"probe series width {derived} differs from probe_T={probe_T}"
            )
    elif derived is not None:
        probe_T = derived
    elif "probe" in bins:
        probe_T = int(bins["probe"])
    else:
        probe_T = 0

    if "probe" in bins and int(bins["probe"]) != probe_T:
        raise ValueError(
            f"bins['probe']={bins['probe']} differs from probe_T={probe_T}"
        )
    return probe_T


def _sidecar(
    md: MachineData,
    meta: Mapping,
    bins: Mapping[str, int],
    probe_T: int,
) -> dict:
    channels = meta.get("channels")
    return {
        "schema_version": SCHEMA_VERSION,
        "machine": md.machine,
        "tag": meta.get("tag"),
        "channels": None if channels is None else list(channels),
        "bins": dict(bins),
        "probe_T": int(probe_T),
        "source": meta.get("source"),
    }


def save(path: Path, md: MachineData, meta: dict) -> None:
    """Write ``md`` to ``path`` and its sidecar atomically.

    ``path`` is the npz path; the sidecar is ``path.with_suffix(".json")``.
    Every temporary file is named ``<final path>.tmp`` and replaced with
    ``os.replace`` only after both files are complete.
    """
    path = Path(path)
    kinds = meta.get("kinds") or {}
    meta_bins = meta.get("bins")
    bins_for_kind = (
        {str(kind): int(width) for kind, width in meta_bins.items()}
        if meta_bins is not None
        else {}
    )

    rows = _data_rows(md, kinds, bins_for_kind)
    probes = _probe_rows(md)
    channel_count = _check_channel_count(rows, probes)

    if meta_bins is not None:
        bins = _provided_bins(meta_bins, rows)
    else:
        bins = _infer_bins(rows)
    probe_T = _probe_width(probes, bins, meta)

    width = bins.get("spec", bins.get("hybrid", 0))
    if rows:
        rates = np.stack([rates for *_, rates in rows]).astype(np.float32)
    else:
        rates = np.empty((0, channel_count, width), dtype=np.float32)

    if probes:
        probe_rates = np.stack([rates for *_, rates in probes]).astype(np.float32)
    else:
        probe_rates = np.empty((0, channel_count, probe_T), dtype=np.float32)

    arrays = {
        "kind": np.asarray([kind for kind, *_ in rows], dtype=str),
        "bench": np.asarray([bench for _, bench, *_ in rows], dtype=str),
        "freq": np.asarray([freq for _, _, freq, *_ in rows], dtype=str),
        "phase": np.asarray([phase for *_, phase, _ in rows], dtype=np.int64),
        "rates": rates,
        "probe_name": np.asarray([name for name, *_ in probes], dtype=str),
        "probe_freq": np.asarray([freq for _, freq, *_ in probes], dtype=str),
        "probe_phase": np.asarray(
            [phase for *_, phase, _ in probes], dtype=np.int64
        ),
        "probe_rates": probe_rates,
        "static": np.asarray(md.static),
    }
    sidecar = _sidecar(md, meta, bins, probe_T)

    json_path = path.with_suffix(".json")
    npz_tmp = Path(f"{path}.tmp")
    json_tmp = Path(f"{json_path}.tmp")
    try:
        with npz_tmp.open("wb") as handle:
            np.savez(handle, **arrays)
        json_tmp.write_text(
            json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(npz_tmp, path)
        os.replace(json_tmp, json_path)
    finally:
        npz_tmp.unlink(missing_ok=True)
        json_tmp.unlink(missing_ok=True)


def _read_sidecar(path: Path) -> dict | None:
    try:
        sidecar = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return sidecar if isinstance(sidecar, dict) else None


def _matches(sidecar: Mapping, expect: Mapping) -> bool:
    tag = expect.get("tag")
    if tag is None or sidecar.get("tag") != tag:
        return False
    if "bins" in expect:
        wanted = {str(kind): int(w) for kind, w in expect["bins"].items()}
        if sidecar.get("bins") != wanted:
            return False
    if "probe_T" in expect and sidecar.get("probe_T") != int(expect["probe_T"]):
        return False
    channels = sidecar.get("channels")
    if "channels" in expect and channels is not None:
        if list(expect["channels"]) != list(channels):
            return False
    return True


def _arrays(path: Path) -> dict[str, np.ndarray] | None:
    try:
        with np.load(path) as data:
            return {key: np.asarray(data[key]) for key in data.files}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def load(path: Path, expect: dict) -> MachineData | None:
    """Return the cached machine, or ``None`` on any miss.

    A miss is a missing npz, a missing or corrupt sidecar, a different schema
    version, or a different ``tag``/``channels``/``bins``/``probe_T``.  A hit
    restores the three-level data mapping, the probe library and ``static``.
    """
    path = Path(path)
    sidecar = _read_sidecar(path.with_suffix(".json"))
    if sidecar is None or sidecar.get("schema_version") != SCHEMA_VERSION:
        return None
    if not _matches(sidecar, expect):
        return None
    machine = sidecar.get("machine")
    if not isinstance(machine, str):
        return None

    arrays = _arrays(path)
    if arrays is None:
        return None
    try:
        kind = arrays["kind"]
        bench = arrays["bench"]
        freq = arrays["freq"]
        phase = arrays["phase"]
        rates = arrays["rates"].astype(np.float32, copy=False)
        probe_name = arrays["probe_name"]
        probe_freq = arrays["probe_freq"]
        probe_phase = arrays["probe_phase"]
        probe_rates = arrays["probe_rates"].astype(np.float32, copy=False)
        static = arrays["static"]
    except KeyError:
        return None

    rows = kind.shape[0] if kind.ndim == 1 else -1
    if rows < 0 or not (
        bench.ndim == freq.ndim == phase.ndim == 1
        and bench.shape == freq.shape == phase.shape == (rows,)
        and rates.ndim == 3
        and rates.shape[0] == rows
    ):
        return None
    probes = probe_name.shape[0] if probe_name.ndim == 1 else -1
    if probes < 0 or not (
        probe_freq.ndim == probe_phase.ndim == 1
        and probe_freq.shape == probe_phase.shape == (probes,)
        and probe_rates.ndim == 3
        and probe_rates.shape[0] == probes
    ):
        return None

    data: dict[str, dict[str, dict[int, ProgressSeries]]] = {}
    # ``kind`` is zipped for completeness; MachineData has no kind level.
    for _kind, row_bench, row_freq, row_phase, row_rates in zip(
        kind, bench, freq, phase, rates, strict=True
    ):
        data.setdefault(str(row_bench), {}).setdefault(str(row_freq), {})[
            int(row_phase)
        ] = ProgressSeries(rates=row_rates)

    probe_library: dict[str, dict[str, dict[int, ProgressSeries]]] = {}
    for name, probe_freq_value, probe_phase_value, row_rates in zip(
        probe_name, probe_freq, probe_phase, probe_rates, strict=True
    ):
        probe_library.setdefault(str(name), {}).setdefault(
            str(probe_freq_value), {}
        )[int(probe_phase_value)] = ProgressSeries(rates=row_rates)

    return MachineData(
        machine=machine,
        data=data,
        static=static,
        probe_library=probe_library,
    )
