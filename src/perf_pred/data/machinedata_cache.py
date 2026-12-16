"""Lean npz cache for ``MachineData``: tag, fingerprint, atomic save, load.

One cache entry is two files::

    <CACHE_ROOT>/machine_data/<machine>/<tag>.npz
    <CACHE_ROOT>/machine_data/<machine>/<tag>.json

The sidecar records the cache identity (tag, channels, bins, probe width).  The
npz holds one flat row per ``(bench, freq, phase)`` and per probe triple.  The
cache checks only tag, identity fields and array lengths; it never re-derives
``bins`` from the arrays.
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
from perf_pred.data.schemas import (
    MachineData,
    ProbeLibrary,
    ProgressSeries,
    SeriesTree,
)

SCHEMA_VERSION = 2
"""Sidecar schema version; any other value makes ``load`` miss."""


def cache_tag(
    channels: Sequence[str],
    bins: Mapping[str, int],
    probe_T: int,
    fingerprint: str,
    max_missing_frac: float,
) -> str:
    """Hash the cache identity: channels, bins, probe width, threshold, source."""
    payload = json.dumps(
        {
            "channels": list(channels),
            "bins": {str(kind): int(width) for kind, width in bins.items()},
            "probe_T": int(probe_T),
            "max_missing_frac": float(max_missing_frac),
            "fingerprint": fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def fingerprint(files: Sequence[ParsedFile], extra: Sequence[Path] = ()) -> str:
    """Hash each file's path, size and mtime, then any extra file's."""
    digest = hashlib.sha1()
    for file in files:
        stat = file.path.stat()
        digest.update(f"{file.path}\x00{stat.st_size}\x00{stat.st_mtime_ns}\n".encode())
    for path in extra:
        path = Path(path)
        stat = path.stat()
        digest.update(f"{path}\x00{stat.st_size}\x00{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _rows(tree: SeriesTree) -> list[tuple[str, str, int, float, np.ndarray]]:
    """Flatten one tree into sorted ``(name, freq, phase, instructions, rates)``."""
    return sorted(
        (
            (
                name,
                freq,
                int(phase),
                float(series.instructions),
                np.asarray(series.rates),
            )
            for name, freqs in tree.items()
            for freq, phases in freqs.items()
            for phase, series in phases.items()
        ),
        key=lambda row: row[:3],
    )


def _tree(
    rows: list[tuple[str, str, int, float, np.ndarray]],
) -> SeriesTree:
    tree: SeriesTree = {}
    for name, freq, phase, instructions, rates in rows:
        tree.setdefault(name, {}).setdefault(freq, {})[phase] = ProgressSeries(
            rates, instructions
        )
    return tree


def _width(rows: list[tuple], label: str) -> int:
    widths = {rates.shape[1] for *_, rates in rows}
    if len(widths) > 1:
        raise ValueError(f"{label} rows have inconsistent widths: {sorted(widths)}")
    return widths.pop() if widths else 0


def _channel_count(rows: list[tuple], probes: list[tuple], expected: int) -> int:
    counts = {rates.shape[0] for *_, rates in rows + probes}
    if len(counts) > 1:
        raise ValueError(f"series have inconsistent channel counts: {sorted(counts)}")
    count = counts.pop() if counts else expected
    if count != expected:
        raise ValueError(
            f"series have {count} channel(s), but channels lists {expected}"
        )
    return count


def _sidecar(md: MachineData, meta: Mapping) -> dict:
    channels = meta.get("channels") or ()
    return {
        "schema_version": SCHEMA_VERSION,
        "machine": md.machine,
        "tag": meta.get("tag"),
        "channels": [str(name) for name in channels],
        "bins": {
            str(kind): int(width) for kind, width in (meta.get("bins") or {}).items()
        },
        "probe_T": int(meta.get("probe_T") or 0),
        "max_missing_frac": float(meta.get("max_missing_frac") or 0.0),
        "source": meta.get("source"),
    }


def save(path: Path, md: MachineData, meta: Mapping) -> None:
    """Write ``md`` and its sidecar atomically.

    ``path`` is the npz path; the sidecar is ``path.with_suffix(".json")``.
    Both files are written to ``<path>.tmp`` and renamed with ``os.replace``,
    so a reader never sees a half-written entry.
    """
    path = Path(path)
    sidecar = _sidecar(md, meta)
    rows = _rows(md.data)
    probes = _rows(md.probe_library.series)

    width = _width(rows, "data")
    probe_T = _width(probes, "probe")
    if probe_T and sidecar["probe_T"] and probe_T != sidecar["probe_T"]:
        raise ValueError(
            f"probe rows are {probe_T} bins wide, but probe_T is {sidecar['probe_T']}"
        )
    bins = sidecar["bins"]
    if row_bins := {bins[kind] for kind in ("spec", "hybrid") if kind in bins}:
        if len(row_bins) > 1:
            raise ValueError(f"bins['spec'] and bins['hybrid'] differ: {bins}")
        if width and width != row_bins.pop():
            raise ValueError(f"data rows are {width} bins wide, but bins say {bins}")

    count = _channel_count(rows, probes, len(sidecar["channels"]))
    stacked = np.asarray([rates for *_, rates in rows], dtype=np.float32)
    stacked = stacked.reshape(len(rows), count, width)
    stacked_probes = np.asarray(
        [rates for *_, rates in probes], dtype=np.float32
    ).reshape(len(probes), count, probe_T)

    json_path = path.with_suffix(".json")
    npz_tmp = path.with_name(f"{path.name}.tmp")
    json_tmp = json_path.with_name(f"{json_path.name}.tmp")
    try:
        with npz_tmp.open("wb") as handle:
            np.savez(
                handle,
                data_bench=np.asarray([bench for bench, *_ in rows]),
                data_freq=np.asarray([freq for _, freq, *_ in rows]),
                data_phase=np.asarray(
                    [phase for *_, phase, _, _ in rows], dtype=np.int64
                ),
                data_instructions=np.asarray(
                    [instructions for *_, instructions, _ in rows], dtype=np.float64
                ),
                data_rates=stacked,
                probe_name=np.asarray([name for name, *_ in probes]),
                probe_freq=np.asarray([freq for _, freq, *_ in probes]),
                probe_phase=np.asarray(
                    [phase for *_, phase, _, _ in probes], dtype=np.int64
                ),
                probe_instructions=np.asarray(
                    [instructions for *_, instructions, _ in probes], dtype=np.float64
                ),
                probe_rates=stacked_probes,
                static=np.asarray(md.static, dtype=np.float64),
            )
        json_tmp.write_text(
            json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
    channels = sidecar.get("channels")
    if not isinstance(channels, list):
        return False
    if "channels" in expect and [str(name) for name in expect["channels"]] != channels:
        return False
    if "bins" in expect:
        wanted = {str(kind): int(w) for kind, w in expect["bins"].items()}
        if sidecar.get("bins") != wanted:
            return False
    if "probe_T" in expect and sidecar.get("probe_T") != int(expect["probe_T"]):
        return False
    return "max_missing_frac" not in expect or sidecar.get("max_missing_frac") == float(
        expect["max_missing_frac"]
    )


def _arrays(path: Path) -> dict[str, np.ndarray] | None:
    try:
        with np.load(path) as data:
            return {key: np.asarray(data[key]) for key in data.files}
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def _flat_rows(
    arrays: Mapping[str, np.ndarray],
    name_key: str,
    freq_key: str,
    phase_key: str,
    instructions_key: str,
    rates_key: str,
) -> list[tuple[str, str, int, float, np.ndarray]] | None:
    """Validate one flat group and return ``(name, freq, phase, instructions, rates)``."""
    name = arrays[name_key]
    freq = arrays[freq_key]
    phase = arrays[phase_key]
    instructions = arrays[instructions_key]
    rates = arrays[rates_key]
    if not (
        name.ndim == freq.ndim == phase.ndim == instructions.ndim == 1
        and name.shape == freq.shape == phase.shape == instructions.shape
        and rates.ndim == 3
        and rates.shape[0] == name.shape[0]
    ):
        return None
    return [
        (str(a), str(b), int(c), float(d), row)
        for a, b, c, d, row in zip(name, freq, phase, instructions, rates, strict=True)
    ]


def load(path: Path, expect: Mapping) -> MachineData | None:
    """Return the cached machine, or ``None`` on any miss.

    A miss is a missing npz, a missing or corrupt sidecar, a different schema
    version, a disagreeing tag/channels/bins/probe width, mismatched array
    lengths, or a static vector the schema rejects.  No exception escapes.
    """
    path = Path(path)
    sidecar = _read_sidecar(path.with_suffix(".json"))
    if sidecar is None or sidecar.get("schema_version") != SCHEMA_VERSION:
        return None
    if not _matches(sidecar, expect):
        return None
    machine = sidecar.get("machine")
    if not isinstance(machine, str) or not machine:
        return None

    arrays = _arrays(path)
    if arrays is None:
        return None
    try:
        rows = _flat_rows(
            arrays,
            "data_bench",
            "data_freq",
            "data_phase",
            "data_instructions",
            "data_rates",
        )
        probes = _flat_rows(
            arrays,
            "probe_name",
            "probe_freq",
            "probe_phase",
            "probe_instructions",
            "probe_rates",
        )
    except KeyError:
        return None
    if rows is None or probes is None:
        return None
    channel_count = len(sidecar["channels"])
    if any(rates.shape[0] != channel_count for *_, rates in rows + probes):
        return None

    data = _tree(rows)
    series = _tree(probes)

    try:
        return MachineData(
            machine=machine,
            data=data,
            static=arrays["static"],
            probe_library=ProbeLibrary(series),
        )
    except (KeyError, ValueError):
        return None
