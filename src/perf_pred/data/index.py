"""Parsed index of the collection tree: one record per ``perf stat`` CSV.

The corpus under ``data/PerfCount_processed`` has one directory shape for every
host, ``<root>/<host>/<scheme>/<scheme>_<freq>ghz/``, and two file-name shapes
below it:

- PerfCount hosts: ``aligned_spec_500.perlbench_r_1.0GHz_cpu16_phase0.csv``
- magi hosts: ``aligned_spec_500.perlbench_r_4.2GHz_phase1.csv``

``machine`` is ``<host>_cpu<k>`` when the file name carries a cpu suffix, and
``<host>`` otherwise. A suffix is only kept when it distinguishes something:
``scan`` collapses ``machine`` back to ``host`` for every host that has exactly
one distinct cpu value across the whole tree (``arm_desktop`` counts as one
machine, not ``arm_desktop_cpu0``); hosts with several cpu groups keep the
suffix (``x86_desktop_heterogeneous_cpu0`` and ``_cpu16``).

``phase`` is the file phase plus ``PHASE_BASE[scheme]``, so the train, test and
reference blocks of a scheme never share a phase id. ``scan`` rejects two paths
that produce the same ``(machine, kind, bench, freq, phase)`` key instead of
silently keeping one of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

PHASE_BASE: dict[str, int] = {
    "spec_2017": 0,
    "spec_2026": 3,
    "dacapo_c1": 6,
    "dacapo_c2": 7,
}
"""First phase id of each scheme (train/test/ref blocks of the split)."""

KINDS: dict[str, str] = {
    "spec_2017": "spec",
    "spec_2026": "spec",
    "dacapo_c1": "spec",
    "dacapo_c2": "spec",
    "hybrid": "hybrid",
    "probe": "probe",
}
"""Workload kind per scheme; dacapo programs are scored as spec workloads."""

FILE_RE = re.compile(
    r"^aligned_(?:spec|dacapo|hybrid|probe)_(?P<body>.+)_phase(?P<phase>\d+)\.csv$"
)
"""Both file-name shapes; ``body`` is ``<bench>_<freq>[_cpu<k>]``."""

CPU_RE = re.compile(r"^(?P<stem>.+)_cpu(?P<cpu>\d+)$")
"""Optional cpu suffix of a PerfCount file, stripped from ``body``."""

FREQ_RE = re.compile(r"^\d+\.\d+GHz$")
"""Label shape of a real clock frequency."""


@dataclass(frozen=True, order=True)
class ParsedFile:
    """One collection file, keyed by ``(machine, kind, bench, freq, phase)``."""

    path: Path
    machine: str
    host: str
    cpu: int | None
    kind: str
    scheme: str
    bench: str
    freq: str
    phase: int


def parse_path(root: Path, path: Path) -> ParsedFile | None:
    """Parse ``path`` relative to ``root``, or return ``None`` if it is not a CSV."""
    try:
        host, scheme, _, name = path.relative_to(root).parts
    except ValueError:
        return None
    if scheme not in KINDS:
        return None
    match = FILE_RE.match(name)
    if match is None:
        return None
    body = match["body"]
    cpu = None
    cpu_match = CPU_RE.match(body)
    if cpu_match is not None:
        body = cpu_match["stem"]
        cpu = cpu_match["cpu"]
    bench, _, freq = body.rpartition("_")
    if not bench:
        return None
    if FREQ_RE.match(freq) is None:
        raise ValueError(f"freq {freq!r} in {path} is not a <n>.<m>GHz label")
    return ParsedFile(
        path=path,
        machine=f"{host}_cpu{cpu}" if cpu is not None else host,
        host=host,
        cpu=int(cpu) if cpu is not None else None,
        kind=KINDS[scheme],
        scheme=scheme,
        bench=bench,
        freq=freq,
        phase=PHASE_BASE.get(scheme, 0) + int(match["phase"]),
    )


def scan(root: Path) -> list[ParsedFile]:
    """Parse every CSV below ``root``, sorted, single-cpu hosts collapsed."""
    parsed = [
        file
        for path in sorted(root.rglob("*.csv"))
        if (file := parse_path(root, path)) is not None
    ]
    parsed.sort()

    seen: dict[tuple[str, str, str, str, int], ParsedFile] = {}
    for file in parsed:
        key = (file.machine, file.kind, file.bench, file.freq, file.phase)
        if key in seen:
            raise ValueError(
                f"duplicate key {key}: {seen[key].path} and {file.path}"
            )
        seen[key] = file

    cpus: dict[str, set[int | None]] = {}
    for file in parsed:
        cpus.setdefault(file.host, set()).add(file.cpu)
    single_cpu = {host for host, values in cpus.items() if len(values) == 1}
    return [
        replace(file, machine=file.host) if file.host in single_cpu else file
        for file in parsed
    ]
