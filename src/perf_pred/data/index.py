"""Walk the collection tree and register every CSV as a structured file.

One file maps to ``(machine, kind, bench, freq, phase)`` plus provenance
(``path``, ``host``, ``cpu``, ``scheme``).  ``machine`` is ``<host>_cpu<k>``
when the host has several cpu groups, and plain ``<host>`` when it has one.
``phase`` is the file phase shifted by the scheme's append-only base.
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

KINDS: dict[str, str] = {
    "spec_2017": "spec",
    "spec_2026": "spec",
    "dacapo_c1": "spec",
    "dacapo_c2": "spec",
    "hybrid": "hybrid",
    "probe": "probe",
}

FILE_RE = re.compile(
    r"^aligned_(?:spec|dacapo|hybrid|probe)_(?P<body>.+)_phase(?P<phase>\d+)\.csv$"
)
SPEC_INPUT_RE = re.compile(
    r"^aligned_spec_(?P<body>.+)_(?P<size>train|test|ref(?P<invocation>\d+))\.csv$"
)
CPU_RE = re.compile(r"^(?P<stem>.+)_cpu(?P<cpu>\d+)$")
FREQ_RE = re.compile(r"^\d+\.\d+GHz$")


@dataclass(frozen=True, order=True)
class ParsedFile:
    """One collection CSV keyed by ``(machine, kind, bench, freq, phase)``."""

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
    """Parse one path below ``root``; return ``None`` if it is not a CSV."""
    try:
        host, scheme, _freq_dir, name = path.relative_to(root).parts
    except ValueError:
        return None
    if scheme not in KINDS:
        return None
    match = FILE_RE.match(name)
    if match is None:
        match = SPEC_INPUT_RE.match(name) if scheme == "spec_2017" else None
        if match is None:
            return None
        # Nonnegative phases identify ref invocations on both Magi and PerfCount.
        phase = (
            int(match["invocation"])
            if match["invocation"]
            else {"train": -2, "test": -1}[match["size"]]
        )
    else:
        phase = PHASE_BASE.get(scheme, 0) + int(match["phase"])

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
        phase=phase,
    )


def scan(root: Path) -> list[ParsedFile]:
    """Walk ``root``, parse every CSV, reject duplicate keys, sort the result."""
    parsed = [
        file
        for path in Path(root).glob("*/*/*/aligned_*.csv")
        if (file := parse_path(root, path)) is not None
    ]
    parsed.sort()

    seen: dict[tuple[str, str, str, str, int], ParsedFile] = {}
    for file in parsed:
        key = (file.machine, file.kind, file.bench, file.freq, file.phase)
        if key in seen:
            raise ValueError(f"duplicate key {key}: {seen[key].path} and {file.path}")
        seen[key] = file

    cpus: dict[str, set[int | None]] = {}
    for file in parsed:
        cpus.setdefault(file.host, set()).add(file.cpu)
    single_cpu = {host for host, values in cpus.items() if len(values) == 1}
    return [
        replace(file, machine=file.host) if file.host in single_cpu else file
        for file in parsed
    ]
