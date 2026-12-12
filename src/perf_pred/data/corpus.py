"""Loading of adapter npz corpora into paired progress series.

Input: ``data/demo/micro_npz/<machine>/*.npz`` written by ``micro_adapter``.
Output: ``schemas.ProgressSeries``, ``schemas.SeriesPair``, and ``ProbeBank``.

All on-disk key knowledge lives in ``npz_io``; this module is a pure loader.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from perf_pred.data.npz_io import read_progress
from perf_pred.data.schemas import (
    FloatArray,
    ProbeBank,
    ProbeLibraryDoc,
    ProgressSeries,
    SeriesPair,
)

SRC_MACHINE = "magi_tp"
DST_MACHINE = "magi_desktop"


def load_series(path: Path, T: int = 32) -> tuple[ProgressSeries, dict]:
    """Read one npz progress series (compatibility wrapper)."""
    return read_progress(path, T)


def load_corpus(
    npz_root: Path, machine: str, hybrid: bool, T: int = 128
) -> dict[str, tuple[ProgressSeries, dict]]:
    out = {}
    pattern = "hybrid_cfg*.npz" if hybrid else "*_cfg*.npz"
    for f in sorted((npz_root / machine).glob(pattern)):
        out[f.stem] = read_progress(f, T=T)
    return out


def load_pairs_corpus(
    npz_root: Path,
    hybrid: bool,
    src_machine: str = SRC_MACHINE,
    dst_machine: str = DST_MACHINE,
    T: int = 128,
) -> list[SeriesPair]:
    src = load_corpus(npz_root, src_machine, hybrid, T=T)
    dst = load_corpus(npz_root, dst_machine, hybrid, T=T)
    pairs = []
    for bench in sorted(set(src) & set(dst)):
        s, sm = src[bench]
        d, dm = dst[bench]
        pairs.append(SeriesPair(src=s, dst=d, bench=bench, src_meta=sm, dst_meta=dm))
    return pairs


def load_probe_bank(
    npz_root: Path, library: ProbeLibraryDoc, machine: str, T_m: int = 32
) -> ProbeBank:
    """(L, C, T_m) log1p per-instruction probe rates plus missing probe names.

    The probe bank goes through the same MicroEncoder as auxiliary micro
    series, so it must use the same rate transform as model_input(): raw
    counters reach 1e10 and overflow the encoder otherwise.
    """
    bank: FloatArray = np.zeros((library["n"], len(CHANNELS), T_m), dtype=np.float64)
    missing = []
    for i, probe in enumerate(library["probes"]):
        stem = probe["bench"][:-2] if probe["bench"].endswith("_r") else probe["bench"]
        path = npz_root / machine / f"{stem}.npz"
        if not path.exists():
            missing.append(probe["name"])
            continue
        ps, _ = read_progress(path, T=T_m)
        bank[i] = np.log1p(ps.rates)
    return ProbeBank(bank, missing)
