"""Loading of adapter npz corpora into paired progress series."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perf_pred.data.reparam import ProgressSeries

SRC_MACHINE = "magi_tp"
DST_MACHINE = "magi_desktop"


@dataclass
class SeriesPair:
    src: ProgressSeries
    dst: ProgressSeries
    bench: str
    src_meta: dict
    dst_meta: dict

    @property
    def shares(self) -> dict[str, float]:
        return (self.src_meta.get("shares") or {})


def load_series(path: Path, T: int = 32) -> tuple[ProgressSeries, dict]:
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    suffix = "" if T == 32 or f"rates{T}" not in z else str(T)
    ps = ProgressSeries(
        rates=np.asarray(z[f"rates{suffix}"], dtype=np.float64),
        durations=np.asarray(z[f"durations{suffix}"], dtype=np.float64),
        i_total=float(meta.get("i_total") or 1.0),
        coverage=np.asarray(z[f"coverage{suffix}"], dtype=np.float64),
        meta=meta,
    )
    return ps, meta


def load_corpus(npz_root: Path, machine: str, hybrid: bool) -> dict[str, tuple[ProgressSeries, dict]]:
    out = {}
    pattern = "hybrid_cfg*.npz" if hybrid else "*_cfg*.npz"
    for f in sorted((npz_root / machine).glob(pattern)):
        out[f.stem] = load_series(f, T=128)
    return out


def load_pairs_corpus(
    npz_root: Path, hybrid: bool, src_machine: str = SRC_MACHINE, dst_machine: str = DST_MACHINE
) -> list[SeriesPair]:
    src = load_corpus(npz_root, src_machine, hybrid)
    dst = load_corpus(npz_root, dst_machine, hybrid)
    pairs = []
    for bench in sorted(set(src) & set(dst)):
        s, sm = src[bench]
        d, dm = dst[bench]
        pairs.append(SeriesPair(src=s, dst=d, bench=bench, src_meta=sm, dst_meta=dm))
    return pairs


def load_probe_bank(
    npz_root: Path, library: dict, machine: str, T_m: int = 32
) -> tuple[np.ndarray, list[str]]:
    """(L, 7, T_m) log1p target-machine probe rates plus missing probe names.

    The probe bank goes through the same MicroEncoder as auxiliary micro
    series, so it must use the same rate transform as model_input(): raw
    counters reach 1e10 and overflow the encoder otherwise.
    """
    bank = np.zeros((library["n"], 7, T_m), dtype=np.float64)
    missing = []
    for i, probe in enumerate(library["probes"]):
        stem = probe["bench"][:-2] if probe["bench"].endswith("_r") else probe["bench"]
        path = npz_root / machine / f"{stem}.npz"
        if not path.exists():
            missing.append(probe["name"])
            continue
        ps, _ = load_series(path)
        bank[i] = np.log1p(ps.rates)
    return bank, missing
