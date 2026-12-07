"""Program signature and probe-library selection (plan 6 sections 1-2).

A signature is a fixed-order 16-dimensional descriptor of a progress series:
per-channel mean and spread of log1p rates plus log-duration mean and spread.
The ranker consumes the *source* machine signature and emits soft weights over
the machine-level probe library L.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from perf_pred.data.reparam import ProgressSeries

SIGNATURE_FEATURES = [f"mean_rate_{i}" for i in range(7)] + [
    f"std_rate_{i}" for i in range(7)
] + ["mean_log_dur", "std_log_dur"]
SIGNATURE_DIM = len(SIGNATURE_FEATURES)


def signature(ps: ProgressSeries) -> np.ndarray:
    """(16,) descriptor of one program's execution shape."""
    x = np.log1p(ps.rates)
    return np.concatenate(
        [x.mean(axis=1), x.std(axis=1), [np.log(ps.durations).mean(), np.log(ps.durations).std()]]
    ).astype(np.float64)


def signature_stats(sigs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack(sigs)
    return x.mean(axis=0), x.std(axis=0) + 1e-8


def apply_signature_stats(sigs: list[np.ndarray], stats: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
    mean, std = stats
    return [(s - mean) / std for s in sigs]


# Probe library: one entry per named single-axis working point.  Every hybrid
# stress function has at least one probe so composition shares can be mapped
# onto library weights during ranker pretraining.
PROBE_SPECS = [
    {"name": "chase_dram", "bench": "chase_cfg021_r", "function": "chase",
     "note": "pointer chase, 256 MB working set"},
    {"name": "chase_llc", "bench": "chase_cfg015_r", "function": "chase",
     "note": "pointer chase, 16 MB working set"},
    {"name": "indirect_random", "bench": "indirect_rmw_cfg024_r", "function": "indirect",
     "note": "independent random loads"},
    {"name": "triad_dram", "bench": "stream_triad_cfg093_r", "function": "triad",
     "note": "stream triad, 256 MB working set"},
    {"name": "stencil_7pt", "bench": "stencil_3d_cfg096_r", "function": "stencil",
     "note": "3D 7-point stencil, D=64"},
    {"name": "chase_l2", "bench": "chase_cfg006_r", "function": "chase",
     "note": "pointer chase, 256 KB working set"},
    {"name": "store_sfence", "bench": "store_buffer_cfg105_r", "function": "store",
     "note": "store stream with sfence per store"},
    {"name": "tlb_4k", "bench": "tlb_walk_cfg112_r", "function": "tlb",
     "note": "page-stride chase, 4 KB stride"},
    {"name": "tlb_huge_stride", "bench": "tlb_walk_cfg118_r", "function": "tlb",
     "note": "page-stride chase, 16 MB stride"},
    {"name": "heap_random", "bench": "heap_sift_cfg124_r", "function": "heap",
     "note": "binary heap, random keys"},
    {"name": "branch_predictable", "bench": "branchy_search_cfg155_r", "function": "search",
     "note": "search tree, narrow alpha-beta window"},
    {"name": "branch_unpredictable", "bench": "branchy_search_cfg165_r", "function": "search",
     "note": "search tree, full window"},
    {"name": "dispatch_entropy", "bench": "op_dispatch_cfg174_r", "function": "dispatch",
     "note": "opcode dispatch, high entropy"},
    {"name": "tt_chained", "bench": "tt_probe_cfg190_r", "function": "tt",
     "note": "hash-table probes, chained latency"},
    {"name": "fma_256", "bench": "fp_width_fma_cfg244_r", "function": "fma",
     "note": "256-bit FMA chains"},
    {"name": "energy_div", "bench": "energy_fp_cfg250_r", "function": "energy",
     "note": "FP energy terms, divide-bound"},
]


def build_library(out_path: Path, probes: list[dict] | None = None) -> dict:
    probes = probes or PROBE_SPECS
    doc = {
        "version": 1,
        "probes": probes,
        "functions": sorted({p["function"] for p in probes}),
        "n": len(probes),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2))
    return doc


def load_library(path: Path) -> dict:
    return json.loads(path.read_text())


def function_probe_map(library: dict) -> dict[str, list[int]]:
    """Stress-function name -> probe indices that measure it."""
    out: dict[str, list[int]] = {}
    for i, p in enumerate(library["probes"]):
        out.setdefault(p["function"], []).append(i)
    return out


def composition_target(shares: dict[str, float], library: dict) -> np.ndarray:
    """Composition time shares -> distribution over probe indices.

    Segments whose stress function has no probe are dropped and the rest is
    renormalized; idle is never a probe.  Probes of one function split that
    function's share uniformly.
    """
    fmap = function_probe_map(library)
    w = np.zeros(library["n"], dtype=np.float64)
    for fn, share in shares.items():
        idxs = fmap.get(fn)
        if not idxs:
            continue
        for i in idxs:
            w[i] += share / len(idxs)
    total = w.sum()
    return w / total if total > 0 else np.full(library["n"], 1.0 / library["n"])
