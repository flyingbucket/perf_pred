"""Probe library schema and selection helpers.

The authoritative library is now *measured*: ``micro_adapter.build_probe_npz``
writes ``probe_library.json`` from the single-kernel probe runs that were
actually collected.  ``PROBE_SPECS`` is only a legacy fallback used when no
collected library exists; it no longer selects rows out of a pure micro grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from perf_pred.data.schemas import ProbeLibraryDoc, ProbeSpec

# Probe library: one entry per named single-axis working point.  Every hybrid
# stress function has at least one probe so composition shares can be mapped
# onto library weights during ranker pretraining.
PROBE_SPECS: list[ProbeSpec] = [
    {
        "name": "chase_dram",
        "bench": "chase_cfg021_r",
        "function": "chase",
        "note": "pointer chase, 256 MB working set",
    },
    {
        "name": "chase_llc",
        "bench": "chase_cfg015_r",
        "function": "chase",
        "note": "pointer chase, 16 MB working set",
    },
    {
        "name": "indirect_random",
        "bench": "indirect_rmw_cfg024_r",
        "function": "indirect",
        "note": "independent random loads",
    },
    {
        "name": "triad_dram",
        "bench": "stream_triad_cfg093_r",
        "function": "triad",
        "note": "stream triad, 256 MB working set",
    },
    {
        "name": "stencil_7pt",
        "bench": "stencil_3d_cfg096_r",
        "function": "stencil",
        "note": "3D 7-point stencil, D=64",
    },
    {
        "name": "chase_l2",
        "bench": "chase_cfg006_r",
        "function": "chase",
        "note": "pointer chase, 256 KB working set",
    },
    {
        "name": "store_sfence",
        "bench": "store_buffer_cfg105_r",
        "function": "store",
        "note": "store stream with sfence per store",
    },
    {
        "name": "tlb_4k",
        "bench": "tlb_walk_cfg112_r",
        "function": "tlb",
        "note": "page-stride chase, 4 KB stride",
    },
    {
        "name": "tlb_huge_stride",
        "bench": "tlb_walk_cfg118_r",
        "function": "tlb",
        "note": "page-stride chase, 16 MB stride",
    },
    {
        "name": "heap_random",
        "bench": "heap_sift_cfg124_r",
        "function": "heap",
        "note": "binary heap, random keys",
    },
    {
        "name": "branch_predictable",
        "bench": "branchy_search_cfg155_r",
        "function": "search",
        "note": "search tree, narrow alpha-beta window",
    },
    {
        "name": "branch_unpredictable",
        "bench": "branchy_search_cfg165_r",
        "function": "search",
        "note": "search tree, full window",
    },
    {
        "name": "dispatch_entropy",
        "bench": "op_dispatch_cfg174_r",
        "function": "dispatch",
        "note": "opcode dispatch, high entropy",
    },
    {
        "name": "tt_chained",
        "bench": "tt_probe_cfg190_r",
        "function": "tt",
        "note": "hash-table probes, chained latency",
    },
    {
        "name": "fma_256",
        "bench": "fp_width_fma_cfg244_r",
        "function": "fma",
        "note": "256-bit FMA chains",
    },
    {
        "name": "energy_div",
        "bench": "energy_fp_cfg250_r",
        "function": "energy",
        "note": "FP energy terms, divide-bound",
    },
]


def build_library(
    out_path: Path, probes: list[ProbeSpec] | None = None
) -> ProbeLibraryDoc:
    probes = probes or PROBE_SPECS
    doc: ProbeLibraryDoc = {
        "version": 1,
        "probes": probes,
        "functions": sorted({p["function"] for p in probes if "function" in p}),
        "n": len(probes),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2))
    return doc


def load_library(path: Path) -> ProbeLibraryDoc:
    return json.loads(path.read_text())


def function_probe_map(library: ProbeLibraryDoc) -> dict[str, list[int]]:
    """Stress-function name -> probe indices that measure it."""
    out: dict[str, list[int]] = {}
    for i, p in enumerate(library["probes"]):
        fn = p.get("function")
        if fn:
            out.setdefault(fn, []).append(i)
    return out


def composition_target(
    shares: dict[str, float], library: ProbeLibraryDoc
) -> np.ndarray:
    """Composition time shares -> distribution over probe indices.

    Segments whose stress function has no probe are dropped and the rest are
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
