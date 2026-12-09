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
        "bench": "probe_chase_dram_r",
        "function": "chase",
        "note": "pointer chase, 256 MB working set",
    },
    {
        "name": "indirect_dram",
        "bench": "probe_indirect_dram_r",
        "function": "indirect",
        "note": "random-index loads, DRAM",
    },
    {
        "name": "triad_dram",
        "bench": "probe_triad_dram_r",
        "function": "triad",
        "note": "stream triad, DRAM",
    },
    {
        "name": "stencil_7pt",
        "bench": "probe_stencil_7pt_r",
        "function": "stencil",
        "note": "3D 7-point stencil",
    },
    {
        "name": "store_sfence",
        "bench": "probe_store_sfence_r",
        "function": "store",
        "note": "store stream with sfence per store",
    },
    {
        "name": "tlb_4k",
        "bench": "probe_tlb_4k_r",
        "function": "tlb",
        "note": "page-stride chase, 4 KB stride",
    },
    {
        "name": "heap_random",
        "bench": "probe_heap_random_r",
        "function": "heap",
        "note": "binary heap, random keys",
    },
    {
        "name": "search_narrow",
        "bench": "probe_search_narrow_r",
        "function": "search",
        "note": "branchy search, narrow window",
    },
    {
        "name": "dispatch_entropy",
        "bench": "probe_dispatch_entropy_r",
        "function": "dispatch",
        "note": "opcode dispatch, high entropy",
    },
    {
        "name": "tt_chained",
        "bench": "probe_tt_chained_r",
        "function": "tt",
        "note": "hash-table probes, chained latency",
    },
    {
        "name": "fma_256",
        "bench": "probe_fma_256_r",
        "function": "fma",
        "note": "256-bit FMA chains",
    },
    {
        "name": "energy_div",
        "bench": "probe_energy_div_r",
        "function": "energy",
        "note": "FP energy terms, divide-bound",
    },
    {
        "name": "stream_dram",
        "bench": "probe_stream_dram_r",
        "function": "stream",
        "note": "linear read bandwidth, DRAM",
    },
    {
        "name": "copy_dram",
        "bench": "probe_copy_dram_r",
        "function": "copy",
        "note": "linear read+write bandwidth, DRAM",
    },
    {
        "name": "rand_store_dram",
        "bench": "probe_rand_store_dram_r",
        "function": "rand_store",
        "note": "random stores, DRAM",
    },
    {
        "name": "branch_50",
        "bench": "probe_branch_50_r",
        "function": "branch",
        "note": "50/50 unpredictable branch",
    },
    {
        "name": "int_chain_lcg",
        "bench": "probe_int_chain_lcg_r",
        "function": "int_chain",
        "note": "serial integer LCG chain",
    },
    {
        "name": "bitscan_pop",
        "bench": "probe_bitscan_pop_r",
        "function": "bitscan",
        "note": "popcount over an index stream",
    },
    {
        "name": "simd_int_add",
        "bench": "probe_simd_int_add_r",
        "function": "simd_int",
        "note": "vector integer add",
    },
    {
        "name": "stride_64",
        "bench": "probe_stride_64_r",
        "function": "stride",
        "note": "64-element stride gather",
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
