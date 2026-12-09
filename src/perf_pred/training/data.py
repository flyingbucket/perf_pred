"""Shared data loading for every training pipeline.

The ``data`` package does not know about torch or run configs.  This module is
the one place that turns a ``RunCfg`` into the in-memory corpora a pipeline
needs: hybrid pairs, big pairs, the probe bank and the probe library.

Pipelines differ in which big sizes they read and how strictly a run must
cover a progress bin, so both are parameters here rather than policy:

- ``sizes`` selects the manifest sizes.
- ``gate_bins`` feeds the quality gate; ``None`` keeps the fixed row gate.
- ``width_bins`` selects the progress width of each pair; ``None`` uses
  ``cfg.bins``.
"""

from __future__ import annotations

from perf_pred.data.corpus import (
    DST_MACHINE,
    load_pairs_corpus,
    load_probe_bank,
)
from perf_pred.data.dataset import load_pairs
from perf_pred.data.prep import build_manifest
from perf_pred.data.probe_library import build_library, load_library
from perf_pred.data.schemas import SeriesPair

DEFAULT_SIZES = ("ref", "test")


def _plan(pair: SeriesPair) -> list[tuple[int, tuple[int, ...]]]:
    comp = pair.src_meta.get("composition") or {}
    return [(s["fn"], tuple(s["params"])) for s in comp.get("segments", [])]


def check_plans(pairs: list[SeriesPair]) -> None:
    """Refuse to train if the two machines executed different segment plans."""
    bad = []
    for p in pairs:
        swapped = SeriesPair(
            src=p.dst,
            dst=p.src,
            bench=p.bench,
            src_meta=p.dst_meta,
            dst_meta=p.src_meta,
        )
        if _plan(p) != _plan(swapped):
            bad.append(p.bench)
    if bad:
        raise SystemExit(
            f"{len(bad)} hybrid pairs have mismatched segment plans across machines "
            f"(e.g. {bad[:3]}); re-collect with the fixed binary before training"
        )


def load_data(
    cfg,
    *,
    sizes: tuple[str, ...] = DEFAULT_SIZES,
    gate_bins: dict[str, int] | None = None,
    width_bins: dict[str, int] | None = None,
) -> dict:
    """Load hybrid pairs, big pairs, probe bank and library for one run."""
    library = (
        load_library(cfg.library)
        if cfg.library.exists()
        else build_library(cfg.library)
    )
    probes, missing = load_probe_bank(
        cfg.npz, library, DST_MACHINE, T_m=cfg.bins["probe"]
    )
    hybrid = load_pairs_corpus(cfg.npz, hybrid=True, T=cfg.bins["hybrid"])
    if not hybrid:
        raise SystemExit("no hybrid pairs; run the hybrid adapter for both machines")
    check_plans(hybrid)
    manifest = build_manifest(
        cfg.processed,
        sizes=sizes,
        bins=gate_bins,
        min_rows_per_bin=cfg.min_rows_per_bin,
    )
    width = cfg.bins if width_bins is None else width_bins
    big = [p for p in load_pairs(manifest, cfg.processed, bins=width) if p.benchmark]
    return {
        "hybrid": hybrid,
        "big": big,
        "probes": probes,
        "library": library,
        "probe_missing": missing,
    }
