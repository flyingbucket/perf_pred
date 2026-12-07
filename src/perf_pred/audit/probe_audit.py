"""Probe-library audit (plan 6 section 1).

Checks three properties of the static machine-level probe library L:

* availability: every probe has a series on both machines;
* non-redundancy: no two probes sit almost on top of each other in signature
  space, using the pure-config cloud as the distance scale;
* coverage: big-program signatures are about as close to L as to the best pure
  config, so L spans the region the ranker must explain.

Run after the adapter::

    uv run python -m perf_pred.audit.probe_audit
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from perf_pred.data.corpus import (
    DST_MACHINE,
    SRC_MACHINE,
    load_corpus,
    load_pairs_corpus,
)
from perf_pred.data.dataset import load_pairs
from perf_pred.data.features import apply_signature_stats, signature, signature_stats
from perf_pred.data.prep import build_manifest
from perf_pred.data.probe_library import build_library, load_library


def _nearest(query: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(cloud[None, :, :] - query[:, None, :], axis=-1)
    return d.min(axis=1)


def audit(library_path: Path, npz_root: Path, processed: Path, out_path: Path) -> dict:
    library = (
        load_library(library_path)
        if library_path.exists()
        else build_library(library_path)
    )
    probes = library["probes"]

    pure = {
        m: load_corpus(npz_root, m, hybrid=False) for m in (SRC_MACHINE, DST_MACHINE)
    }
    big_pairs = [
        p
        for p in load_pairs(build_manifest(processed), processed, T=128)
        if p.benchmark
    ]

    big_src = [signature(p.src) for p in big_pairs]
    mean, std = signature_stats(big_src)
    stats = (mean, std)

    pure_sigs = []
    per_machine_pure = {}
    for m, corpus in pure.items():
        sigs = np.stack([signature(ps) for ps, _ in corpus.values()])
        sigs = np.stack(apply_signature_stats(list(sigs), stats))
        per_machine_pure[m] = sigs
        pure_sigs.append(sigs)

    probe_sigs: dict[str, np.ndarray] = {}
    missing: list[str] = []
    machine_gap: dict[str, float] = {}
    for probe in probes:
        bench = probe["bench"][:-2] if probe["bench"].endswith("_r") else probe["bench"]
        try:
            a = np.asarray(signature(pure[SRC_MACHINE][bench][0]))
            b = np.asarray(signature(pure[DST_MACHINE][bench][0]))
        except KeyError:
            missing.append(probe["name"])
            continue
        a_s = (a - mean) / std
        b_s = (b - mean) / std
        probe_sigs[probe["name"]] = (a_s + b_s) / 2
        machine_gap[probe["name"]] = float(np.linalg.norm(a_s - b_s))

    names = sorted(probe_sigs)
    cloud = (
        np.stack([probe_sigs[n] for n in names]) if names else np.zeros((0, len(mean)))
    )
    if len(names) > 1:
        dm = np.linalg.norm(cloud[:, None, :] - cloud[None, :, :], axis=-1)
        np.fill_diagonal(dm, np.inf)
        nearest_probe = dm.min(axis=1)
        redundant = [
            [names[i], names[int(np.argmin(dm[i]))], float(nearest_probe[i])]
            for i in range(len(names))
            if nearest_probe[i] < 1.0
        ]
    else:
        nearest_probe = np.zeros(0)
        redundant = []

    all_pure = np.concatenate(pure_sigs, axis=0)
    # distance scale of the full pure cloud
    if len(all_pure) > 1:
        sub = all_pure[:: max(1, len(all_pure) // 200)]
        dsub = np.linalg.norm(sub[:, None, :] - all_pure[None, :, :], axis=-1)
        dsub[np.arange(len(sub)), np.arange(len(sub))] = np.inf
        pure_nn = dsub.min(axis=1)
        pure_scale = float(np.median(pure_nn))
    else:
        pure_scale = 0.0

    big_std = np.stack(apply_signature_stats(big_src, stats))
    if len(names):
        d_probe = _nearest(big_std, cloud)
        d_pure = _nearest(big_std, all_pure)
        coverage_ratio = d_probe / np.maximum(d_pure, 1e-8)
    else:
        d_probe = d_pure = coverage_ratio = np.array([np.inf])

    summary = {
        "probes": len(probes),
        "available": len(names),
        "missing": missing,
        "big_pairs": len(big_pairs),
        "pure_configs_per_machine": {m: len(c) for m, c in pure.items()},
        "pure_cloud_nn_distance_median": pure_scale,
        "probe_nearest_neighbor_min": float(nearest_probe.min())
        if len(nearest_probe)
        else None,
        "redundant_pairs": redundant,
        "machine_gap_min": min(machine_gap.values()) if machine_gap else None,
        "machine_gap_mean": float(np.mean(list(machine_gap.values())))
        if machine_gap
        else None,
        "coverage_ratio_mean": float(coverage_ratio.mean()),
        "coverage_ratio_p90": float(np.percentile(coverage_ratio, 90)),
        "big_to_probe_distance_mean": float(d_probe.mean()),
        "big_to_pure_distance_mean": float(d_pure.mean()),
        "machine_gap_by_probe": machine_gap,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    root = Path("data")
    summary = audit(
        root / "demo" / "probe_library.json",
        root / "demo" / "micro_npz",
        root / "processed",
        root / "demo" / "probe_audit.json",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
