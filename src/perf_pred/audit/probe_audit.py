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

from perf_pred.data.corpus import DST_MACHINE, SRC_MACHINE
from perf_pred.data.dataset import load_pairs
from perf_pred.data.features import apply_signature_stats, signature, signature_stats
from perf_pred.data.npz_io import read_progress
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

    big_pairs = [
        p
        for p in load_pairs(build_manifest(processed), processed, T=128)
        if p.benchmark
    ]

    big_src = [signature(p.src) for p in big_pairs]
    mean, std = signature_stats(big_src)
    stats = (mean, std)

    # Probes are their own corpus now: one collected single-kernel npz per
    # probe, loaded directly instead of picking rows out of a pure grid.
    probe_series: dict[str, dict[str, object]] = {}
    for m in (SRC_MACHINE, DST_MACHINE):
        series = {}
        for probe in probes:
            bench = probe["bench"]
            stem = bench.removesuffix("_r")
            path = npz_root / m / f"{stem}.npz"
            if path.exists():
                series[stem] = read_progress(path, T=32)[0]
        probe_series[m] = series

    probe_sigs: dict[str, np.ndarray] = {}
    missing: list[str] = []
    machine_gap: dict[str, float] = {}
    for probe in probes:
        bench = probe["bench"].removesuffix("_r")
        try:
            a = np.asarray(signature(probe_series[SRC_MACHINE][bench]))
            b = np.asarray(signature(probe_series[DST_MACHINE][bench]))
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

    # The probe cloud is the reference scale now that the pure grid is gone.
    all_pure = cloud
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
        "pure_configs_per_machine": {m: len(c) for m, c in probe_series.items()},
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
