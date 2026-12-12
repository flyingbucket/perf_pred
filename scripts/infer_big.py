#!/usr/bin/env python
"""Per-benchmark inference for one ``staged_cv`` run (either model family).

Policy ``fold`` (default) is honest cross-validation: each big program is
scored with the fold checkpoint that held its benchmark out.  Policy
``stage0`` scores every program with the hybrid-pretrained model.

Example::

    uv run python scripts/infer_big.py \
        --run experiments/transformer/20261208T072451Z-end2end

Output defaults to ``experiments/infer/transformer/<run_id>/`` with
``infer.json``, ``infer.csv`` and ``infer.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from perf_pred.config import build_cfg
from perf_pred.data.dataset import pair_mask
from perf_pred.models.baselines import fit_affine, identity
from perf_pred.models.registry import get_model
from perf_pred.training.evaluation import mode_metrics
from perf_pred.training.datasets import (
    PairDataset,
    condition_vector,
    full_batch,
)
from perf_pred.training.metrics import _pred_from_series, metrics
from perf_pred.training.pipelines.staged_cv import _splits
from perf_pred.training.run_config import RunCfg
from perf_pred.training.train import _load_data

METRICS = [
    "log1p_rmse",
    "total_rate_logratio",
    "shape_kl",
]
BASELINES = ("identity", "affine")


def _fold_lookup(report: dict) -> dict[str, int]:
    """Benchmark -> fold number from a training report."""
    lookup = {}
    for rows in report["folds"].values():
        for row in rows:
            for bench in row["test_benchmarks"]:
                lookup[bench] = int(row["fold"])
    return lookup


def _load_cfg(run_dir: Path) -> RunCfg:
    params = json.loads((run_dir / "config.json").read_text())
    cfg = build_cfg(RunCfg, params)
    # Inference is scored on the host: the checkpoint is portable and the
    # reported metrics must not depend on the machine that retrains nothing.
    cfg.device = "cpu"
    cfg.num_workers = 0
    return cfg


def _load_model(spec, cfg: RunCfg, path: Path, variant_name: str, n_probes: int):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, aux = spec.load(cfg, spec.variants[variant_name], n_probes, state)
    model.eval()
    if aux is not None:
        aux.eval()
    return model, aux


def _baseline_pred(name: str, pair, cond, affine) -> SimpleNamespace:
    from perf_pred.data.schemas import Pair

    wrapped = Pair(
        src=pair.src,
        dst=pair.dst,
        cond=cond,
        benchmark=pair.benchmark,
        size=pair.size,
    )
    return identity(wrapped) if name == "identity" else affine.predict(wrapped)


def _markdown(
    rows: list[dict], modes: list[str], metrics: list[str], run_id: str
) -> str:
    columns = [c for c in [*BASELINES, *modes] if any(r["mode"] == c for r in rows)]
    programs, seen = [], set()
    for row in rows:
        key = (row["benchmark"], row["size"], row["fold"])
        if key not in seen:
            seen.add(key)
            programs.append(key)
    lookup = {
        (row["benchmark"], row["size"], row["fold"], row["mode"]): row for row in rows
    }
    lines = [
        f"# Per-benchmark inference: {run_id}",
        "",
        f"rows: {len(programs)} programs (one per big pair)",
        "",
    ]
    for metric in metrics:
        lines += [
            f"## {metric}",
            "| benchmark | size | fold | " + " | ".join(columns) + " |",
            "|---|---|---|" + "---|" * len(columns),
        ]
        for bench, size, fold in programs:
            cells = [bench, size, str(fold)]
            for mode in columns:
                row = lookup.get((bench, size, fold, mode))
                cells.append(f"{row[metric]:.4f}" if row else "")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## mean over benchmarks",
        "| mode | " + " | ".join(metrics) + " |",
        "|---|" + "---|" * len(metrics),
    ]
    for mode in columns:
        picked = [r for r in rows if r["mode"] == mode]
        if not picked:
            continue
        cells = [f"{np.mean([r[m] for r in picked]):.4f}" for m in metrics]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def infer(run_dir: Path, out_dir: Path, source: str, modes: list[str]) -> dict:
    cfg = _load_cfg(run_dir)
    spec = get_model(cfg.model)
    split = _splits(cfg, _load_data(cfg))
    report = json.loads((run_dir / "report.json").read_text())
    fold_of = _fold_lookup(report)
    cond = condition_vector()
    probes = torch.as_tensor(split["probes"], dtype=torch.float32)
    n_probes = probes.shape[0]
    affine = fit_affine(split["h_train"])

    models = {}

    def checkpoint(mode: str, fold: int) -> Path:
        name = (
            f"end2end_{mode}.pt"
            if source in ("stage0", "stage1")
            else f"fold{fold}_{mode}.pt"
        )
        return run_dir / "checkpoints" / name

    def model_for(mode: str, fold: int):
        key = (mode, fold if source == "fold" else -1)
        if key not in models:
            models[key] = _load_model(spec, cfg, checkpoint(mode, fold), mode, n_probes)
        return models[key]

    rows = []
    for pair in sorted(split["ref"], key=lambda p: (p.benchmark, p.size)):
        fold = fold_of.get(pair.benchmark, -1)
        if source == "fold" and fold < 0:
            raise SystemExit(f"no fold for benchmark {pair.benchmark!r}")
        full = full_batch(PairDataset([pair], cond, probes=probes))
        for name in BASELINES:
            pred = _baseline_pred(name, pair, cond, affine)
            row = {
                "benchmark": pair.benchmark,
                "size": pair.size,
                "fold": fold,
                "mode": name,
            }
            row.update(metrics(pred, _pred_from_series(pair.dst), pair_mask(pair.dst)))
            rows.append(row)
        for mode in modes:
            model, aux = model_for(mode, fold)
            probe_mode = spec.variants[mode].probes if mode in spec.variants else mode
            got = mode_metrics(spec, model, aux, probe_mode, full, [pair])
            rows.append(
                {
                    "benchmark": pair.benchmark,
                    "size": pair.size,
                    "fold": fold,
                    "mode": mode,
                    **got,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": str(run_dir),
        "run_id": run_dir.name,
        "checkpoint_policy": source,
        "modes": list(modes),
        "metrics": METRICS,
        "rows": rows,
    }
    (out_dir / "infer.json").write_text(json.dumps(payload, indent=2))
    with (out_dir / "infer.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["benchmark", "size", "fold", "mode", *METRICS]
        )
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "infer.md").write_text(_markdown(rows, modes, METRICS, run_dir.name))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--source", choices=("fold", "stage0", "stage1"), default="fold")
    ap.add_argument(
        "--modes",
        default=None,
        help="comma-separated variants; defaults to the model's trained variants",
    )
    args = ap.parse_args()

    run_dir = args.run.resolve()
    cfg = _load_cfg(run_dir)
    out_dir = args.out or Path("experiments/infer") / cfg.model / run_dir.name
    modes = (
        [m.strip() for m in args.modes.split(",") if m.strip()]
        if args.modes
        else list(get_model(cfg.model).trained_variants)
    )
    payload = infer(run_dir, out_dir, args.source, modes)
    print(f"wrote {len(payload['rows'])} rows to {out_dir}")


if __name__ == "__main__":
    main()
