"""Single training entry.

This module owns parsing, run-directory setup, model/pipeline routing and
report writing.  Training itself lives in ``perf_pred.training.pipelines``;
model mechanics live in ``perf_pred.models.registry``.

A config selects one declared ``(model, pipeline)`` pair.  Unknown names fail
before any data is loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from perf_pred.config import (
    build_cfg,
    default_stamp,
    load_run_config,
    run_dir as run_path,
    write_config_snapshot,
    write_run_meta,
)
from perf_pred.models.registry import ModelSpec, get_model
from perf_pred.training.data import load_data
from perf_pred.training.device import (
    configure_determinism,
    configure_threads,
    resolve,
)
from perf_pred.training.noise import noise_floor
from perf_pred.training.pipelines import PipelineSpec, RunContext, get_pipeline
from perf_pred.training.run_config import PipelineResult, Report, RunCfg

__all__ = ["RunCfg", "Report", "run", "main"]


def _resolve_pipeline(cfg: RunCfg, spec: ModelSpec) -> PipelineSpec:
    name = cfg.pipeline or spec.default_pipeline
    pipeline = get_pipeline(name)
    if name not in spec.allowed_pipelines:
        raise ValueError(
            f"model {cfg.model!r} does not support pipeline {name!r}; "
            f"allowed: {sorted(spec.allowed_pipelines)}"
        )
    cfg.pipeline = name
    return pipeline


def run(cfg: RunCfg, data: dict | None = None) -> Report:
    spec = get_model(cfg.model)
    pipeline = _resolve_pipeline(cfg, spec)

    device = resolve(cfg.device)
    configure_threads(cfg.threads)
    configure_determinism(cfg.deterministic)
    stamp = cfg.stamp or default_stamp()
    run_dir = run_path(cfg.run_root, cfg.model, cfg.slug, stamp)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    write_config_snapshot(run_dir, cfg)
    run_meta = write_run_meta(run_dir, cfg, cfg.config_file)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    try:
        noise = noise_floor(cfg)
        if data is None:
            if pipeline.load_data is not None:
                data = pipeline.load_data(cfg)
            else:
                data = load_data(
                    cfg,
                    sizes=pipeline.data_sizes,
                    gate_bins=cfg.bins if pipeline.gate_on_bins else None,
                    width_bins=cfg.bins,
                )
        ctx = RunContext(
            cfg=cfg,
            spec=spec,
            data=data,
            run_dir=run_dir,
            writer=writer,
            run_meta=run_meta,
            device=device,
            noise=noise,
        )
        result: PipelineResult = pipeline.run(ctx)
    finally:
        writer.close()

    (run_dir / "report.json").write_text(json.dumps(result.report, indent=2))
    (run_dir / "report.md").write_text(result.markdown)
    return Report(
        path=str(run_dir / "report.md"),
        history=result.history,
        metrics=result.metrics,
    )


def _load_data(cfg: RunCfg) -> dict:
    """Compatibility shim for callers that load data before choosing a model."""
    spec = get_model(cfg.model)
    pipeline = _resolve_pipeline(cfg, spec)
    return load_data(
        cfg,
        sizes=pipeline.data_sizes,
        gate_bins=cfg.bins if pipeline.gate_on_bins else None,
        width_bins=cfg.bins,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None, help="TOML run config")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--pipeline", type=str, default=None)
    ap.add_argument("--slug", type=str, default=None)
    ap.add_argument("--stamp", type=str, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override every stage with this epoch count",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--modes", type=str, default=None)
    args = ap.parse_args()

    if args.config is not None:
        meta, params = load_run_config(args.config)
        cfg = build_cfg(RunCfg, params)
        cfg.model, cfg.slug = str(meta["model"]), str(meta["slug"])
        if meta.get("pipeline"):
            cfg.pipeline = str(meta["pipeline"])
        cfg.config_file = args.config
    else:
        cfg = RunCfg()
    for name in ("model", "pipeline", "slug", "stamp", "run_root", "seed", "epochs"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.epochs is not None:
        cfg.stage_epochs = tuple(args.epochs for _ in cfg.stage_epochs)
    if args.modes is not None:
        cfg.modes = tuple(args.modes.split(","))

    rep = run(cfg)
    print(json.dumps(rep.metrics, indent=2))
    print(f"report: {rep.path}")


if __name__ == "__main__":
    main()
