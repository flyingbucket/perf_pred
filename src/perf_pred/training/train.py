"""Single training entry: ``python -m perf_pred.training.train --config ...``."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from perf_pred.config import RunCfg, build_cfg, load_experiment
from perf_pred.evaluation.summary import OVERVIEW_FILENAME, SUMMARY_FILENAME
from perf_pred.training.run import run


def _override_epochs(loaded, value: int) -> None:
    changes = {
        f.name: value
        for f in dataclasses.fields(loaded.pipeline)
        if f.name == "epochs" or f.name.endswith("_epochs")
    }
    if changes:
        loaded.pipeline = dataclasses.replace(loaded.pipeline, **changes)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="perf_pred.training.train")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run-root", type=Path)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--modes")
    for name in ("model", "pipeline", "slug", "stamp", "seed", "device"):
        ap.add_argument(f"--{name}", type=str)
    args = ap.parse_args(argv)

    loaded = load_experiment(args.config)
    cfg = build_cfg(RunCfg, loaded.params)
    if cfg.explicit_model_variants and args.model not in (None, loaded.meta["model"]):
        ap.error("--model cannot change the backbone family declared in [[model]]")
    cfg.model, cfg.slug = str(loaded.meta["model"]), str(loaded.meta["slug"])
    cfg.pipeline, cfg.config_file = str(loaded.meta["pipeline"]), args.config
    for name in ("model", "pipeline", "slug", "stamp", "run_root", "device"):
        value = getattr(args, name.replace("-", "_"))
        if value is not None:
            setattr(cfg, name, value)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.modes:
        cfg.modes = tuple(args.modes.split(","))
    if args.epochs is not None:
        _override_epochs(loaded, args.epochs)
    run_dir = run(cfg, loaded)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "comparisons": str(run_dir / "evaluation/comparisons.csv"),
                "training_figures": str(run_dir / "training/figures"),
                "evaluation_figures": str(run_dir / "evaluation/figures"),
                "metrics": sorted(
                    map(str, (run_dir / "evaluation/metrics").glob("metrics.*.csv"))
                ),
                "history": sorted(
                    map(str, (run_dir / "training/history").glob("history.*.csv"))
                ),
                "metrics_summary": str(run_dir / "evaluation" / SUMMARY_FILENAME),
                "metrics_overview": str(run_dir / "evaluation" / OVERVIEW_FILENAME),
            }
        )
    )


if __name__ == "__main__":
    main()
