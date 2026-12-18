"""Build a run report, or compare specific models from two runs."""

import argparse
import csv
import math
import warnings
from pathlib import Path

from perf_pred.evaluation.layout import log_files, organize_run
from perf_pred.evaluation.plots import (
    channel_plot,
    comparison_plots,
    loss_plot,
    validation_metric_plots,
)
from perf_pred.evaluation.statistics import (
    Comparison,
    MissingPairKey,
    compare,
    read_scores,
)
from perf_pred.evaluation.summary import SUMMARY_FILENAME, _write_csv, summarize_metrics


def validation_ranking(run: Path):
    """Rank restored checkpoints on validation only, within their final stage/fold/arm."""
    selected = {}
    for path in log_files(run, "history"):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[k] for k in ("pipeline", "arm", "fold", "mode"))
                if key not in selected or selected[key][0] != row["stage"]:
                    selected[key] = (row["stage"], None)
                if row.get("best_so_far") == "True":
                    selected[key] = (row["stage"], row)
    rows = []
    for (pipeline, arm, fold, mode), (stage, row) in selected.items():
        if row and math.isfinite(score := float(row["val_macro_nrmse"])):
            rows.append(
                (
                    pipeline,
                    arm,
                    fold,
                    stage,
                    score,
                    mode,
                    int(row["epoch"]) + 1,
                    row["checkpoint_metric"],
                )
            )
    if rows:
        _write_csv(
            run / "training/validation_selection.csv",
            [
                (
                    "pipeline",
                    "arm",
                    "fold",
                    "stage",
                    "val_macro_nrmse",
                    "mode",
                    "epoch_1based",
                    "checkpoint_metric",
                ),
                *sorted(rows),
            ],
        )


def report(run, *, draws=10000, seed=42):
    directory = run / "evaluation"
    directory.mkdir(exist_ok=True)
    summary = summarize_metrics(run, directory / SUMMARY_FILENAME)
    loss_plot(run)
    loss_plot(run, metric="macro_nrmse")
    validation_ranking(run)
    validation_metric_plots(run)
    channel_plot(summary, directory / "figures")
    try:
        result = compare(read_scores(run), draws=draws, seed=seed)
    except MissingPairKey as exc:
        warnings.warn(str(exc), stacklevel=2)
        result = Comparison([{"status": "missing pair identifiers"}], [])
    result.write(directory)
    comparison_plots(result, directory / "figures")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("run")
    single.add_argument("run", type=Path)
    single.add_argument(
        "--organize",
        action="store_true",
        help="Move legacy CSVs into stage directories",
    )
    paired = commands.add_parser("compare")
    paired.add_argument("candidate_run", type=Path)
    paired.add_argument("candidate")
    paired.add_argument("reference_run", type=Path)
    paired.add_argument("reference")
    paired.add_argument("--output", type=Path, required=True)
    for cmd in (single, paired):
        cmd.add_argument("--draws", type=int, default=10000)
        cmd.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "run":
        if args.organize:
            organize_run(args.run)
        print(report(args.run, draws=args.draws, seed=args.seed))
    else:
        result = compare(
            read_scores(args.candidate_run),
            reference=read_scores(args.reference_run),
            model=args.candidate,
            baselines=(args.reference,),
            draws=args.draws,
            seed=args.seed,
        )
        for row in result.tests + result.benchmarks:
            row.update(
                candidate_run=str(args.candidate_run.resolve()),
                reference_run=str(args.reference_run.resolve()),
            )
        result.write(args.output)
        comparison_plots(result, args.output / "figures")
        print(args.output)


if __name__ == "__main__":
    main()
