"""CSV metric and history tables written into one run directory."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from pathlib import Path

from perf_pred.evaluation import METRICS

METRIC_FIELDS = (
    "pipeline",
    "arm",
    "mode",
    "fold",
    "split",
    "benchmark",
    "src_machine",
    "dst_machine",
    "src_freq",
    "dst_freq",
    "metric",
    "value",
    "channel",
    "numerator",
    "denominator",
    "src_phase",
    "dst_phase",
)
HISTORY_FIELDS = (
    "pipeline",
    "arm",
    "mode",
    "fold",
    "stage",
    "epoch",
    "train_loss",
    "val_loss",
    "train_eval_loss",
    "train_macro_nrmse",
    *(f"val_{name}" for name in METRICS),
    "checkpoint_metric",
    "best_so_far",
)


class Reporter:
    """Each worker owns one training history and its assigned metric tables."""

    def __init__(self, run_dir: Path, mode: str | None = None):
        self.run_dir = run_dir
        (run_dir / "training/history").mkdir(parents=True, exist_ok=True)
        (run_dir / "evaluation/metrics").mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self._metrics = {}
        with ExitStack() as files:
            self._files = files
            suffix = f".{mode}" if mode else ""
            self.history_file = files.enter_context(
                open(
                    run_dir / "training/history" / f"history{suffix}.csv",
                    "w",
                    newline="",
                )
            )
            self.history_csv = csv.DictWriter(self.history_file, HISTORY_FIELDS)
            self.history_csv.writeheader()
            self._metric_writer(mode)
            self._files = files.pop_all()

    def _metric_writer(self, mode: str | None) -> csv.DictWriter:
        if mode not in self._metrics:
            suffix = f".{mode}" if mode else ""
            stream = self._files.enter_context(
                (self.run_dir / "evaluation/metrics" / f"metrics{suffix}.csv").open(
                    "w", newline=""
                )
            )
            writer = csv.DictWriter(stream, METRIC_FIELDS)
            writer.writeheader()
            self._metrics[mode] = writer
        return self._metrics[mode]

    def metrics(self, rows: list[dict]) -> None:
        for row in rows:
            writer = self._metric_writer(row["mode"] if self.mode else None)
            writer.writerow({k: row.get(k, "") for k in METRIC_FIELDS})

    def history(self, row: dict) -> None:
        self.history_csv.writerow(row)
        self.history_file.flush()

    def close(self) -> None:
        self._files.close()
