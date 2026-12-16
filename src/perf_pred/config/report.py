"""CSV metric and history tables written into one run directory."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from pathlib import Path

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
)


class Reporter:
    """Writes ``metrics.csv`` and ``history.csv``; one open file per table."""

    def __init__(self, run_dir: Path):
        with ExitStack() as files:
            self.metrics_file = files.enter_context(
                open(run_dir / "metrics.csv", "w", newline="")
            )
            self.history_file = files.enter_context(
                open(run_dir / "history.csv", "w", newline="")
            )
            self.metrics_csv = csv.DictWriter(self.metrics_file, METRIC_FIELDS)
            self.history_csv = csv.DictWriter(self.history_file, HISTORY_FIELDS)
            self.metrics_csv.writeheader()
            self.history_csv.writeheader()
            self._files = files.pop_all()

    def metrics(self, rows: list[dict]) -> None:
        for row in rows:
            self.metrics_csv.writerow({k: row[k] for k in METRIC_FIELDS})

    def history(self, row: dict) -> None:
        self.history_csv.writerow({k: row[k] for k in HISTORY_FIELDS})
        self.history_file.flush()

    def close(self) -> None:
        self._files.close()
