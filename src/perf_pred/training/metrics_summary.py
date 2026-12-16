"""Aggregate the metric rows of a training run into a readable CSV."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, pstdev
from tempfile import NamedTemporaryFile

SUMMARY_FILENAME = "metrics_summary.csv"
GROUP_FIELDS = (
    "pipeline",
    "split",
    "arm",
    "metric",
    "scope",
    "src_machine",
    "dst_machine",
    "mode",
)
STAT_FIELDS = ("n", "n_nonfinite", "mean", "median", "std")


def summarize_metrics(source: Path, output: Path | None = None) -> Path:
    """Pool rows across workloads, frequencies and folds within each group."""
    output = output if output is not None else source.with_name(SUMMARY_FILENAME)
    if source.resolve() == output.resolve():
        raise ValueError("metrics input and summary output must be different files")

    values: dict[tuple[str, ...], list[float]] = defaultdict(list)
    nonfinite: Counter[tuple[str, ...]] = Counter()
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = {"mode", "metric", "value"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{source}: missing CSV columns {sorted(missing)}")
        for row in reader:
            try:
                value = float(row["value"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{source}:{reader.line_num}: invalid metric value"
                ) from exc
            if not row["mode"] or not row["metric"]:
                raise ValueError(
                    f"{source}:{reader.line_num}: metric and mode are required"
                )
            group = tuple(row.get(field) or "" for field in GROUP_FIELDS[:4])
            src, dst = row.get("src_machine"), row.get("dst_machine")
            keys = [(*group, "overall", "", "", row["mode"])]
            if src and dst:
                keys.append((*group, "direction", src, dst, row["mode"]))
            for key in keys:
                if math.isfinite(value):
                    values[key].append(value)
                else:
                    nonfinite[key] += 1

    def ordering(key: tuple[str, ...]) -> tuple:
        return (*key[:4], key[4] != "overall", *key[5:])

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow((*GROUP_FIELDS, *STAT_FIELDS))
            for key in sorted(values.keys() | nonfinite.keys(), key=ordering):
                samples = values.get(key, [])
                stats = (
                    tuple(
                        f"{stat:.8g}"
                        for stat in (mean(samples), median(samples), pstdev(samples))
                    )
                    if samples
                    else ("", "", "")
                )
                writer.writerow((*key, len(samples), nonfinite[key], *stats))
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metrics", type=Path, help="Path to the experiment's metrics.csv"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path (default: metrics_summary.csv next to the input)",
    )
    args = parser.parse_args()
    print(summarize_metrics(args.metrics, args.output))


if __name__ == "__main__":
    main()
