"""Aggregate the metric rows of a training run into a readable CSV."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean, median, pstdev
from tempfile import NamedTemporaryFile

from perf_pred.evaluation.layout import log_files

SUMMARY_FILENAME = "metrics_summary.csv"
OVERVIEW_FILENAME = "metrics_overview.csv"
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


def _write_csv(path: Path, rows: Iterable[Sequence[object]]) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            csv.writer(stream).writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def summarize_metrics(source: Path, output: Path | None = None) -> Path:
    """Write the detailed summary and model-by-metric overview side by side."""
    sources = log_files(source, "metrics")
    if not sources:
        raise FileNotFoundError(f"No metrics CSVs found at {source}")
    directory = sources[0].parent
    if directory.name == "metrics" and directory.parent.name == "evaluation":
        directory = directory.parent
    output = output if output is not None else directory / SUMMARY_FILENAME
    overview_name = (
        OVERVIEW_FILENAME
        if output.name == SUMMARY_FILENAME
        else f"{output.stem}_overview.csv"
    )
    overview = output.with_name(overview_name)
    if (
        any(
            path.resolve() in (output.resolve(), overview.resolve()) for path in sources
        )
        or output.resolve() == overview.resolve()
    ):
        raise ValueError("metrics input, summary and overview must be different files")

    values: dict[tuple[str, ...], list[float]] = defaultdict(list)
    components = defaultdict(lambda: defaultdict(list))
    nonfinite: Counter[tuple[str, ...]] = Counter()
    for path in sources:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            missing = {"mode", "metric", "value"} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: missing CSV columns {sorted(missing)}")
            for row in reader:
                try:
                    value = float(row["value"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{path}:{reader.line_num}: invalid metric value"
                    ) from exc
                if not row["mode"] or not row["metric"]:
                    raise ValueError(
                        f"{path}:{reader.line_num}: metric and mode are required"
                    )
                group = tuple(row.get(field) or "" for field in GROUP_FIELDS[:4])
                src, dst = row.get("src_machine"), row.get("dst_machine")
                keys = [(*group, "overall", "", "", row["mode"])]
                if src and dst:
                    keys.append((*group, "direction", src, dst, row["mode"]))
                for key in keys:
                    if row.get("channel"):
                        components[key][row["channel"]].append(
                            (float(row["numerator"]), float(row["denominator"]))
                        )
                    elif math.isfinite(value):
                        values[key].append(value)
                    else:
                        nonfinite[key] += 1

    def ordering(key: tuple[str, ...]) -> tuple:
        return (*key[:4], key[4] != "overall", *key[5:])

    summary_rows: list[tuple[object, ...]] = [(*GROUP_FIELDS, *STAT_FIELDS)]
    by_model: dict[tuple[str, ...], dict[str, str]] = defaultdict(dict)
    metric_names: set[str] = set()
    for key in sorted(values.keys() | nonfinite.keys(), key=ordering):
        samples = values.get(key, [])
        avg, middle, std = (
            tuple(
                f"{stat:.8g}"
                for stat in (mean(samples), median(samples), pstdev(samples))
            )
            if samples
            else ("", "", "")
        )
        summary_rows.append((*key, len(samples), nonfinite[key], avg, middle, std))
        pipeline, split, arm, metric, scope, _, _, model = key
        if scope == "overall":
            metric_names.add(metric)
            by_model[model, pipeline, split, arm][metric] = (
                f"{avg} ± {std}" if samples else ""
            )

    # Each channel ratio uses the common evaluation-group reference. For the
    # macro row, scale per-pair contributions so their mean is the macro ratio.
    for key, channels in sorted(components.items(), key=lambda item: ordering(item[0])):
        metric = key[3]
        # Drop the same nonfinite pairs from every channel in this macro score.
        finite_pairs = [
            all(math.isfinite(a) and math.isfinite(b) for a, b in group)
            for group in zip(*channels.values(), strict=True)
        ]
        invalid = len(finite_pairs) - sum(finite_pairs)
        contributions = []
        for channel, parts in sorted(channels.items()):
            parts = [part for part, ok in zip(parts, finite_pairs, strict=True) if ok]
            n = len(parts)
            denominator = sum(b for _, b in parts)
            defined = denominator > 0
            estimate = sum(a for a, _ in parts) / denominator if defined else None
            summary_rows.append(
                (
                    *key[:3],
                    f"{metric}/{channel}",
                    *key[4:],
                    n,
                    invalid,
                    "" if estimate is None else f"{estimate:.8g}",
                    "",
                    "",
                )
            )
            if defined:
                contributions.append([a * n / denominator for a, _ in parts])
        samples = [mean(vals) for vals in zip(*contributions, strict=True)]
        avg = f"{mean(samples):.8g}" if samples else ""
        std = f"{pstdev(samples):.8g}" if samples else ""
        summary_rows.append(
            (
                *key,
                len(samples),
                invalid,
                avg,
                f"{median(samples):.8g}" if samples else "",
                std,
            )
        )
        pipeline, split, arm, _, scope, _, _, model = key
        if scope == "overall":
            metric_names.add(metric)
            by_model[model, pipeline, split, arm][metric] = (
                f"{avg} ± {std}" if samples else ""
            )

    metrics = sorted(metric_names)
    model_counts = Counter(key[0] for key in by_model)
    overview_rows = [("model", *metrics)]
    for (model, pipeline, split, arm), cells in sorted(by_model.items()):
        label = model
        if model_counts[model] > 1:
            label = f"{model} [{pipeline}/{split}/{arm}]"
        overview_rows.append((label, *(cells.get(metric, "") for metric in metrics)))

    _write_csv(output, summary_rows)
    _write_csv(overview, overview_rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metrics", type=Path, help="Run directory or a single metrics CSV"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Detailed summary path (default: metrics_summary.csv next to the input)",
    )
    args = parser.parse_args()
    print(summarize_metrics(args.metrics, args.output))


if __name__ == "__main__":
    main()
