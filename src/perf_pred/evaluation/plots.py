"""Render standalone, headless run figures from recorded tables."""

import csv
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure

from perf_pred.evaluation import METRICS
from perf_pred.evaluation.layout import log_files


def _save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / name, dpi=145, bbox_inches="tight")


def loss_plot(run: Path, *, metric: str = "loss"):
    panels = defaultdict(lambda: defaultdict(list))
    for path in log_files(run, "history"):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if metric == "macro_nrmse" and not row.get("train_macro_nrmse"):
                    continue
                train = (
                    row.get("train_eval_loss", row["train_loss"])
                    if metric == "loss"
                    else row["train_macro_nrmse"]
                )
                val = (
                    row["val_loss"] if metric == "loss" else row.get("val_macro_nrmse")
                )
                panels[row["mode"], row["arm"], row["stage"]][row["fold"]].append(
                    (
                        int(row["epoch"]),
                        float(train or "nan"),
                        float(val or "nan"),
                        row.get("best_so_far") == "True",
                    )
                )
    if not panels:
        return
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig = Figure(figsize=(4.1 * cols, 3.1 * rows), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax, (key, folds) in zip(axes, sorted(panels.items())):
        for i, series in enumerate(folds.values()):
            epoch, train, val, best = np.asarray(sorted(series)).T
            if best.any():
                index = np.flatnonzero(best)[-1]
                if np.isfinite(val[index]):
                    ax.plot(
                        epoch[index] + 1,
                        val[index],
                        marker="*",
                        color="#753400",
                        markersize=9,
                        label="Restored epoch" if i == 0 else None,
                    )
            ax.plot(
                epoch + 1,
                train,
                marker="." if len(epoch) == 1 else None,
                color="#25629c",
                label="Train" if i == 0 else None,
            )
            if np.isfinite(val).any():
                ax.plot(
                    epoch + 1,
                    val,
                    marker="." if len(epoch) == 1 else None,
                    color="#bb541d",
                    linestyle="--",
                    label="Validation" if i == 0 else None,
                )
        ax.set(
            title=" · ".join(filter(None, key)),
            xlabel="Epoch in stage",
            ylabel=metric.replace("_", " ").upper() if metric != "loss" else "Loss",
        )
        ax.legend(fontsize=8)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        ("Loss by stage" if metric == "loss" else "Pooled macro NRMSE by stage")
        + (" · one curve per fold" if any(len(v) > 1 for v in panels.values()) else "")
    )
    _save(fig, run / "training/figures", f"{metric}.png")


def _test_epoch(history):
    """One-based cumulative epoch of the final stage's restored checkpoint."""
    final_stage = history[-1]["stage"]
    for epoch in range(len(history), 0, -1):
        row = history[epoch - 1]
        if row["stage"] != final_stage:
            break
        if row.get("best_so_far") == "True":
            return epoch
    # A stage trained without validation hands its last weights to evaluation.
    if not history[-1].get("checkpoint_metric"):
        return len(history)
    raise ValueError(
        f"Missing restored epoch for {history[-1]['mode']} / {final_stage}"
    )


def validation_metric_plots(run: Path):
    """One nine-panel figure per variant, separating folds and experimental arms."""
    models = defaultdict(lambda: defaultdict(list))
    for path in log_files(run, "history"):
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if "val_log1p_rmse" not in (reader.fieldnames or ()):
                continue
            for row in reader:
                models[row["mode"]][row["arm"], row["fold"]].append(row)

    for mode, groups in models.items():
        trajectories = [
            (key, history)
            for key, history in sorted(groups.items())
            if any(row.get("val_loss") for row in history)
        ]
        if not trajectories:
            continue
        fig = Figure(figsize=(13, 9), layout="constrained")
        axes = fig.subplots(3, 3, squeeze=False).ravel()
        selection_labels = []
        for (arm, fold), history in trajectories:
            epochs = np.arange(1, len(history) + 1)
            selected = _test_epoch(history)
            selected_row = history[selected - 1]
            label = " / ".join(
                filter(None, (arm, f"fold {fold}" if fold != "-1" else ""))
            )
            selection_labels.append(
                f"{label + ': ' if label else ''}E{selected} "
                f"({selected_row['stage']}, epoch {int(selected_row['epoch']) + 1})"
            )
            for name, ax in zip(METRICS, axes, strict=True):
                values = np.array(
                    [float(row.get(f"val_{name}") or "nan") for row in history]
                )
                (curve,) = ax.plot(epochs, values, linewidth=1.5)
                color = curve.get_color()
                ax.axvline(selected, color=color, linestyle="--", alpha=0.7)
                if np.isfinite(values).any():
                    index = np.argmin(np.where(np.isfinite(values), values, np.inf))
                    ax.plot(
                        epochs[index],
                        values[index],
                        marker="o",
                        color=color,
                        markersize=5,
                    )
                    curve.set_label(
                        f"{label + ' · ' if label else ''}min E{epochs[index]}"
                    )
                else:
                    curve.set_label(f"{label + ' · ' if label else ''}undefined")
        for name, ax in zip(METRICS, axes, strict=True):
            ax.set(title=name, xlabel="Epoch across stages (1-based)")
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(
            f"{mode} · validation metrics\nDashed line: primary checkpoint used for test · "
            + " | ".join(selection_labels)
        )
        _save(fig, run / "training/figures/validation", quote(mode, safe="") + ".png")


def channel_plot(summary, directory):
    scores = defaultdict(dict)
    with summary.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scope"] == "overall" and row["metric"].startswith("macro_nrmse/"):
                label = (row["mode"], row["pipeline"], row["split"], row["arm"])
                scores[label][row["metric"].split("/", 1)[1]] = float(
                    row["mean"] or "nan"
                )
    if not scores:
        return
    channels = sorted(set.union(*(set(x) for x in scores.values())))
    labels = sorted(scores)
    data = np.array([[scores[k].get(c, np.nan) for c in channels] for k in labels])
    fig = Figure(
        figsize=(max(6, len(channels) * 0.77), max(3.5, len(labels) * 0.4 + 2)),
        layout="constrained",
    )
    ax = fig.subplots()
    vmax = max(1.0, float(np.nanmax(data))) if np.isfinite(data).any() else 1.0
    im = ax.imshow(
        data, aspect="auto", cmap="viridis", norm=SymLogNorm(0.5, vmin=0, vmax=vmax)
    )
    ax.set_xticks(range(len(channels)), channels, rotation=40, ha="right")
    several = len({k[1:] for k in labels}) > 1
    ax.set_yticks(
        range(len(labels)),
        [" · ".join(filter(None, k)) if several else k[0] for k in labels],
    )
    ax.set_title("Pooled NRMSE by channel")
    fig.colorbar(im, ax=ax, label="NRMSE (lower is better)")
    _save(fig, directory, "channel_nrmse.png")


def comparison_plots(result, directory):
    panels = defaultdict(list)
    for row in result.tests:
        if row.get("ci_low", "") != "":
            panels[
                tuple(row[k] for k in ("pipeline", "split", "arm", "baseline"))
            ].append(row)
    if not panels:
        for name in ("paired_deltas.png", "benchmark_deltas.png"):
            (directory / name).unlink(missing_ok=True)
        return
    ordered = sorted(panels)
    cols = min(2, len(ordered))
    nrows = (len(ordered) + cols - 1) // cols
    for by_bench in (False, True):
        height = (
            max(4.0, len({r["benchmark"] for r in result.benchmarks}) * 0.29 + 1.6)
            if by_bench
            else max(3.0, max(map(len, panels.values())) * 0.42 + 1.3)
        )
        fig = Figure(figsize=(6.5 * cols, height * nrows), layout="constrained")
        axes = fig.subplots(nrows, cols, squeeze=False).ravel()
        for ax, key in zip(axes, ordered):
            rows = panels[key]
            ax.axvline(0, color="0.5", lw=0.9)
            if by_bench:
                ax.set_xscale("symlog", linthresh=0.1)
                records = [
                    r
                    for r in result.benchmarks
                    if tuple(r[k] for k in ("pipeline", "split", "arm", "baseline"))
                    == key
                ]
                benches = sorted({r["benchmark"] for r in records})
                for i, r in enumerate(rows):
                    pts = [v for v in records if v["model"] == r["model"]]
                    ax.scatter(
                        [v["delta"] for v in pts],
                        [
                            benches.index(v["benchmark"])
                            + (i - (len(rows) - 1) / 2) * 0.6 / len(rows)
                            for v in pts
                        ],
                        s=15,
                        label=r["model"],
                    )
                ax.set_yticks(range(len(benches)), benches)
                ax.legend(
                    fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.08)
                )
            else:
                for i, r in enumerate(rows):
                    ax.hlines(i, r["ci_low"], r["ci_high"], color="#376a94", lw=2)
                    ax.plot(r["delta"], i, "o", color="#123f62")
                ax.set_yticks(range(len(rows)), [r["model"] for r in rows])
            ax.invert_yaxis()
            ax.set_title(" · ".join(filter(None, key[:-1])) + " vs " + key[-1])
            ax.set_xlabel("Δ macro NRMSE (negative favors candidate)")
            ax.grid(axis="x", alpha=0.2)
        for ax in axes[len(ordered) :]:
            ax.set_visible(False)
        fig.suptitle(
            "Within-benchmark differences"
            if by_bench
            else "Paired differences with 95% benchmark bootstrap intervals"
        )
        _save(
            fig, directory, "benchmark_deltas.png" if by_bench else "paired_deltas.png"
        )
