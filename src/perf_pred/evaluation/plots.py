"""Render standalone, headless run figures from recorded tables."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure

from perf_pred.evaluation.layout import log_files


def _save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / name, dpi=145, bbox_inches="tight")


def loss_plot(run: Path):
    panels = defaultdict(lambda: defaultdict(list))
    for path in log_files(run, "history"):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                panels[row["mode"], row["arm"], row["stage"]][row["fold"]].append(
                    (
                        int(row["epoch"]),
                        float(row["train_loss"]),
                        float(row["val_loss"] or "nan"),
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
            epoch, train, val = np.asarray(sorted(series)).T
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
            title=" · ".join(filter(None, key)), xlabel="Epoch in stage", ylabel="Loss"
        )
        ax.legend(fontsize=8)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Training loss by stage"
        + (" · one curve per fold" if any(len(v) > 1 for v in panels.values()) else "")
    )
    _save(fig, run / "training/figures", "loss.png")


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
