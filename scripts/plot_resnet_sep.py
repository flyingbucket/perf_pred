"""Render the matched SPEC ResNet experiments as two 16:9 vector PDF slides."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from matplotlib import font_manager, rcParams

from paired_metric_tests import paired_test, read_terms
from plot_ranker_proj_rankings import (
    INK,
    LABELS,
    MUTED,
    ROOT,
    TEAL,
    rank_table,
    score_cell,
    slide,
)
from perf_pred.evaluation.statistics import _holm

RUN = "20261218T024400Z-spec-invocations-spec-invocations-12ch"
MODES = ("scratch", "uniform", "ranker-raw", "ranker-concat", "ranker-concat-cosine")
BASES = ("identity", "affine")
SHAPE = ("shape_kl", "shape_w1", "one_silent_fraction")
FILM = "#93614a"
FOCUS = "ranker-concat-cosine"


def common_w1(sep, film):
    # Keep identical (pair, channel) observations and reproduce the channel macro mean.
    channels = defaultdict(list)
    for pair, values in sep.items():
        for channel, (a, da) in values.items():
            b, db = film[pair][channel]
            if da and db:
                channels[channel].append((a / da, b / db))
    return (
        sum(map(len, channels.values())),
        *(
            mean(mean(x[i] for x in samples) for samples in channels.values())
            for i in (0, 1)
        ),
    )


def analyze(sep_run, film_run):
    sep = read_terms(sep_run, (*MODES, *BASES))
    film = read_terms(film_run, (*MODES, *BASES))
    for base in BASES:
        for metric in LABELS:
            if sep[base, metric] != film[base, metric]:
                raise ValueError(f"Runs disagree on {base}/{metric}")
    families, baselines = [], []
    scores = defaultdict(dict)
    for mode in MODES:
        for metric in LABELS:
            for base in BASES:
                test = paired_test(sep[mode, metric], sep[base, metric])
                scores[mode][metric] = test.get("candidate_value", float("nan"))
                scores[base][metric] = test.get("baseline_value", float("nan"))
                baselines.append(
                    dict(model=mode, reference=base, metric=metric, **test)
                )
            if metric in SHAPE:
                test = paired_test(sep[mode, metric], film[mode, metric])
                row = dict(model=mode, reference="resnet-film", metric=metric, **test)
                if metric == "shape_w1":
                    row["common_curves"], row["common_sep"], row["common_film"] = (
                        common_w1(sep[mode, metric], film[mode, metric])
                    )
                families.append(row)
    _holm(families)
    _holm(baselines)
    return families, baselines, scores


def family_slide(rows):
    index = {(r["model"], r["metric"]): r for r in rows}
    info = rows[0]
    fig = slide(
        "形状与幅值分开建模后，五种变体的形状误差均下降",
        f"SPEC 2017   ·   magi_tp → magi_desktop   ·   {info['benchmarks']} 个程序，{info['pairs']} 对样本   ·   按验证 loss 选轮",
    )
    fig.text(0.06, 0.73, "同一行对应相同的 probe 配置", color=MUTED, fontsize=16)
    fig.text(0.525, 0.73, "●  resnet_sep", color=TEAL, fontsize=17, weight="bold")
    fig.text(0.68, 0.73, "◆  resnet-film", color=FILM, fontsize=17, weight="bold")
    for j, (metric, x0, width) in enumerate(
        (("shape_kl", 0.225, 0.205), ("shape_w1", 0.48, 0.19))
    ):
        ax = fig.add_axes([x0, 0.21, width, 0.39])
        ax.set_ylim(len(MODES) - 0.5, -0.5)
        comparisons = [index[m, metric] for m in MODES]
        maximum = max(
            max(r["candidate_value"], r["baseline_value"]) for r in comparisons
        )
        ax.set_xlim(0, maximum * 1.36)
        ax.set_axis_off()
        ax.set_title(LABELS[metric], loc="center", fontsize=20, color=INK)
        for i, r in enumerate(comparisons):
            a, b = r["candidate_value"], r["baseline_value"]
            ax.hlines(i, a, b, color="#bacac8", lw=2)
            for val, color, marker, dx in ((a, TEAL, "o", -6), (b, FILM, "D", 6)):
                ax.plot(val, i, marker, ms=7, color=color)
                ax.annotate(
                    f"{val:.3f}",
                    (val, i),
                    xytext=(dx, 0),
                    textcoords="offset points",
                    ha="left" if dx > 0 else "right",
                    va="center",
                    size=14,
                    color=color,
                )
            if j == 0:
                ax.text(
                    -0.06,
                    i,
                    r["model"],
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    size=16,
                    color=INK,
                )
    ax = fig.add_axes([0.71, 0.21, 0.245, 0.39])
    ax.set(xlim=(0, 1), ylim=(len(MODES) - 0.5, -0.5))
    ax.set_axis_off()
    ax.set_title("仅比较共同非零曲线", fontsize=20, color=INK, pad=27)
    for j, (label, x) in enumerate(
        (("条数", 0.11), ("SEP W₁", 0.46), ("FiLM W₁", 0.82))
    ):
        ax.text(
            x,
            -0.56,
            label,
            va="bottom",
            ha="center",
            size=12,
            color=(MUTED, TEAL, FILM)[j],
        )
    for i, m in enumerate(MODES):
        r = index[m, "shape_w1"]
        for x, value, color in (
            (0.11, str(r["common_curves"]), MUTED),
            (0.46, f"{r['common_sep']:.4f}", TEAL),
            (0.82, f"{r['common_film']:.4f}", FILM),
        ):
            ax.text(x, i, value, va="center", ha="center", size=16, color=color)
    silent = [index[m, "one_silent_fraction"] for m in MODES]
    film_rates = [r["baseline_value"] for r in silent]
    fig.text(
        0.055,
        0.117,
        f"单侧静默比例：FiLM 为 {min(film_rates):.1%}–{max(film_rates):.1%}，SEP 五种变体均为 0%。本测试集目标通道均有活动。",
        fontsize=17,
        color=INK,
    )
    fig.text(
        0.055,
        0.06,
        f"形状 KL、W₁、单侧静默比例均越低越好。按程序配对置换；15 项检验的最大 Holm 校正 p = {max(r['p_holm'] for r in rows):.4f}。",
        fontsize=14,
        color=MUTED,
    )
    return fig


def matrix_slide(scores, tests):
    table = {r["metric"]: r for r in rank_table({"val_loss": scores})}
    metrics = [m for m in LABELS if table[m]["ranked_models"]]
    ordered = sorted(scores, key=lambda m: scores[m]["macro_nrmse"])
    fig = slide(
        "resnet_sep 各变体与两条基线的测试值",
        "magi_tp → magi_desktop   ·   按验证 loss 选轮   ·   同列绿色越深，误差排名越靠前",
    )
    ax = fig.add_axes([0.235, 0.145, 0.72, 0.54])
    ax.set(xlim=(-0.5, len(metrics) - 0.5), ylim=(len(ordered) + 1.8, -0.5))
    ax.set_axis_off()
    for j, m in enumerate(metrics):
        label = (
            LABELS[m]
            .replace(" ", "\n", 1)
            .replace("总速率对数误差", "总速率\n对数误差")
            .replace("单侧静默比例", "单侧静默\n比例")
        )
        ax.text(j, -0.75, label, ha="center", va="bottom", size=15, color=INK)
        for i, model in enumerate(ordered):
            score_cell(ax, j, i, 1, table[m], model)
    for i, model in enumerate(ordered):
        ax.text(
            -0.63,
            i,
            model,
            ha="right",
            va="center",
            size=17,
            color=TEAL if model == FOCUS else INK,
            weight="bold" if model == FOCUS else "normal",
        )
    lookup = {(r["reference"], r["metric"]): r for r in tests if r["model"] == FOCUS}
    for i, base in enumerate(BASES):
        y = len(ordered) + i + 0.25
        ax.text(
            -0.74, y, f"对 {base} 的校正 p", ha="right", va="center", size=15, color=INK
        )
        for j, m in enumerate(metrics):
            r = lookup[base, m]
            arrow = "↓" if r["delta"] < 0 else "↑" if r["delta"] > 0 else "="
            ax.text(
                j,
                y,
                f"{arrow} {r['p_holm']:.4f}",
                ha="center",
                va="center",
                size=13,
                color=INK,
            )
    fig.text(
        0.055,
        0.073,
        f"表底比较 {FOCUS} 与指定基线。↓ 表示误差更小；按全部 {sum('p' in r for r in tests)} 项可估计的变体与基线比较做 Holm 校正。",
        fontsize=14,
        color=MUTED,
    )
    fig.text(
        0.055,
        0.032,
        "静默目标预测均值无有效样本。各列均为总体汇总值，同值共享名次。",
        fontsize=14,
        color=MUTED,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    chinese = font_manager.FontProperties(
        family=[
            "Droid Sans Fallback",
            "Source Han Sans CN",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "PingFang SC",
        ]
    )
    rcParams.update(
        {
            "font.family": [
                "DejaVu Sans",
                font_manager.FontProperties(
                    fname=font_manager.findfont(chinese, fallback_to_default=False)
                ).get_name(),
            ],
            "pdf.fonttype": 42,
        }
    )
    families, tests, scores = analyze(
        ROOT / "experiments/resnet_sep" / RUN, ROOT / "experiments/resnet-film" / RUN
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    family_slide(families).savefig(output / "resnet_sep_vs_film_shape.pdf")
    matrix_slide(scores, tests).savefig(output / "resnet_sep_metrics.pdf")
    rows = families + tests
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (output / "resnet_sep_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
