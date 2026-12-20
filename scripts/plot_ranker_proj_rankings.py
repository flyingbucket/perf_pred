"""Plot ranker-proj's test rankings from a two-policy cross_machine run."""

import argparse
import csv
import math
from pathlib import Path

from matplotlib import font_manager, rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from paired_metric_tests import baseline_tests
from perf_pred.evaluation import METRICS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    ROOT
    / "experiments/resnet-film/20261218T061708Z-resnet-proj-cosine-spec-invocations-12ch"
)
TARGET = "ranker-proj"
BASELINES = ("affine", "identity")
POLICIES = ("val_loss", "val_macro_nrmse")
METRIC_ORDER = ("macro_nrmse", *(name for name in METRICS if name != "macro_nrmse"))
INK = "#162d3a"
MUTED = "#506773"
TEAL = "#00695e"


def read_run(run):
    with (run / "training/validation_selection.csv").open(newline="") as stream:
        primary = {
            r["checkpoint_metric"]
            for r in csv.DictReader(stream)
            if r["pipeline"] == "cross_machine" and not r["arm"] and r["fold"] == "-1"
        }
    if primary != {"val_loss"}:
        raise ValueError("Expected primary checkpoint selection by val_loss.")
    scores = {policy: {} for policy in POLICIES}
    directions = set()
    with (run / "evaluation/metrics_summary.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["pipeline"], row["split"], row["arm"]) != (
                "cross_machine",
                "test",
                "",
            ):
                continue
            if row["scope"] == "direction":
                directions.add((row["src_machine"], row["dst_machine"]))
            if row["scope"] != "overall" or row["metric"] not in METRICS:
                continue
            model, _, suffix = row["mode"].partition("@")
            policies = POLICIES if model in BASELINES else (suffix or "val_loss",)
            value = float(row["mean"] or "nan")
            for policy in policies:
                group = scores[policy].setdefault(model, {})
                if row["metric"] in group:
                    raise ValueError(f"Duplicate {policy}/{model}/{row['metric']}")
                group[row["metric"]] = value
    first, second = (scores[policy] for policy in POLICIES)
    if first.keys() != second.keys() or not {TARGET, *BASELINES} <= first.keys():
        raise ValueError(
            "Expected both checkpoint policies for the same models and both baselines."
        )
    if any(
        set(series) != set(METRICS)
        for group in scores.values()
        for series in group.values()
    ):
        raise ValueError("Incomplete overall metric rows.")
    return scores, sorted(directions)


def rank_table(scores):
    rows = []
    for policy, group in scores.items():
        for metric in METRIC_ORDER:
            values = {
                m: series[metric]
                for m, series in group.items()
                if math.isfinite(series[metric])
            }
            row = {
                "checkpoint_metric": policy,
                "metric": metric,
                "ranked_models": len(values),
            }
            for model in group:
                value = values.get(model)
                row[f"{model}_value"] = value
                row[f"{model}_rank"] = (
                    None
                    if value is None
                    else 1 + sum(v < value for v in values.values())
                )
            rows.append(row)
    return rows


# Short labels for projected slides; the CSV retains the full metric names.
LABELS = {
    "macro_nrmse": "宏平均 NRMSE",
    "log1p_rmse": "对数 RMSE",
    "log1p_rmse_per_ch": "逐通道对数 RMSE",
    "total_rate_logratio": "总速率对数误差",
    "amplitude_wape": "幅值 WAPE",
    "shape_kl": "形状 KL",
    "shape_w1": "形状 W₁",
    "one_silent_fraction": "单侧静默比例",
    "silent_target_pred_mean": "静默目标预测均值",
}
SLIDE_ORDER = tuple(LABELS)
GREENS = LinearSegmentedColormap.from_list(
    "slide_ranks", [TEAL, "#89c6ac", "#d4eadd", "#f3f8f4"]
)


def score_cell(ax, x, y, width, row, model):
    rank = row[f"{model}_rank"]
    value = row[f"{model}_value"]
    level = (rank - 1) / max(1, row["ranked_models"] - 1) if rank else 1
    ax.add_patch(
        Rectangle(
            (x - width * 0.49, y - 0.455),
            width * 0.98,
            0.91,
            facecolor=GREENS(level) if rank else "#f3f4f4",
            lw=0,
        )
    )
    ax.text(
        x,
        y,
        f"{value:.4f}" if rank else "—",
        va="center",
        ha="center",
        fontsize=17,
        weight="bold" if model == TARGET else "normal",
        color="white" if level < 0.14 else INK,
    )


def p_label(row, base):
    p, delta = row[f"{base}_p_holm"], row[f"{base}_delta"]
    if p is None:
        return "—"
    arrow = "↓" if delta < 0 else "↑" if delta > 0 else "="
    return f"{arrow} {p:.4f}"


def slide(title, subtitle):
    fig = Figure(figsize=(16, 9), facecolor="white")
    fig.text(0.055, 0.9, title, fontsize=34, weight="bold", color=INK)
    fig.text(0.056, 0.835, subtitle, fontsize=19, color=MUTED)
    return fig


def footnote(rows):
    missing = [LABELS[r["metric"]] for r in rows if not r["ranked_models"]]
    return "未定义：" + "、".join(missing) + "（不参与排名）" if missing else ""


def draw_focus(rows, models, direction, output):
    ranked = [r for r in rows if r[f"{TARGET}_rank"] is not None]
    wins = sum(r[f"{TARGET}_rank"] == 1 for r in ranked)
    fig = slide(
        f"ranker-proj 在 {len(ranked)} 项可排名指标中，{wins} 项第一",
        f"{direction}    ·    按验证集 loss 选轮    ·    {len(models)} 个模型，含 affine 和 identity",
    )
    ax = fig.add_axes([0.059, 0.16, 0.88, 0.55])
    ax.set(xlim=(0, 1), ylim=(len(ranked) - 0.5, -0.5))
    ax.set_axis_off()
    model_cols = ((TARGET, 0.28), ("identity", 0.438), ("affine", 0.596))
    baselines = (("identity", 0.78), ("affine", 0.942))
    ax.text(0, -0.78, "测试指标", fontsize=16, color=MUTED)
    for model, x in model_cols:
        ax.text(x, -0.78, model, ha="center", fontsize=18, color=INK)
    for base, x in baselines:
        ax.text(x, -0.78, f"对 {base}", ha="center", fontsize=17, color=INK)
    ax.text(
        0.438,
        -1.48,
        "测试值  ·  同指标内绿色越深，名次越高",
        ha="center",
        fontsize=16,
        color=TEAL,
    )
    ax.text(
        0.861, -1.48, "配对检验  ·  Holm 校正 p", ha="center", fontsize=16, color=INK
    )
    for i, row in enumerate(ranked):
        ax.text(
            0,
            i,
            LABELS[row["metric"]],
            va="center",
            fontsize=19,
            color=INK,
            weight="bold" if row["metric"] == "macro_nrmse" else "normal",
        )
        for model, x in model_cols:
            score_cell(ax, x, i, 0.158, row, model)
        for base, x in baselines:
            ax.text(
                x,
                i,
                p_label(row, base),
                ha="center",
                va="center",
                fontsize=18,
                color=INK,
            )
    fig.text(
        0.056,
        0.077,
        "↓ ranker-proj 误差更小    ↑ 误差更大    ·    按程序配对，双侧检验，以校正 p < 0.05 判断显著性。",
        fontsize=15,
        color=MUTED,
    )
    fig.text(0.056, 0.035, footnote(rows), fontsize=14, color=MUTED)
    fig.savefig(output, dpi=150)


def draw_matrix(rows, models, direction, policy, output):
    present = [r for r in rows if r["ranked_models"]]
    main = next(r for r in rows if r["metric"] == "macro_nrmse")
    ordered = sorted(models, key=lambda m: (main[f"{m}_rank"] or math.inf, m))
    fig = slide(
        f"按验证集 {policy.removeprefix('val_')} 选轮时的模型排名",
        f"{direction}    ·    单元格为测试值，同列绿色越深表示排名越高",
    )
    ax = fig.add_axes([0.248, 0.155, 0.718, 0.55])
    ax.set(xlim=(-0.5, len(present) - 0.5), ylim=(len(models) + 1.75, -0.5))
    ax.set_axis_off()
    for j, row in enumerate(present):
        label = LABELS[row["metric"]].replace(" ", "\n", 1)
        if label == "总速率对数误差":
            label = "总速率\n对数误差"
        if label == "单侧静默比例":
            label = "单侧静默\n比例"
        ax.text(j, -0.72, label, ha="center", va="bottom", fontsize=15, color=INK)
    for i, model in enumerate(ordered):
        ax.text(
            -0.65,
            i,
            model,
            ha="right",
            va="center",
            fontsize=19,
            weight="bold" if model == TARGET else "normal",
            color=TEAL if model == TARGET else INK,
        )
        for j, row in enumerate(present):
            score_cell(ax, j, i, 1, row, model)
    for offset, base in enumerate(("identity", "affine")):
        y = len(models) + offset + 0.24
        ax.text(
            -0.65,
            y,
            f"对 {base} 的校正 p",
            ha="right",
            va="center",
            fontsize=16,
            color=INK,
        )
        for j, row in enumerate(present):
            ax.text(
                j,
                y,
                p_label(row, base),
                ha="center",
                va="center",
                fontsize=14,
                color=INK,
            )
    i = ordered.index(TARGET)
    ax.add_patch(
        Rectangle(
            (-0.49, i - 0.475), len(present) - 0.02, 0.95, fill=False, ec=TEAL, lw=2
        )
    )
    fig.text(
        0.056,
        0.055,
        "p 值比较 ranker-proj 与指定基线，↓ 误差更小，↑ 误差更大。  " + footnote(rows),
        fontsize=15,
        color=MUTED,
    )
    fig.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    scores, directions = read_run(args.run)
    rows = rank_table(scores)
    tests = baseline_tests(args.run, scores, TARGET, BASELINES)
    index = {(t["checkpoint_metric"], t["metric"], t["baseline"]): t for t in tests}
    for row in rows:
        for base in BASELINES:
            test = index[row["checkpoint_metric"], row["metric"], base]
            for field in ("delta", "p", "p_holm"):
                row[f"{base}_{field}"] = test.get(field)
    # Keep the heatmap in primary-metric order, including both fixed baselines.
    primary = rows[0]
    models = sorted(
        scores["val_loss"], key=lambda m: (primary[f"{m}_rank"] or math.inf, m)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "checkpoint_metric",
        "metric",
        "ranked_models",
        *(f"{m}_{field}" for m in models for field in ("value", "rank")),
        *(
            f"{base}_{field}"
            for base in BASELINES
            for field in ("delta", "p", "p_holm")
        ),
    ]
    with (args.output_dir / "ranker_proj_rankings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in (
        "Source Han Sans CN",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "PingFang SC",
    ):
        if font in fonts:
            rcParams["font.family"] = [font, "DejaVu Sans"]
            break
    else:
        raise RuntimeError("Install a Simplified Chinese font, e.g. Noto Sans CJK SC.")
    direction = "、".join(f"{a} → {b}" for a, b in directions)
    for policy in POLICIES:
        by_metric = {r["metric"]: r for r in rows if r["checkpoint_metric"] == policy}
        ordered = [by_metric[name] for name in SLIDE_ORDER]
        if policy == "val_loss":
            draw_focus(
                ordered, models, direction, args.output_dir / "ranker_proj_rankings.png"
            )
        draw_matrix(
            ordered,
            models,
            direction,
            policy,
            args.output_dir / f"ranker_proj_matrix_{policy}.png",
        )


if __name__ == "__main__":
    main()
