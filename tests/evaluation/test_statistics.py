import csv

import pytest

from perf_pred.evaluation.layout import log_files, organize_run
from perf_pred.evaluation.statistics import MissingPairKey, compare, read_scores


def test_clustered_pooled_ratio_and_holm():
    # Two benchmarks, three phases for one: only four exchangeable assignments.
    model, base = {}, {}
    for bench, phase, ref in (
        ("X", 0, 1.0),
        ("X", 1, 2.0),
        ("X", 2, 4.0),
        ("Y", 0, 5.0),
    ):
        key = (bench, phase)
        model[key] = {"a": (0.0, ref), "b": (1.0, 2.0)}
        base[key] = {"a": (2.0, ref), "b": (1.0, 2.0)}
    g = ("pipeline", "test", "")
    data = {(*g, "m"): model, (*g, "affine"): base, (*g, "identity"): base}
    result = compare(data, draws=150)
    row = result.tests[0]
    assert row["pairs"] == 4 and row["benchmarks"] == 2
    assert row["delta"] == pytest.approx(-1 / 3)
    assert row["model_macro_nrmse"] == 0.25
    assert row["permutations"] == 4 and row["p"] == 0.5 and row["p_holm"] == 1
    assert row["ci_low"] <= row["delta"] <= row["ci_high"]
    assert result.tests == compare(data, draws=150).tests


def test_shared_baseline_matches_arm_and_rejects_different_phases():
    key = ("b", "-2")
    d = {key: {"c": (1.0, 2.0)}}
    result = compare(
        {
            ("mixed_pretrain", "test", "pretrain", "m"): d,
            ("mixed_pretrain", "test", "", "identity"): d,
            ("mixed_pretrain", "test", "", "affine"): {("b", "0"): d[key]},
        }
    )
    assert result.tests[0]["status"] == "one benchmark"
    assert result.tests[1]["status"] == "different pair coverage"
    assert (
        result.tests[1]["model_only_pairs"]
        == result.tests[1]["baseline_only_pairs"]
        == 1
    )


def test_missing_duplicate_and_zero_reference(tmp_path):
    p = tmp_path / "metrics.csv"
    row = {
        "pipeline": "p",
        "split": "test",
        "arm": "",
        "mode": "m",
        "benchmark": "b",
        "src_machine": "a",
        "dst_machine": "z",
        "src_freq": "4",
        "dst_freq": "5",
        "src_phase": "0",
        "dst_phase": "0",
        "fold": "-1",
        "channel": "chan",
        "metric": "macro_nrmse",
        "numerator": "1",
        "denominator": "0",
    }

    def write(rows):
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, list(row))
            w.writeheader()
            w.writerows(rows)

    write([dict(row, src_phase="")])
    with pytest.raises(MissingPairKey):
        read_scores(tmp_path)
    write([row, row])
    with pytest.raises(ValueError, match="duplicate"):
        read_scores(tmp_path)
    write([row, dict(row, mode="identity")])
    assert (
        compare(read_scores(tmp_path)).tests[0]["status"]
        == "no positive target references"
    )
    organize_run(tmp_path)
    organize_run(tmp_path)
    assert log_files(tmp_path, "metrics") == [
        tmp_path / "evaluation/metrics/metrics.csv"
    ]


def test_validation_plot_marks_true_final_checkpoint_and_first_finite_min(
    tmp_path, monkeypatch
):
    from perf_pred.evaluation import METRICS, plots
    from perf_pred.config import Reporter

    reporter = Reporter(tmp_path)
    try:
        for stage, epoch, error, improved in (
            ("pretrain", 0, 0.5, True),
            ("finetune", 0, 1.0, True),
            ("finetune", 1, 0.5, False),
        ):
            reporter.history(
                dict(
                    mode="m",
                    arm="",
                    fold=-1,
                    stage=stage,
                    epoch=epoch,
                    val_loss=1.0,
                    checkpoint_metric="val_loss",
                    best_so_far=improved,
                    **{
                        f"val_{n}": error
                        if n != "silent_target_pred_mean"
                        else float("nan")
                        for n in METRICS
                    },
                )
            )
    finally:
        reporter.close()
    images = []
    monkeypatch.setattr(plots, "_save", lambda fig, directory, name: images.append(fig))
    plots.validation_metric_plots(tmp_path)
    (fig,) = images
    assert [ax.get_title() for ax in fig.axes] == list(METRICS)
    assert "E2 (finetune, epoch 1)" in fig.get_suptitle()
    for ax in fig.axes:
        curve, selected, *points = ax.lines
        assert list(selected.get_xdata()) == [2, 2]
        if ax.get_title() == "silent_target_pred_mean":
            assert not points and curve.get_label() == "undefined"
        else:
            (marker,) = points
            assert list(marker.get_xdata()) == [1]


def test_scratch_reference_matches_policy_and_arm_without_self_comparisons():
    key = ("bench", 0)
    group = ("mixed_pretrain", "test", "pretrain")
    scores = {key: {"c": (1.0, 2.0)}}
    modes = ("scratch", "scratch@val_macro_nrmse", "ranker", "ranker@val_macro_nrmse")
    data = {(*group, mode): scores for mode in modes}
    data[(*group[:2], "no_pretrain", "ranker")] = scores
    result = compare(data)
    scratch_rows = [
        (r["arm"], r["model"], r["baseline"], r["status"])
        for r in result.tests
        if r["baseline"].startswith("scratch")
    ]
    assert set(scratch_rows) == {
        ("pretrain", "ranker", "scratch", "one benchmark"),
        (
            "pretrain",
            "ranker@val_macro_nrmse",
            "scratch@val_macro_nrmse",
            "one benchmark",
        ),
        ("no_pretrain", "ranker", "scratch", "missing reference group"),
    }
    assert {
        (r["model"], r["baseline"]) for r in result.tests if r["arm"] == "pretrain"
    } >= {("scratch", "identity"), ("scratch@val_macro_nrmse", "affine")}
    explicit = compare(
        data, reference=data, model="ranker@val_macro_nrmse", baselines=("scratch",)
    )
    assert [r["baseline"] for r in explicit.tests] == ["scratch"]
