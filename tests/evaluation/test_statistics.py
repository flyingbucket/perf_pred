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
