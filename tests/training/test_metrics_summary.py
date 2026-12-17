from __future__ import annotations

import csv

from perf_pred.training.metrics_summary import summarize_metrics


def test_summary_pools_pairs_and_keeps_arms_and_directions_separate(tmp_path):
    source = tmp_path / "metrics.csv"
    source.write_text(
        "pipeline,split,arm,mode,fold,src_machine,dst_machine,metric,value\n"
        "mixed_pretrain,test,pretrain,uniform,0,a,b,rmse,1\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,rmse,3\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,rmse,5\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,rmse,nan\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,kl,0.25\n"
        "mixed_pretrain,test,no_pretrain,uniform,0,a,b,rmse,5\n"
        "mixed_pretrain,validation,pretrain,uniform,0,a,b,rmse,7\n",
        encoding="utf-8",
    )

    summary = summarize_metrics(source)
    with summary.open(newline="") as stream:
        rows = {
            (r["split"], r["arm"], r["scope"], r["src_machine"], r["dst_machine"]): r
            for r in csv.DictReader(stream)
            if r["metric"] == "rmse"
        }
    pooled = rows["test", "pretrain", "overall", "", ""]
    assert (pooled["n"], pooled["n_nonfinite"]) == ("3", "1")
    assert (pooled["mean"], pooled["median"], pooled["std"]) == ("3", "3", "1.6329932")
    assert float(rows["test", "pretrain", "direction", "b", "a"]["mean"]) == 4
    assert float(rows["test", "no_pretrain", "overall", "", ""]["mean"]) == 5
    assert float(rows["validation", "pretrain", "overall", "", ""]["mean"]) == 7

    with summary.with_name("metrics_overview.csv").open(newline="") as stream:
        overview = csv.DictReader(stream)
        assert overview.fieldnames == ["model", "kl", "rmse"]
        by_model = {row["model"]: row for row in overview}
    pooled = by_model["uniform [mixed_pretrain/test/pretrain]"]
    assert (pooled["kl"], pooled["rmse"]) == ("0.25 ± 0", "3 ± 1.6329932")
    assert by_model["uniform [mixed_pretrain/test/no_pretrain]"]["kl"] == ""


def test_new_metrics_pool_channel_denominators_and_keep_silent_errors(tmp_path):
    from perf_pred.training.channel_metrics import channel_rows
    import torch

    source = tmp_path / "metrics.csv"
    rows = []
    # Channel A: sum RMSE / sum target RMS = (2+0)/4. B: 1.
    for p, t in (([[2.0], [0.0]], [[0.0], [1.0]]), ([[4.0], [0.0]], [[4.0], [2.0]])):
        rows.extend(
            dict(mode="m", **row)
            for row in channel_rows(torch.tensor(p), torch.tensor(t), ["a", "b"])
        )
    with source.open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_metrics(source)
    with summary.open() as f:
        scores = {row["metric"]: row["mean"] for row in csv.DictReader(f)}
    assert float(scores["macro_nrmse"]) == 0.75
    assert float(scores["amplitude_wape"]) == 0.75
    assert float(scores["silent_target_pred_mean/a"]) == 2
    assert float(scores["one_silent_fraction"]) == 0.75
    assert scores["shape_w1/b"] == ""


def test_shape_w1_counts_progress_distance():
    import torch
    from perf_pred.training.channel_metrics import channel_rows

    p = torch.tensor([[1.0, 0.0, 0.0]])
    t = torch.tensor([[0.0, 2.0, 0.0]])
    rows = {r["metric"]: r for r in channel_rows(p, t, ["a"])}
    assert rows["shape_w1"]["value"] == 0.5
