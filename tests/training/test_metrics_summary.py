from __future__ import annotations

import csv

from perf_pred.training.metrics_summary import summarize_metrics


def test_summary_pools_pairs_and_keeps_arms_and_directions_separate(tmp_path):
    source = tmp_path / "metrics.csv"
    source.write_text(
        "pipeline,split,arm,mode,fold,src_machine,dst_machine,metric,value\n"
        "mixed_pretrain,test,pretrain,uniform,0,a,b,rmse,1\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,rmse,3\n"
        "mixed_pretrain,test,pretrain,uniform,1,b,a,rmse,nan\n"
        "mixed_pretrain,test,no_pretrain,uniform,0,a,b,rmse,5\n"
        "mixed_pretrain,validation,pretrain,uniform,0,a,b,rmse,7\n",
        encoding="utf-8",
    )

    summary = summarize_metrics(source)
    with summary.open(newline="") as stream:
        rows = {
            (r["split"], r["arm"], r["scope"], r["src_machine"], r["dst_machine"]): r
            for r in csv.DictReader(stream)
        }
    pooled = rows["test", "pretrain", "overall", "", ""]
    assert (pooled["n"], pooled["n_nonfinite"]) == ("2", "1")
    assert tuple(float(pooled[key]) for key in ("mean", "median", "std")) == (2, 2, 1)
    assert float(rows["test", "pretrain", "direction", "b", "a"]["mean"]) == 3
    assert float(rows["test", "no_pretrain", "overall", "", ""]["mean"]) == 5
    assert float(rows["validation", "pretrain", "overall", "", ""]["mean"]) == 7
