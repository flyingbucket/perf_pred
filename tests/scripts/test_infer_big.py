"""Per-benchmark inference script helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "infer_big.py"


def _module():
    spec = importlib.util.spec_from_file_location("infer_big", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fold_lookup_indexes_every_held_out_benchmark():
    report = {
        "folds": {
            "attn": [
                {"fold": 0, "test_benchmarks": ["a", "b"]},
                {"fold": 1, "test_benchmarks": ["c"]},
            ]
        }
    }
    assert _module()._fold_lookup(report) == {"a": 0, "b": 0, "c": 1}


def test_markdown_has_one_metric_table_and_a_mean_table():
    mod = _module()
    rows = [
        {
            "benchmark": "a",
            "size": "ref",
            "fold": 0,
            "mode": "attn",
            "log1p_rmse": 1.0,
            "total_count_logratio": 0.5,
            "duration_log_rmse": 0.4,
            "runtime_logratio": 0.3,
            "shape_kl": 0.2,
        }
    ]
    md = mod._markdown(rows, ["attn"], mod.METRICS, "run")
    assert "## log1p_rmse" in md
    assert "## mean over benchmarks" in md
    assert "| a | ref | 0 | 1.0000 |" in md
