"""Pipeline registry and the two training routes, both model families."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perf_pred.data.channels import CHANNELS
from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair
from perf_pred.training.pipelines import PIPELINES, get_pipeline
from perf_pred.training.run_config import RunCfg
from perf_pred.training.train import run as train_run


def _series(seed: int, t: int = 32) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (len(CHANNELS), t)),
        i_total=1e10,
        coverage=np.ones((len(CHANNELS), t)),
        meta={},
    )


def _data() -> dict:
    hybrid = [
        SeriesPair(
            src=_series(i),
            dst=_series(i + 100),
            bench=f"hybrid_cfg{i:03d}_r",
            src_meta={"shares": {"chase": 1.0}},
            dst_meta={},
        )
        for i in range(12)
    ]
    big = []
    for b in range(4):
        base = b * 3
        for offset, size in enumerate(("ref", "test", "train")):
            big.append(
                Pair(
                    src=_series(base + offset),
                    dst=_series(base + offset + 100),
                    cond=np.zeros(40),
                    benchmark=f"bench{b}",
                    size=size,
                )
            )
    return {
        "hybrid": hybrid,
        "big": big,
        "probes": np.random.default_rng(0).uniform(1, 5, (4, len(CHANNELS), 32)),
        "library": {
            "n": 4,
            "probes": [
                {"name": "chase_dram", "function": "chase"},
                {"name": "fma_256", "function": "fma"},
                {"name": "tt_chained", "function": "tt"},
                {"name": "tlb_4k", "function": "tlb"},
            ],
        },
        "probe_missing": [],
    }


def tiny_cnn_cfg(tmp_path: Path, **kw) -> RunCfg:
    base = {
        "model": "cnn-film",
        "pipeline": "staged_cv",
        "slug": "tiny",
        "stamp": "20260101T000000Z",
        "stage_epochs": (1, 1, 1),
        "stage_hybrid_frac": (1.0, 0.5, 0.0),
        "folds": 2,
        "batch_size": 4,
        # unit tests stay on the host; the accelerator path has its own tests
        "device": "cpu",
        "num_workers": 0,
        "warmup_epochs": 0,
        "min_pairs_per_size": 1,
        "aux_coef": 0.1,
        "aux_epochs": 30,
        "bins": {"hybrid": 32, "train": 32, "ref": 32, "test": 32, "probe": 32},
        "run_root": tmp_path / "experiments",
    }
    base.update(kw)
    return RunCfg(**base)


def test_pipeline_registry_names_every_strategy():
    assert set(PIPELINES) == {
        "staged_cv",
        "single_loop",
        "cross_machine",
        "mixed_pretrain",
    }
    assert PIPELINES["staged_cv"].data_sizes == ("ref", "train", "test")
    assert PIPELINES["staged_cv"].gate_on_bins is True
    assert PIPELINES["single_loop"].data_sizes == ("ref", "test")
    assert PIPELINES["single_loop"].gate_on_bins is False
    # The two machine-pair protocols load their own corpus.
    for name in ("cross_machine", "mixed_pretrain"):
        assert PIPELINES[name].load_data is not None
        assert PIPELINES[name].data_sizes == ()
    assert PIPELINES["cross_machine"].protocol == "cross_machine"
    assert PIPELINES["mixed_pretrain"].protocol == "mixed_pretrain"
    assert PIPELINES["staged_cv"].protocol == "cross_program"


def test_unknown_pipeline_lists_valid_names():
    with pytest.raises(ValueError, match="unknown pipeline.*single_loop"):
        get_pipeline("missing")


def test_cnn_can_still_run_single_loop(tmp_path):
    cfg = tiny_cnn_cfg(tmp_path, pipeline="single_loop", epochs=1, patience=2)
    rep = train_run(cfg, data=_data())
    assert {"scratch", "uniform", "ranker"} <= set(rep.metrics)
    d = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    report = json.loads((d / "report.json").read_text())
    assert set(report["train"]) == {"scratch", "uniform", "ranker"}
    assert (d / "checkpoints" / "end2end_ranker.pt").exists()
    assert (d / "report.md").exists()


def test_cnn_run_defaults_to_its_own_trained_variants(tmp_path):
    rep = train_run(tiny_cnn_cfg(tmp_path), data=_data())
    assert {"identity", "affine", "scratch", "uniform", "ranker"} <= set(rep.metrics)
    assert "attn" not in rep.metrics
    assert "ranker_std" in rep.metrics


def test_cnn_run_writes_ranked_report(tmp_path):
    train_run(tiny_cnn_cfg(tmp_path), data=_data())
    d = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    report = json.loads((d / "report.json").read_text())
    assert report["weights"]["n_probes"] == 4
    assert "drop_top_delta" in report["drop"]["ranker"]
    assert (d / "checkpoints" / "end2end_ranker.pt").exists()
    assert (d / "checkpoints" / "fold0_ranker.pt").exists()
    assert len(report["folds"]["ranker"]) == 2
    assert (d / "report.md").exists()


def test_noise_floor_is_computed_once_and_injected(tmp_path, monkeypatch):
    from perf_pred.training import train as train_mod

    calls = []
    sentinel = {"log1p_rmse": 0.123}
    monkeypatch.setattr(
        train_mod, "noise_floor", lambda cfg: calls.append(cfg) or sentinel
    )
    train_run(tiny_cnn_cfg(tmp_path), data=_data())
    d = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    report = json.loads((d / "report.json").read_text())
    assert len(calls) == 1
    assert report["noise_floor"] == sentinel
