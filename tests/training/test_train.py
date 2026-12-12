"""Single training entry: end-to-end hybrid + big loop writes the report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perf_pred.data.channels import CHANNELS
from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair
from perf_pred.models.registry import MODELS
from perf_pred.models.transformer import ProgressTransformer
from perf_pred.training.pipelines.staged_cv import (
    _make_optimizer,
    _validate_stages,
    _warmup_scale,
)
from perf_pred.training.run_config import RunCfg
from perf_pred.training.train import run


def _series(seed: int, t: int = 32) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (len(CHANNELS), t)),
        i_total=1e10,
        coverage=np.ones((len(CHANNELS), t)),
        meta={},
    )


def _series_pair(i: int, t: int = 32) -> SeriesPair:
    return SeriesPair(
        src=_series(i, t),
        dst=_series(i + 100, t),
        bench=f"hybrid_cfg{i:03d}_r",
        src_meta={"shares": {"chase": 1.0}},
        dst_meta={},
    )


def _pair(i: int, size: str = "ref", t: int = 32) -> Pair:
    return Pair(
        src=_series(i, t),
        dst=_series(i + 100, t),
        cond=np.zeros(40),
        benchmark=f"bench{i // 3}",
        size=size,
    )


def _library() -> dict:
    return {
        "n": 4,
        "probes": [
            {"name": "chase_dram", "function": "chase"},
            {"name": "fma_256", "function": "fma"},
            {"name": "tt_chained", "function": "tt"},
            {"name": "tlb_4k", "function": "tlb"},
        ],
    }


def _data() -> dict:
    big = []
    for b in range(4):
        base = b * 3
        big.append(_pair(base, "ref"))
        big.append(_pair(base + 1, "test"))
        big.append(_pair(base + 2, "train"))
    return {
        "hybrid": [_series_pair(i) for i in range(12)],
        "big": big,
        "probes": np.random.default_rng(0).uniform(1, 5, (4, len(CHANNELS), 32)),
        "library": _library(),
        "probe_missing": [],
    }


def tiny_cfg(tmp_path: Path, **kw) -> RunCfg:
    base = {
        "model": "transformer",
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
        "bins": {"hybrid": 32, "train": 32, "ref": 32, "test": 32, "probe": 32},
        "tokens": 8,
        "patch": 4,
        "min_pairs_per_size": 1,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
        "dropout": 0.0,
        "run_root": tmp_path / "experiments",
    }
    base.update(kw)
    return RunCfg(**base)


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


def _report(tmp_path: Path) -> dict:
    d = tmp_path / "experiments" / "transformer" / "20260101T000000Z-tiny"
    return json.loads((d / "report.json").read_text())


def test_report_sections_and_cv_metrics(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    assert {"identity", "affine", "scratch", "uniform", "attn"} <= set(rep.metrics)
    assert "attn_std" in rep.metrics
    hist = rep.history["attn"]
    assert hist[0]["hybrid_steps"] > 0
    report = _report(tmp_path)
    assert len(report["folds"]["attn"]) == 2
    assert all(f["history"][-1]["big_steps"] > 0 for f in report["folds"]["attn"])
    md = Path(rep.path).read_text()
    for key in ["identity", "affine", "scratch", "uniform", "attn", "probe drop"]:
        assert key in md


def test_attention_weights_are_distributions(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    w = _report(tmp_path)["weights"]
    assert w["n_probes"] == 4
    for row in w["per_benchmark"].values():
        assert abs(sum(row) - 1.0) < 1e-5
    assert w["entropy_mean"] is not None


def test_checkpoints_and_run_meta(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    d = tmp_path / "experiments" / "transformer" / "20260101T000000Z-tiny"
    assert (d / "run.json").exists()
    assert (d / "config.json").exists()
    assert (d / "checkpoints" / "end2end_attn.pt").exists()
    assert (d / "checkpoints" / "fold0_attn.pt").exists()
    assert (d / "checkpoints" / "fold1_attn.pt").exists()
    assert (d / "checkpoints" / "probe_weights.json").exists()
    assert any((d / "tb").glob("events.out.tfevents.*"))


def test_prints_epoch_progress(tmp_path, capsys):
    run(tiny_cfg(tmp_path), data=_data())
    text = "".join(capsys.readouterr())
    assert "=== mode attn (3/3) ===" in text
    assert "[attn] stage0 start 8 hybrid" in text
    assert "[attn] stage0 e000/1" in text
    assert "h_val" in text
    assert "[attn] fold0/stage1 e000/1" in text
    assert "[attn] fold0/stage2 e000/1" in text
    assert "[attn] stage0 done:" in text


def test_cv_folds_hold_out_each_benchmark_once(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    rep = _report(tmp_path)
    seen = [b for f in rep["folds"]["attn"] for b in f["test_benchmarks"]]
    assert len(seen) == len(set(seen))
    assert set(seen) == set(rep["big_test_benchmarks"])


def test_probe_encoder_and_position_embedding_have_no_weight_decay(tmp_path):
    cfg = tiny_cfg(tmp_path)
    model = ProgressTransformer(
        tokens=cfg.tokens,
        patch=cfg.patch,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
    )
    opt, _ = _make_optimizer(MODELS["transformer"], model, cfg)
    decay = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    for p in model.probe_enc.parameters():
        assert decay[id(p)] == 0.0
    for block in model.blocks:
        for p in block.cross.parameters():
            assert decay[id(p)] == 0.0
    assert decay[id(model.pos)] == 0.0
    assert decay[id(model.out.weight)] == cfg.weight_decay


def test_warmup_scales_the_learning_rate():
    assert _warmup_scale(0, 2) == 0.5
    assert _warmup_scale(1, 2) == 1.0
    assert _warmup_scale(5, 2) == 1.0
    assert _warmup_scale(0, 0) == 1.0


def test_stage0_history_records_the_warmup_learning_rate(tmp_path):
    rep = run(tiny_cfg(tmp_path, warmup_epochs=2, stage_epochs=(2, 1, 1)), data=_data())
    lrs = [h["lr"] for h in rep.history["attn"]]
    assert lrs[0] == pytest.approx(1.5e-4)
    assert lrs[1] == pytest.approx(3e-4)


def test_report_has_one_table_per_fold_and_average(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    md = Path(rep.path).read_text()
    assert md.count("### Fold 0") == 1
    assert md.count("### Fold 1") == 1
    assert "2-fold average" in md
    fold = md.split("### Fold 0", 1)[1].split("### Fold 1", 1)[0]
    for name in ("scratch", "uniform", "attn"):
        assert f"| {name} |" in fold
    assert "benchmarks:" in fold


def test_stage_arrays_must_match_and_end_on_ref():
    with pytest.raises(SystemExit, match="last"):
        _validate_stages(tiny_cfg(Path("/tmp"), stage_hybrid_frac=(1.0, 0.5, 0.2)))


def test_only_ref_is_used_for_final_fit_and_evaluation(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    for fold in _report(tmp_path)["folds"]["attn"]:
        assert set(fold["test_sizes"]) == {"ref"}
        assert fold["history"][-1]["stage"] == 2
        assert fold["history"][-1]["hybrid_steps"] == 0
        assert fold["history"][-1]["big_steps"] > 0


def test_pretrain_stage_mixes_hybrid_and_train_size(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    mixed = _report(tmp_path)["folds"]["attn"][0]["history"][0]
    assert mixed["stage"] == 1
    assert mixed["hybrid_steps"] > 0
    assert mixed["big_steps"] > 0


def test_fold_pretraining_excludes_held_out_benchmark(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    for fold in _report(tmp_path)["folds"]["attn"]:
        held = set(fold["test_benchmarks"])
        assert not held & set(fold["pretrain_benchmarks"])
        assert set(fold["pretrain_sizes"]) == {"train", "test"}
        assert fold["n_pretrain"] == 4


def test_ref_cannot_be_a_pretrain_size():
    with pytest.raises(SystemExit, match="train/test"):
        _validate_stages(tiny_cfg(Path("/tmp"), pretrain_sizes=("ref",)))


def test_report_records_stage_and_bin_config(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    report = _report(tmp_path)
    assert report["counts"]["bins"]["ref"] == 32
    assert report["counts"]["stage_epochs"] == [1, 1, 1]
    assert report["counts"]["stage_hybrid_frac"] == [1.0, 0.5, 0.0]
    md = Path(rep.path).read_text()
    assert "Stage 0" in md
    assert "stage 2" in md.lower() or "final ref" in md.lower()


def test_small_pretrain_size_is_skipped(tmp_path):
    run(
        tiny_cfg(tmp_path, pretrain_sizes=("test",), min_pairs_per_size=99),
        data=_data(),
    )
    assert "test" in _report(tmp_path)["counts"]["skipped_pretrain_sizes"]


def test_cnn_and_transformer_use_the_same_fold_benchmarks(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    run(tiny_cnn_cfg(tmp_path), data=_data())
    transformer = _report(tmp_path)["folds"]["attn"]
    cnn_path = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    cnn_report = json.loads((cnn_path / "report.json").read_text())
    cnn = cnn_report["folds"]["ranker"]
    assert len(transformer) == len(cnn) == 2
    assert [f["test_benchmarks"] for f in transformer] == [
        f["test_benchmarks"] for f in cnn
    ]
    assert [f["test_sizes"] for f in transformer] == [f["test_sizes"] for f in cnn]


def test_cnn_ranker_keeps_its_composition_aux_loss(tmp_path):
    run(tiny_cnn_cfg(tmp_path), data=_data())
    path = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    report = json.loads((path / "report.json").read_text())
    assert report["counts"]["aux_coef"] == 0.1
    assert report["stage0"]["ranker"]["history"][0]["aux"] == pytest.approx(0.1)
