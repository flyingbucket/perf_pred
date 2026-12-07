"""Single training entry: end-to-end hybrid + big loop writes the report."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair
from perf_pred.training.train import RunCfg, run


def _series(seed: int, t: int = 32) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (7, t)),
        durations=np.full(t, 0.5),
        i_total=1e10,
        coverage=np.ones((7, t)),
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


def _pair(i: int, t: int = 32) -> Pair:
    return Pair(
        src=_series(i, t),
        dst=_series(i + 100, t),
        cond=np.zeros(40),
        benchmark=f"bench{i // 2}",
        size="ref" if i % 2 == 0 else "test",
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
    return {
        "hybrid": [_series_pair(i) for i in range(12)],
        "big": [_pair(i) for i in range(8)],
        "probes": np.random.default_rng(0).uniform(1, 5, (4, 7, 32)),
        "library": _library(),
        "probe_missing": [],
    }


def tiny_cfg(tmp_path: Path, **kw) -> RunCfg:
    base = {
        "model": "cnn-film",
        "slug": "tiny",
        "stamp": "20260101T000000Z",
        "epochs": 2,
        "batch_size": 4,
        "patience": 2,
        "T": 32,
        "run_root": tmp_path / "experiments",
        "aux_epochs": 1,
    }
    base.update(kw)
    return RunCfg(**base)


def test_report_sections_and_both_loaders(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    assert set(rep.metrics) == {"identity", "affine", "scratch", "uniform", "ranker"}
    hist = rep.history["ranker"]
    assert hist[0]["hybrid_steps"] > 0 and hist[0]["big_steps"] > 0
    md = Path(rep.path).read_text()
    for key in ["identity", "affine", "scratch", "uniform", "ranker", "probe drop"]:
        assert key in md


def test_aux_is_zero_when_disabled(tmp_path):
    rep = run(tiny_cfg(tmp_path, aux_coef=0.0), data=_data())
    assert all(h["aux"] == 0.0 for h in rep.history["ranker"])


def test_aux_anneals_to_zero(tmp_path):
    rep = run(tiny_cfg(tmp_path, aux_coef=0.1, aux_epochs=1), data=_data())
    aux = [h["aux"] for h in rep.history["ranker"]]
    assert aux[0] > 0 and aux[-1] == 0.0


def test_checkpoints_and_run_meta(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    d = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    assert (d / "run.json").exists()
    assert (d / "config.json").exists()
    assert (d / "checkpoints" / "end2end_ranker.pt").exists()
    assert (d / "checkpoints" / "probe_weights.json").exists()
    assert any((d / "tb").glob("events.out.tfevents.*"))


def test_prints_epoch_progress(tmp_path, capsys):
    run(tiny_cfg(tmp_path), data=_data())
    text = "".join(capsys.readouterr())
    assert "=== mode ranker (3/3) ===" in text
    assert "[ranker] start 8 hybrid / 4 big" in text
    assert "[ranker] e000/2" in text
    assert "h_val" in text and "b_val" in text
    assert "[ranker] done:" in text


def test_eval_benchmarks_do_not_appear_in_train(tmp_path):
    run(tiny_cfg(tmp_path), data=_data())
    import json

    d = tmp_path / "experiments" / "cnn-film" / "20260101T000000Z-tiny"
    rep = json.loads((d / "report.json").read_text())
    assert rep["big_test_benchmarks"]
    assert set(rep["big_test_benchmarks"]).isdisjoint(rep["big_val_benchmarks"])
    assert rep["weights"]["entropy_mean"] is not None
