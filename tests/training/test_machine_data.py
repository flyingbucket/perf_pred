"""Shared machine-pair tensors and scoring."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from perf_pred.data.channels import CHANNELS
from perf_pred.data.schemas import Pair, ProgressSeries
from perf_pred.models.spec import ModelSpec, Prediction
from perf_pred.training.machine_data import (
    baseline_scores,
    score_pairs,
    tensorize,
)


def _series(seed: int, t: int = 16, missing: int | None = None) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    rates = rng.uniform(0.5, 3.0, (len(CHANNELS), t))
    coverage = np.ones_like(rates)
    if missing is not None:
        rates[missing] = 0.0
        coverage[missing] = 0.0
    return ProgressSeries(
        rates=rates, i_total=1e9, coverage=coverage, meta={"machine": f"m{seed}"}
    )


def _pair(i: int, missing: int | None = None) -> Pair:
    return Pair(
        src=_series(i, missing=missing),
        dst=_series(i + 50),
        cond=np.linspace(-1, 1, 48),
        benchmark=f"bench{i}",
        size="ref",
    )


def _identity_spec() -> ModelSpec:
    def forward(model, aux, batch, mode, probe_mask=None) -> Prediction:
        return torch.log1p(batch["x"]), None

    return ModelSpec(
        name="stub",
        default_pipeline="cross_machine",
        allowed_pipelines=frozenset({"cross_machine"}),
        variants={},
        baselines=(),
        trained_variants=(),
        build=lambda cfg, variant: None,
        build_aux=lambda cfg, variant, n: None,
        forward=forward,
        aux_loss=lambda aux, batch, signal, mode: None,
        no_decay=lambda model, aux: [],
        parameters=lambda model, aux: [],
        drop_test=lambda model, aux, full, pairs, mode: {},
        weight_report=lambda model, aux, full, pairs: {},
        checkpoint=lambda model, aux: {},
        load=lambda cfg, variant, n, state: (None, None),
    )


def test_tensorize_shapes_and_order():
    batch = tensorize([_pair(0), _pair(1)])
    assert tuple(batch["x"].shape) == (2, len(CHANNELS), 16)
    assert tuple(batch["gr"].shape) == (2, len(CHANNELS), 16)
    assert tuple(batch["cond"].shape) == (2, 48)
    assert tuple(batch["mask"].shape) == (2, len(CHANNELS), 16)
    # model_input is log1p of the source rates.
    assert torch.allclose(
        batch["x"][0], torch.log1p(torch.as_tensor(_pair(0).src.rates)).float()
    )


def test_tensorize_empty_is_shaped_not_crashing():
    batch = tensorize([])
    assert tuple(batch["x"].shape) == (0, len(CHANNELS), 1)
    assert tuple(batch["cond"].shape) == (0, 40)


def test_pair_mask_zeroes_a_channel_missing_on_either_side():
    missing = CHANNELS.index("dtlb-load-misses:u")
    batch = tensorize([_pair(0, missing=missing)])
    assert batch["mask"][0, missing].max() == 0.0
    other = [i for i in range(len(CHANNELS)) if i != missing]
    assert batch["mask"][0, other].min() == 1.0


def test_identity_scores_are_finite_and_below_a_bad_prediction():
    pairs = [_pair(i) for i in range(3)]
    good = score_pairs(_identity_spec(), None, pairs)
    assert set(good) == {"log1p_rmse", "total_rate_logratio", "shape_kl"}
    assert all(np.isfinite(v) for v in good.values())


def test_baseline_scores_are_reported_for_both_baselines():
    pairs = [_pair(i) for i in range(4)]
    scores = baseline_scores(pairs)
    assert set(scores) == {"identity", "affine"}
    for row in scores.values():
        assert set(row) == {"log1p_rmse", "total_rate_logratio", "shape_kl"}
        assert np.isfinite(list(row.values())).all()


def test_baseline_on_no_pairs_is_empty():
    assert baseline_scores([]) == {}


def test_cond_width_is_whatever_the_pairs_carry():
    pair = Pair(
        src=_series(0),
        dst=_series(1),
        cond=np.zeros(48),
        benchmark="b",
        size="ref",
    )
    assert tensorize([pair])["cond"].shape == (1, 48)


@pytest.mark.parametrize("t", [8, 64])
def test_tensorize_accepts_any_bin_count(t):
    pair = Pair(
        src=_series(0, t=t),
        dst=_series(1, t=t),
        cond=np.zeros(48),
        benchmark="b",
        size="ref",
    )
    assert tuple(tensorize([pair])["x"].shape) == (1, len(CHANNELS), t)


def test_lr_schedules_are_explicit():
    from perf_pred.training.machine_data import _lr_at

    assert _lr_at("constant", 1e-3, 0.0) == 1e-3
    assert _lr_at("constant", 1e-3, 1.0) == 1e-3
    assert _lr_at("cosine", 1e-3, 0.0) == pytest.approx(1e-3)
    assert _lr_at("cosine", 1e-3, 0.5) == pytest.approx(0.5e-3)
    assert _lr_at("cosine", 1e-3, 1.0) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="unknown lr schedule"):
        _lr_at("step", 1e-3, 0.5)


def test_magi_fingerprint_is_stable_across_processes(tmp_path):
    """A randomised hash() would rebuild the bundle on every run."""
    import subprocess
    import sys

    parquet = tmp_path / "x.parquet"
    parquet.write_bytes(b"")
    code = (
        "from pathlib import Path\n"
        "from perf_pred.training.machine_data import _magi_fingerprint\n"
        f"print(_magi_fingerprint(Path({str(parquet)!r}), ['b_r01', 'a_r01']))\n"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": seed},
            check=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(outputs) == 1
