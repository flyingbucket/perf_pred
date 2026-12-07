"""Plan 6 units: signature, probe targets, ranker conditioning, splits, smoke."""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.corpus import SeriesPair, load_probe_bank
from perf_pred.data.dataset import Pair
from perf_pred.models.cnn import ProgressCNN, reconstruct
from perf_pred.models.ranker import Ranker
from perf_pred.data.reparam import ProgressSeries
from perf_pred.data.signature import (
    SIGNATURE_DIM,
    PROBE_SPECS,
    composition_target,
    signature,
    signature_stats,
)
from perf_pred.training.datasets import normalize_cond, probe_weights
from perf_pred.training.ranker_pipeline import (
    _check_plans,
    _split_big,
    train_stage1,
    train_stage2,
)


def _ps(seed: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (7, 32)),
        durations=np.full(32, 0.5),
        i_total=1e10,
        coverage=np.ones((7, 32)),
        meta={},
    )


def _series_pair(i: int, shares: dict | None = None) -> SeriesPair:
    return SeriesPair(
        src=_ps(i),
        dst=_ps(i + 100),
        bench=f"hybrid_cfg{i:03d}_r",
        src_meta={"shares": shares or {}},
        dst_meta={},
    )


def test_probe_bank_log1p_matches_model_input_scale(tmp_path):
    """Raw counters reach 1e10; the encoder must see log1p like model_input."""
    import json

    root = tmp_path / "magi_desktop"
    root.mkdir()
    raw = np.full((7, 32), 2.5e10)
    np.savez(
        root / "probe_cfg000.npz",
        rates=raw,
        durations=np.full(32, 0.5),
        coverage=np.ones((7, 32)),
        meta=np.array(json.dumps({"i_total": 1.0})),
    )
    lib = {
        "n": 1,
        "probes": [{"name": "probe", "fn": "fma", "bench": "probe_cfg000_r"}],
    }
    bank, missing = load_probe_bank(tmp_path, lib, "magi_desktop")
    assert missing == []
    assert np.allclose(bank[0], np.log1p(raw))
    assert bank.max() < 30.0


def test_stage1_probe_weights_follow_composition():
    lib = {"n": len(PROBE_SPECS), "probes": PROBE_SPECS}
    a = _series_pair(0, {"chase": 1.0})
    b = _series_pair(1, {"fma": 1.0})
    c = _series_pair(2, None)  # pure corpus: no composition
    w = probe_weights([a, b, c], lib, lib["n"])
    assert w.shape == (3, lib["n"])
    # chase has three probes (dram/llc/l2), fma has one.
    assert abs(w[0].max() - 1.0 / 3.0) < 1e-9 and abs(w[0].sum() - 1.0) < 1e-9
    assert abs(w[1].max() - 1.0) < 1e-9 and abs(w[1].sum() - 1.0) < 1e-9
    assert np.allclose(w[2], 1.0 / lib["n"])
    assert not np.allclose(w[0], w[1])


def test_signature_shape_and_stats():
    p = _ps(0)
    s = signature(p)
    assert s.shape == (SIGNATURE_DIM,)
    mean, std = signature_stats([s, signature(_ps(1))])
    assert mean.shape == (SIGNATURE_DIM,) and (std > 0).all()


def test_composition_target_maps_functions_and_normalizes():
    lib = {"n": len(PROBE_SPECS), "probes": PROBE_SPECS}
    w = composition_target({"chase": 0.5, "fma": 0.25, "idle": 0.25}, lib)
    assert abs(float(w.sum()) - 1.0) < 1e-9
    fmap = {p["name"]: i for i, p in enumerate(PROBE_SPECS)}
    assert w[fmap["chase_dram"]] > 0 and w[fmap["chase_llc"]] > 0
    assert w[fmap["fma_256"]] > 0
    assert np.count_nonzero(w) == 4  # two chase probes + chase_l2 + one fma probe


def test_ranker_softmax_and_probe_conditioning():
    torch.manual_seed(0)
    ranker = Ranker(sig_dim=SIGNATURE_DIM, n_probes=len(PROBE_SPECS))
    w = ranker(torch.zeros(5, SIGNATURE_DIM))
    assert w.shape == (5, len(PROBE_SPECS)) and torch.allclose(w.sum(-1), torch.ones(5))
    model = ProgressCNN(cond_dim=40, T=128)
    x = torch.randn(3, 8, 128)
    cond = torch.randn(3, 40)
    probes = torch.rand(3, len(PROBE_SPECS), 7, 32)
    dr, dd = model(x, cond, probe_series=probes, probe_weights=w[:3])
    assert dr.shape == (3, 6, 128) and dd.shape == (3, 128)
    # zero probe weights reproduce the no-aux forward exactly
    z = torch.zeros(3, len(PROBE_SPECS))
    dr0, dd0 = model(x, cond, probe_series=probes, probe_weights=z)
    dr1, dd1 = model(x, cond)
    assert torch.allclose(dr0, dr1) and torch.allclose(dd0, dd1)


def test_normalize_cond_keeps_constant_pattern():
    a = normalize_cond(np.array([1.0, 2.0, 4.0, 8.0]))
    b = normalize_cond(np.array([1.0, 2.0, 4.0, 8.0]))
    assert np.allclose(a, b) and np.abs(a).sum() > 0 and abs(a.mean()) < 1e-9


def test_split_big_keeps_benchmarks_disjoint():
    pairs = [
        Pair(
            src=_ps(i),
            dst=_ps(i + 1),
            cond=np.zeros(40),
            benchmark=f"b{i // 2}",
            size="ref" if i % 2 == 0 else "test",
        )
        for i in range(48)
    ]
    tr, va, te = _split_big(pairs, n_test=6, n_val=3, seed=0)
    names = [set(p.benchmark for p in g) for g in (tr, va, te)]
    assert (
        not (names[0] & names[1])
        and not (names[0] & names[2])
        and not (names[1] & names[2])
    )
    assert len(names[0] | names[1] | names[2]) == 24


def test_predict_uses_full_probe_bank_not_sample_index():
    from perf_pred.training.ranker_pipeline import _predict, _slice

    torch.manual_seed(0)
    model = ProgressCNN(cond_dim=40, T=128)
    L = len(PROBE_SPECS)
    t = {
        "x": torch.randn(4, 8, 128),
        "cond": torch.randn(4, 40),
        "gr": torch.rand(4, 6, 128),
        "gd": torch.rand(4, 128),
        "mask": torch.ones(4, 6, 128),
        "probes": torch.rand(L, 7, 32),
    }
    w = torch.full((1, L), 1.0 / L)
    for i in range(4):
        pr, pd = _predict(model, _slice(t, i), w, True)
        assert pr.shape == (6, 128) and pd.shape == (128,) and np.isfinite(pr).all()


def test_stage1_and_stage2_smoke(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    pairs = [_series_pair(i, {"chase": 0.7, "fma": 0.3}) for i in range(8)]
    probes = np.random.default_rng(0).uniform(1, 5, (len(PROBE_SPECS), 7, 32))
    writer = SummaryWriter(log_dir=str(tmp_path / "tb"))
    res = train_stage1(pairs[:5], pairs[5:7], probes, writer, "s1", epochs=2)
    assert np.isfinite(res.best_val)
    lib = {"n": len(PROBE_SPECS), "probes": PROBE_SPECS}
    stats = signature_stats([signature(p.src) for p in pairs])
    ranker, info = train_stage2(pairs[:5], pairs[5:7], lib, stats, writer, epochs=2)
    assert np.isfinite(info["val_kl"])
    writer.close()


def test_plan_guard_rejects_mismatched_machines():
    ok = _series_pair(0, {"chase": 1.0})
    ok.dst_meta = {"composition": {"segments": [{"fn": 0, "params": [1, 0, 0]}]}}
    ok.src_meta = {
        "composition": {"segments": [{"fn": 0, "params": [1, 0, 0]}]},
        "shares": {"chase": 1.0},
    }
    _check_plans([ok])
    bad = _series_pair(1, {"chase": 1.0})
    bad.src_meta = {
        "composition": {"segments": [{"fn": 9, "params": [1, 0, 0]}]},
        "shares": {"chase": 1.0},
    }
    bad.dst_meta = {"composition": {"segments": [{"fn": 6, "params": [1, 0, 0]}]}}
    try:
        _check_plans([bad])
    except SystemExit:
        return
    raise AssertionError("mismatched plans must abort training")
