"""Baselines: identity and per-channel log-affine translation."""

from __future__ import annotations

import numpy as np

from perf_pred.data.schemas import Pair
from perf_pred.models.baselines import fit_affine, identity

C, T = 6, 32


def _pair(seed: int, dst_scale: float = 2.0) -> Pair:
    rng = np.random.default_rng(seed)
    src = rng.uniform(1, 10, (C, T)).astype(np.float32)
    return Pair(
        src_rate=src,
        dst_rate=(src * dst_scale).astype(np.float32),
        src_machine="a",
        dst_machine="b",
        bench_name=f"b{seed}",
        src_freq_float=3.0,
        dst_freq_float=2.5,
    )


def test_identity_returns_source():
    assert np.allclose(identity(_pair(1)).rates, _pair(1).src_rate)


def test_affine_recovers_exact_scaling():
    train = [_pair(i) for i in range(3)]
    model = fit_affine(train)
    got = model.predict(train[0])
    assert got.rates.shape == (C, T)
    assert np.allclose(got.rates, train[0].dst_rate, rtol=1e-5)


def test_affine_handles_zero_bins():
    pairs = []
    for i in range(3):
        p = _pair(i)
        p.src_rate[2, :5] = 0.0
        p.dst_rate[2, :5] = 0.0
        pairs.append(p)
    got = fit_affine(pairs).predict(pairs[0])
    assert np.isfinite(got.rates).all()
    pos = (pairs[0].src_rate > 0) & (pairs[0].dst_rate > 0)
    assert np.allclose(got.rates[pos], pairs[0].dst_rate[pos], rtol=1e-4)
