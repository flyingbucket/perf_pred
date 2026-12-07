"""Task 5 tests: identity and per-channel log-affine baselines."""

import numpy as np

from perf_pred.models.baselines import fit_affine, identity
from perf_pred.data.dataset import Pair
from perf_pred.data.prep import CHANNELS, TARGET_CHANNELS
from perf_pred.data.reparam import ProgressSeries


def _ps(seed: int) -> ProgressSeries:
    rng = np.random.default_rng(seed)
    return ProgressSeries(
        rates=rng.uniform(1, 10, (7, 128)),
        durations=rng.uniform(1, 2, 128),
        i_total=1e11,
        coverage=np.ones((7, 128)),
        meta={},
    )


def pair_fixture() -> Pair:
    return Pair(src=_ps(1), dst=_ps(2), cond=np.zeros(40), benchmark="b", size="ref")


def train_fixture() -> list[Pair]:
    return [
        Pair(
            src=_ps(i),
            dst=_ps(i + 50),
            cond=np.zeros(40),
            benchmark=f"b{i}",
            size="ref",
        )
        for i in range(4)
    ]


def test_identity_returns_source():
    pr = identity(pair_fixture())
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert np.allclose(pr.rates, pair_fixture().src.rates[idx])
    assert np.allclose(pr.durations, pair_fixture().src.durations)


def test_affine_fits_per_channel_log_scale():
    m = fit_affine(train_fixture())
    pr = m.predict(pair_fixture())
    assert pr.rates.shape == (6, 128) and (pr.rates >= 0).all()
    assert pr.durations.shape == (128,) and (pr.durations > 0).all()


def test_affine_ignores_zero_bins():
    tr = []
    for i in range(3):
        s = _ps(i)
        s.rates[2, :20] = 0.0
        d = ProgressSeries(
            rates=s.rates * 2.0,
            durations=s.durations * 0.5,
            i_total=s.i_total,
            coverage=s.coverage,
            meta={},
        )
        d.rates[2, :20] = 5.0  # src zero, dst positive: log(eps) leverage case
        tr.append(Pair(src=s, dst=d, cond=np.zeros(40), benchmark=f"b{i}", size="ref"))
    m = fit_affine(tr)
    pr = m.predict(tr[0])
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    pos = (tr[0].src.rates[idx] > 0) & (tr[0].dst.rates[idx] > 0)
    assert np.allclose(pr.rates[pos], tr[0].dst.rates[idx][pos], rtol=1e-4)


def test_affine_recovers_exact_scaling():
    tr = []
    for i in range(3):
        s = _ps(i)
        d = ProgressSeries(
            rates=s.rates * 2.0,
            durations=s.durations * 0.5,
            i_total=s.i_total,
            coverage=s.coverage,
            meta={},
        )
        tr.append(Pair(src=s, dst=d, cond=np.zeros(40), benchmark=f"b{i}", size="ref"))
    m = fit_affine(tr)
    pr = m.predict(tr[0])
    idx = [CHANNELS.index(c) for c in TARGET_CHANNELS]
    assert np.allclose(pr.rates, tr[0].dst.rates[idx], rtol=1e-6)
    assert np.allclose(pr.durations, tr[0].dst.durations, rtol=1e-6)
