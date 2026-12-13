"""Training-side static condition normalization."""

from __future__ import annotations

import numpy as np
import pytest

from perf_pred.training.cond import (
    STATIC_FEATURES,
    CondStats,
    cond_pair,
    fit_cond_stats,
)


def test_static_features_is_the_full_feature_order():
    assert len(STATIC_FEATURES) == 20


def test_cond_is_60_dim_and_encodes_difference():
    stats = fit_cond_stats([np.ones(20), np.zeros(20)])
    c = cond_pair(np.ones(20), np.zeros(20), stats)
    assert c.shape == (60,)
    assert np.allclose(c[:20], 1.0)
    assert np.allclose(c[40:], -2.0)


def test_cond_requires_20_dim_vectors():
    stats = fit_cond_stats([np.ones(20)])
    with pytest.raises(ValueError, match="shape"):
        cond_pair(np.ones(16), np.ones(20), stats)
    with pytest.raises(ValueError, match="20"):
        fit_cond_stats([np.ones(16)])


def test_zero_std_is_floored():
    stats = fit_cond_stats([np.ones(20), np.ones(20)])
    assert np.all(stats.std > 0)
    assert np.allclose(stats.mean, 1.0)


def test_fit_cond_stats_needs_a_vector():
    with pytest.raises(ValueError, match="at least one"):
        fit_cond_stats([])


def test_stats_are_pinned_until_refit():
    stats = fit_cond_stats([np.zeros(20), np.ones(20)])
    assert isinstance(stats, CondStats)
    before = cond_pair(np.ones(20), np.zeros(20), stats)
    after = cond_pair(np.ones(20), np.zeros(20), stats)
    assert np.array_equal(before, after)
