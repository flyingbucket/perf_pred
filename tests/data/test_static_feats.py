"""Task 3 tests: static hardware feature vector."""

from pathlib import Path

import numpy as np

from perf_pred.data.static_feats import FEATURE_ORDER, vector


def test_vector_dim_and_order():
    v = vector(Path("data/machines/magi_desktop/static.toml"))
    assert v.shape == (20,)
    assert FEATURE_ORDER[0] == "l1d_size_kib"
    assert len(FEATURE_ORDER) == 20


def test_log_sizes_finite_and_two_machines_differ():
    a = vector(Path("data/machines/magi_desktop/static.toml"))
    b = vector(Path("data/machines/magi_tp/static.toml"))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert not np.allclose(a, b)
    # log1p applied to size fields: desktop L3 = 16384 KiB
    i = FEATURE_ORDER.index("l3_size_kib")
    assert np.isclose(a[i], np.log1p(16384))
