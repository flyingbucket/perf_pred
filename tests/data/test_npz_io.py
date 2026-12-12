from pathlib import Path

import numpy as np

from perf_pred.data.npz_io import read_progress, write_progress
from perf_pred.data.channels import CHANNELS
from perf_pred.data.schemas import ProgressSeries


def _ps(t: int, value: float) -> ProgressSeries:
    return ProgressSeries(
        rates=np.full((len(CHANNELS), t), value),
        i_total=1.0,
        coverage=np.ones((len(CHANNELS), t)),
        meta={"T": t},
    )


def test_write_progress_roundtrips_arbitrary_bins(tmp_path: Path):
    path = tmp_path / "x.npz"
    write_progress(
        path,
        {32: _ps(32, 1.0), 64: _ps(64, 2.0), 1024: _ps(1024, 3.0)},
        {},
    )
    for t, value in ((32, 1.0), (64, 2.0), (1024, 3.0)):
        ps, _ = read_progress(path, T=t)
        assert ps.rates.shape == (len(CHANNELS), t)
        assert np.allclose(ps.rates, value)


def test_read_progress_names_the_missing_key(tmp_path: Path):
    path = tmp_path / "x.npz"
    write_progress(path, {32: _ps(32, 1.0)}, {})
    try:
        read_progress(path, T=64)
    except KeyError as exc:
        assert "rates64" in str(exc)
    else:
        raise AssertionError("expected KeyError")
