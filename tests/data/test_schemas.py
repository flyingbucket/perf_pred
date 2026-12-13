"""Schema tests: rates-only progress series and machine-level bundle."""

import numpy as np
import pytest

from perf_pred.data.schemas import (
    COND_DIM,
    STATIC_DIM,
    MachineData,
    Pair,
    ProbeLibrary,
    ProgressSeries,
)


def test_progress_series_is_rates_only():
    ps = ProgressSeries(rates=np.zeros((2, 8), dtype=np.float32))
    assert ps.rates.shape == (2, 8)
    with pytest.raises(AttributeError):
        ps.coverage


def test_machine_data_three_level_lookup():
    md = MachineData(
        machine="magi_tp",
        data={"500.perlbench_r": {"4.2GHz": {0: ProgressSeries(np.zeros((2, 4)))}}},
        static=np.zeros(STATIC_DIM),
        probe_library=ProbeLibrary(),
    )
    assert md.data["500.perlbench_r"]["4.2GHz"][0].rates.shape == (2, 4)


def test_log_input_is_log1p():
    ps = ProgressSeries(rates=np.array([[0.0, np.e - 1]], dtype=np.float32))
    assert np.allclose(ps.log_input(), [[0.0, 1.0]])


def test_pair_fields_use_role_not_size():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    pair = Pair(
        src=ps,
        dst=ps,
        cond=np.zeros(COND_DIM),
        benchmark="500.perlbench_r",
        role="t",
    )
    got = (pair.benchmark, pair.role, pair.cond.shape)
    assert got == ("500.perlbench_r", "t", (COND_DIM,))
    assert not hasattr(pair, "size")
