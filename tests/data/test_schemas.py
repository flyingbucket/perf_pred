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


def test_progress_series_keeps_instruction_total():
    ps = ProgressSeries(rates=np.zeros((2, 8)), instructions=30)
    assert ps.instructions == 30.0
    assert ProgressSeries(rates=np.zeros((2, 8))).instructions == 0.0
    with pytest.raises(ValueError, match="instructions"):
        ProgressSeries(rates=np.zeros((2, 8)), instructions=-1)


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


def test_pair_rejects_a_stale_condition_width():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="cond"):
        Pair(
            src=ps,
            dst=ps,
            cond=np.zeros(48),
            benchmark="500.perlbench_r",
            role="t",
        )


def test_pair_carries_phase_and_frequency_metadata():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    pair = Pair(
        src=ps,
        dst=ps,
        cond=np.zeros(COND_DIM),
        benchmark="500.perlbench_r",
        role="0->1",
        src_phase=0,
        dst_phase=1,
        src_freq="4.2GHz",
        dst_freq="4.8GHz",
    )
    assert (pair.src_phase, pair.dst_phase) == (0, 1)
    assert (pair.src_freq, pair.dst_freq) == ("4.2GHz", "4.8GHz")
