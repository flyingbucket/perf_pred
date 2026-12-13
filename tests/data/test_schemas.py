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


def test_pair_carries_raw_data_and_machine_identity():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    pair = Pair(
        src_rate=ps.rates,
        dst_rate=ps.rates,
        src_machine="magi_tp",
        dst_machine="magi_desktop",
        bench_name="500.perlbench_r",
        src_freq_float=4.2,
        dst_freq_float=4.8,
        src_phase=0,
        dst_phase=1,
    )
    assert pair.src_rate.shape == (2, 4)
    assert (pair.src_machine, pair.dst_machine) == ("magi_tp", "magi_desktop")
    assert pair.bench_name == "500.perlbench_r"
    assert (pair.src_freq_float, pair.dst_freq_float) == (4.2, 4.8)
    assert (pair.src_phase, pair.dst_phase) == (0, 1)


def test_pair_has_no_condition_or_series_objects():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    pair = Pair(
        src_rate=ps.rates,
        dst_rate=ps.rates,
        src_machine="magi_tp",
        dst_machine="magi_desktop",
        bench_name="500.perlbench_r",
        src_freq_float=4.2,
        dst_freq_float=4.8,
    )
    for gone in ("cond", "src", "dst", "benchmark", "role"):
        assert not hasattr(pair, gone)


def test_pair_validates_raw_sample_fields():
    ps = ProgressSeries(rates=np.zeros((2, 4)))
    good = dict(
        src_rate=ps.rates,
        dst_rate=ps.rates,
        src_machine="magi_tp",
        dst_machine="magi_desktop",
        bench_name="500.perlbench_r",
        src_freq_float=4.2,
        dst_freq_float=4.8,
    )
    assert Pair(**good).src_rate.dtype == np.float32
    with pytest.raises(ValueError, match="src_rate"):
        Pair(**{**good, "src_rate": np.zeros((2, 0))})
    with pytest.raises(ValueError, match="dst_freq_float"):
        Pair(**{**good, "dst_freq_float": -1.0})
    with pytest.raises(ValueError, match="bench_name"):
        Pair(**{**good, "bench_name": ""})
