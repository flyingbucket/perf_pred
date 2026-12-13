"""PerfCount CSV -> ``ProgressSeries`` on an equal-instruction axis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from perf_pred.data.channels import INSTRUCTIONS_COLUMN
from perf_pred.data.decoder import (
    ShortSeries,
    bin_edges,
    bin_rates,
    decode,
    decode_frame,
)

HOST = "magi_tp"


def _csv(
    tmp_path: Path,
    *,
    inst: list[int],
    cycles: list[int] | None = None,
    extra: dict[str, list[int]] | None = None,
) -> Path:
    """Write a PerfCount-like wide CSV with one row per instruction block."""
    columns: dict[str, list[int]] = {
        INSTRUCTIONS_COLUMN: inst,
        "cpu_cycles": [1] * len(inst) if cycles is None else cycles,
    }
    if extra:
        columns.update(extra)
    path = tmp_path / "run.csv"
    header = ",".join(columns)
    rows = [
        ",".join(str(column[i]) for column in columns.values())
        for i in range(len(inst))
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return path


def test_bins_are_equal_in_instructions_not_rows(tmp_path):
    # 5 rows x 10 instructions, T=2 -> target cut at 25 instructions; rows are
    # atomic 10-instruction blocks, so bin0 takes 2 rows (20) and bin1 3 rows (30).
    rates = decode(
        _csv(tmp_path, inst=[10, 10, 10, 10, 10], cycles=[1, 1, 1, 1, 1]),
        HOST,
        ["cycles"],
        2,
    ).rates
    assert rates.shape == (1, 2)
    assert np.allclose(rates[0], 0.1)


def test_short_tail_merges_into_last_bin(tmp_path):
    # Target cut at 17.5 instructions; bin0 = 1 row (10), bin1 = 3 rows (25,
    # including the 5-instruction short tail).
    ps = decode(
        _csv(tmp_path, inst=[10, 10, 10, 5], cycles=[1, 1, 1, 1]),
        HOST,
        ["cycles"],
        2,
    )
    assert ps.rates.shape == (1, 2)
    assert np.allclose(ps.rates[0], [1 / 10, 3 / 25])


def test_exact_multiple_bins_are_not_empty(tmp_path):
    # 10 rows x 10 instructions, T=10 -> each bin is exactly one row;
    # side="left" would cut an empty bin at every cut point.
    rates = decode(
        _csv(tmp_path, inst=[10] * 10, cycles=[1] * 10),
        HOST,
        ["cycles"],
        10,
    ).rates
    assert rates.shape == (1, 10)
    assert np.allclose(rates[0], 0.1)


def test_series_shorter_than_T_is_rejected(tmp_path):
    with pytest.raises(ShortSeries):
        decode(
            _csv(tmp_path, inst=[1, 1], cycles=[1, 1]),
            HOST,
            ["cycles"],
            4,
        )


def test_missing_column_names_the_event(tmp_path):
    with pytest.raises(KeyError, match="l1_dcache_loads"):
        decode(
            _csv(tmp_path, inst=[10], cycles=[1]),
            HOST,
            ["l1_dcache_loads"],
            1,
        )


def test_missing_instructions_column_is_named(tmp_path):
    path = tmp_path / "run.csv"
    path.write_text("cpu_cycles\n1\n")
    with pytest.raises(KeyError, match=INSTRUCTIONS_COLUMN):
        decode(path, HOST, ["cycles"], 1)


def test_short_series_error_names_path_and_T(tmp_path):
    path = _csv(tmp_path, inst=[1, 1], cycles=[1, 1])
    with pytest.raises(ShortSeries) as excinfo:
        decode(path, HOST, ["cycles"], 4)
    message = str(excinfo.value)
    assert str(path) in message
    assert "T=4" in message


def test_zero_instruction_bin_is_rejected(tmp_path):
    path = _csv(tmp_path, inst=[0, 0], cycles=[1, 1])
    with pytest.raises(ShortSeries, match="no instructions"):
        decode(path, HOST, ["cycles"], 2)


def test_non_positive_T_is_rejected(tmp_path):
    path = _csv(tmp_path, inst=[10], cycles=[1])
    with pytest.raises(ValueError, match="T"):
        decode(path, HOST, ["cycles"], 0)


def test_rates_are_float32(tmp_path):
    rates = decode(
        _csv(tmp_path, inst=[10, 10], cycles=[1, 1]),
        HOST,
        ["cycles"],
        2,
    ).rates
    assert rates.dtype == np.float32


def test_channel_rows_follow_canonical_order(tmp_path):
    path = _csv(tmp_path, inst=[10, 10], cycles=[1, 1], extra={"branches": [3, 3]})
    rates = decode(path, HOST, ["branches", "cycles"], 2).rates
    assert rates.shape == (2, 2)
    assert np.allclose(rates[0], 1 / 10)
    assert np.allclose(rates[1], 3 / 10)


def test_arm_server_hyphen_header_is_used(tmp_path):
    path = _csv(
        tmp_path,
        inst=[10, 10],
        cycles=[1, 1],
        extra={"l1-dcache-loads": [5, 5]},
    )
    rates = decode(path, "arm_server", ["l1_dcache_loads"], 2).rates
    assert np.allclose(rates[0], 0.5)


def test_non_canonical_event_is_rejected(tmp_path):
    path = _csv(tmp_path, inst=[10], cycles=[1])
    with pytest.raises(ValueError, match="cycles:u"):
        decode(path, HOST, ["cycles:u"], 1)


def test_unknown_machine_is_rejected(tmp_path):
    path = _csv(tmp_path, inst=[10], cycles=[1])
    with pytest.raises(ValueError, match="nope"):
        decode(path, "nope", ["cycles"], 1)


def test_decode_frame_matches_decode(tmp_path):
    path = _csv(tmp_path, inst=[10, 10, 10, 5], cycles=[1, 2, 3, 4])
    frame = pl.read_csv(path)
    headers = {"cycles": "cpu_cycles"}
    assert np.allclose(
        decode_frame(frame, headers, T=2).rates,
        decode(path, HOST, ["cycles"], T=2).rates,
    )


def test_decode_records_total_instructions(tmp_path):
    path = _csv(tmp_path, inst=[10, 10, 10, 10], cycles=[1, 2, 3, 4])
    series = decode(path, HOST, ["cycles"], T=2)
    assert series.instructions == 40.0


def test_bin_edges_are_row_indices():
    instructions = np.array([10, 10, 10, 5])
    edges = bin_edges(instructions, 2)
    assert edges.shape == (3,)
    assert edges.tolist() == [0, 1, 4]


def test_bin_edges_cut_after_an_exact_row():
    edges = bin_edges(np.full(10, 10), 10)
    assert edges.tolist() == list(range(11))


def test_bin_rates_divides_by_instructions_per_bin():
    instructions = np.array([10, 10, 10, 5])
    counts = np.array([[1, 1, 1, 1]])
    rates = bin_rates(counts, instructions, bin_edges(instructions, 2))
    assert rates.dtype == np.float32
    assert np.allclose(rates[0], [1 / 10, 3 / 25])


def test_bin_rates_rejects_an_empty_bin():
    instructions = np.array([1, 1])
    with pytest.raises(ShortSeries):
        bin_rates(np.ones((1, 2)), instructions, bin_edges(instructions, 4))
