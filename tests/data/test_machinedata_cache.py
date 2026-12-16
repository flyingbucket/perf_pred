"""npz cache: tag, fingerprint, atomic save, tagged load."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from perf_pred.data.index import ParsedFile
from perf_pred.data.machinedata_cache import (
    SCHEMA_VERSION,
    cache_tag,
    fingerprint,
    load,
    save,
)
from perf_pred.data.schemas import MachineData, ProbeLibrary, ProgressSeries

CHANNELS = ("cycles", "branches")
BINS = {"spec": 4, "hybrid": 4}
PROBE_T = 2
C = len(CHANNELS)


def _series(bins: int, value: float, instructions: float = 0.0) -> ProgressSeries:
    return ProgressSeries(
        rates=np.full((C, bins), value, dtype=np.float32),
        instructions=instructions,
    )


def _machine_data(static: np.ndarray | None = None) -> MachineData:
    return MachineData(
        machine="magi_tp",
        data={
            "b": {"1.0GHz": {0: _series(4, 1.0, 7.0)}},
            "a": {"4.2GHz": {1: _series(4, 2.0, 9.0)}},
        },
        static=np.arange(20, dtype=np.float64) if static is None else static,
        probe_library=ProbeLibrary(
            series={
                "probe_b": {"4.2GHz": {0: _series(PROBE_T, 3.0, 5.0)}},
                "probe_a": {"1.0GHz": {1: _series(PROBE_T, 4.0, 3.0)}},
            }
        ),
    )


def _meta(**overrides) -> dict:
    meta = {
        "tag": "abc",
        "channels": list(CHANNELS),
        "bins": dict(BINS),
        "probe_T": PROBE_T,
        "max_missing_frac": 0.1,
        "source": "data/PerfCount_processed/magi_tp",
    }
    meta.update(overrides)
    return meta


def _parsed(path: Path) -> ParsedFile:
    return ParsedFile(
        path=path,
        machine="magi_tp",
        host="magi_tp",
        cpu=None,
        kind="spec",
        scheme="spec_2017",
        bench="b",
        freq="1.0GHz",
        phase=0,
    )


def _corrupt_arrays(path: Path, **changes: np.ndarray) -> None:
    with np.load(path) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    arrays.update(changes)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


# --- tag and fingerprint ----------------------------------------------------


def test_cache_tag_is_stable_and_ignores_mapping_order():
    left = cache_tag(CHANNELS, BINS, PROBE_T, "fp", 0.1)
    right = cache_tag(CHANNELS, {"hybrid": 4, "spec": 4}, PROBE_T, "fp", 0.1)
    assert left == right


def test_cache_tag_changes_with_every_input():
    base = cache_tag(CHANNELS, BINS, PROBE_T, "fp", 0.1)
    variants = {
        cache_tag(("branches", "cycles"), BINS, PROBE_T, "fp", 0.1),
        cache_tag(CHANNELS, {"spec": 8, "hybrid": 8}, PROBE_T, "fp", 0.1),
        cache_tag(CHANNELS, BINS, PROBE_T + 1, "fp", 0.1),
        cache_tag(CHANNELS, BINS, PROBE_T, "other", 0.1),
        cache_tag(CHANNELS, BINS, PROBE_T, "fp", 0.2),
    }
    assert len(variants) == 5
    assert base not in variants


def test_fingerprint_covers_path_size_and_mtime(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    first.write_text("instructions\n1\n")
    second.write_text("instructions\n2\n")

    base = fingerprint([_parsed(first), _parsed(second)])
    assert len(base) == 40
    assert base == fingerprint([_parsed(first), _parsed(second)])
    assert base != fingerprint([_parsed(second), _parsed(first)])

    second.write_text("instructions\n22\n")
    later = second.stat().st_mtime_ns + 1
    os.utime(second, ns=(later, later))
    assert fingerprint([_parsed(first), _parsed(second)]) != base


# --- round trip -------------------------------------------------------------


def test_round_trip_preserves_every_field(tmp_path):
    md = _machine_data()
    path = tmp_path / "m.npz"
    save(path, md, _meta())

    back = load(path, _meta())
    assert back is not None
    assert back.machine == md.machine
    assert np.array_equal(back.static, md.static)
    assert back.static.dtype == np.float64
    assert tuple(back.data) == ("a", "b")
    assert back.data["a"]["4.2GHz"][1].rates.dtype == np.float32
    assert back.data["a"]["4.2GHz"][1].instructions == 9.0
    assert back.data["b"]["1.0GHz"][0].instructions == 7.0
    assert np.array_equal(
        back.data["a"]["4.2GHz"][1].rates, md.data["a"]["4.2GHz"][1].rates
    )
    assert back.probe_library.names() == ("probe_a", "probe_b")
    assert back.probe_library["probe_a"]["1.0GHz"][1].instructions == 3.0
    assert np.array_equal(
        back.probe_library["probe_b"]["4.2GHz"][0].rates,
        md.probe_library["probe_b"]["4.2GHz"][0].rates,
    )


def test_save_writes_sidecar_next_to_npz(tmp_path):
    path = tmp_path / "m.npz"
    save(path, _machine_data(), _meta())

    sidecar = json.loads(path.with_suffix(".json").read_text())
    assert sidecar == {
        "schema_version": SCHEMA_VERSION,
        "machine": "magi_tp",
        "tag": "abc",
        "channels": list(CHANNELS),
        "bins": dict(BINS),
        "probe_T": PROBE_T,
        "max_missing_frac": 0.1,
        "source": "data/PerfCount_processed/magi_tp",
    }
    with np.load(path) as data:
        assert sorted(data.files) == [
            "data_bench",
            "data_freq",
            "data_instructions",
            "data_phase",
            "data_rates",
            "probe_freq",
            "probe_instructions",
            "probe_name",
            "probe_phase",
            "probe_rates",
            "static",
        ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json", "m.npz"]


def test_save_sorts_rows(tmp_path):
    path = tmp_path / "m.npz"
    save(path, _machine_data(), _meta())
    with np.load(path) as data:
        assert list(data["data_bench"]) == ["a", "b"]
        assert list(data["probe_name"]) == ["probe_a", "probe_b"]


def test_empty_machine_data_round_trips(tmp_path):
    md = MachineData(
        machine="arm_server",
        data={},
        static=np.zeros(20, dtype=np.float64),
    )
    path = tmp_path / "m.npz"
    save(path, md, _meta(tag="empty"))
    back = load(path, _meta(tag="empty"))
    assert back is not None
    assert back.data == {}
    assert back.probe_library.names() == ()


# --- miss behaviour ---------------------------------------------------------


def _saved(tmp_path, **meta_overrides) -> tuple[Path, dict]:
    path = tmp_path / "m.npz"
    meta = _meta(**meta_overrides)
    save(path, _machine_data(), meta)
    return path, meta


def test_load_miss_returns_none_for_missing_files(tmp_path):
    path, meta = _saved(tmp_path)
    assert load(tmp_path / "absent.npz", meta) is None

    path.with_suffix(".json").unlink()
    assert load(path, meta) is None


def test_load_miss_returns_none_for_corrupt_sidecar(tmp_path):
    path, meta = _saved(tmp_path)
    path.with_suffix(".json").write_text("{not json")
    assert load(path, meta) is None

    path.with_suffix(".json").write_text("[]")
    assert load(path, meta) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": 999},
        {"tag": "other"},
        {"channels": ["cycles"]},
        {"bins": {"spec": 8, "hybrid": 8}},
        {"probe_T": 3},
        {"max_missing_frac": 0.2},
        {"machine": ""},
    ],
)
def test_load_miss_returns_none_when_sidecar_disagrees(tmp_path, overrides):
    path, meta = _saved(tmp_path)
    sidecar_path = path.with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text())
    sidecar.update(overrides)
    sidecar_path.write_text(json.dumps(sidecar))
    assert load(path, meta) is None


def test_load_miss_returns_none_for_mismatched_expected_meta(tmp_path):
    path, _ = _saved(tmp_path)
    assert load(path, _meta(tag="other")) is None
    assert load(path, _meta(channels=["branches", "cycles"])) is None
    assert load(path, _meta(bins={"spec": 8, "hybrid": 8})) is None
    assert load(path, _meta(probe_T=8)) is None
    assert load(path, _meta(max_missing_frac=0.2)) is None


def test_load_miss_returns_none_for_inconsistent_arrays(tmp_path):
    path, meta = _saved(tmp_path)
    _corrupt_arrays(path, data_phase=np.zeros(1, dtype=np.int64))
    assert load(path, meta) is None


def test_load_miss_returns_none_when_array_width_disagrees_with_channels(tmp_path):
    path, meta = _saved(tmp_path)
    with np.load(path) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    arrays["data_rates"] = arrays["data_rates"][:, :1, :]
    with path.open("wb") as handle:
        np.savez(handle, **arrays)
    assert load(path, meta) is None


def test_load_miss_returns_none_for_bad_zip(tmp_path):
    path = tmp_path / "m.npz"
    save(path, _machine_data(), _meta())
    path.write_bytes(b"not a zip")
    assert load(path, _meta()) is None


# --- save validation --------------------------------------------------------


def test_save_rejects_data_rows_with_different_widths(tmp_path):
    md = _machine_data()
    md.data["c"] = {"1.0GHz": {0: _series(8, 1.0)}}
    with pytest.raises(ValueError, match="width"):
        save(tmp_path / "m.npz", md, _meta())


def test_save_rejects_probe_rows_with_different_widths(tmp_path):
    md = _machine_data()
    md.probe_library.series["probe_c"] = {"1.0GHz": {0: _series(3, 1.0)}}
    with pytest.raises(ValueError, match="width"):
        save(tmp_path / "m.npz", md, _meta())


def test_save_rejects_channel_count_mismatch(tmp_path):
    md = _machine_data()
    md.data["a"]["4.2GHz"][1] = ProgressSeries(rates=np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="channel"):
        save(tmp_path / "m.npz", md, _meta())


def test_save_rejects_width_disagreeing_with_bins(tmp_path):
    with pytest.raises(ValueError, match="bins"):
        save(tmp_path / "m.npz", _machine_data(), _meta(bins={"spec": 8, "hybrid": 8}))
