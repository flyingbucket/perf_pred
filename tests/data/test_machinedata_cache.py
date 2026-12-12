"""npz cache codec for ``MachineData``: tag, atomic save, tagged load."""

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
from perf_pred.data.schemas import MachineData, ProgressSeries

CHANNELS = ["cycles:u"]
BINS = {"spec": 4, "hybrid": 4}


def _ps(T: int = 4, value: float = 1.0) -> ProgressSeries:
    return ProgressSeries(rates=np.full((1, T), value, dtype=np.float32))


def _machine_data() -> MachineData:
    return MachineData(
        machine="magi_tp",
        data={
            "b": {"1.0GHz": {0: _ps(4, 1.0)}},
            "a": {"4.2GHz": {1: _ps(4, 2.0)}},
        },
        static=np.arange(16, dtype=np.float64),
        probe_library={
            "probe_b": {"4.2GHz": {0: _ps(2, 3.0)}},
            "probe_a": {"1.0GHz": {1: _ps(2, 4.0)}},
        },
    )


def _meta(**overrides) -> dict:
    meta = {
        "tag": "abc",
        "channels": list(CHANNELS),
        "bins": dict(BINS),
        "probe_T": 2,
        "source": "data/PerfCount_processed/magi_tp",
    }
    meta.update(overrides)
    return meta


def _expect(**overrides) -> dict:
    expect = {
        "tag": "abc",
        "channels": list(CHANNELS),
        "bins": dict(BINS),
        "probe_T": 2,
    }
    expect.update(overrides)
    return expect


# --- brief tests, values verbatim -------------------------------------------


def test_round_trip_preserves_values(tmp_path):
    md = _machine_data()
    save(tmp_path / "m.npz", md, {"tag": "abc"})
    back = load(
        tmp_path / "m.npz",
        {
            "tag": "abc",
            "channels": ["cycles:u"],
            "bins": {"spec": 4, "hybrid": 4},
            "probe_T": 2,
        },
    )
    assert np.allclose(
        back.data["b"]["1.0GHz"][0].rates,
        md.data["b"]["1.0GHz"][0].rates,
    )


def test_tag_mismatch_is_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), {"tag": "abc"})
    assert load(tmp_path / "m.npz", {"tag": "def"}) is None


def test_channel_change_forces_a_miss(tmp_path):
    save(
        tmp_path / "m.npz",
        _machine_data(),
        {"tag": "abc", "channels": ["cycles:u"]},
    )
    assert (
        load(
            tmp_path / "m.npz",
            {"tag": "abc", "channels": ["branches:u"]},
        )
        is None
    )


# --- full round trip --------------------------------------------------------


def test_full_round_trip_restores_data_probes_and_static(tmp_path):
    md = _machine_data()
    save(tmp_path / "m.npz", md, _meta())
    back = load(tmp_path / "m.npz", _expect())

    assert back is not None
    assert back.machine == md.machine
    assert set(back.data) == set(md.data)
    for bench in md.data:
        for freq in md.data[bench]:
            for phase in md.data[bench][freq]:
                np.testing.assert_array_equal(
                    back.data[bench][freq][phase].rates,
                    md.data[bench][freq][phase].rates,
                )
    assert set(back.probe_library) == set(md.probe_library)
    for name in md.probe_library:
        for freq in md.probe_library[name]:
            for phase in md.probe_library[name][freq]:
                np.testing.assert_array_equal(
                    back.probe_library[name][freq][phase].rates,
                    md.probe_library[name][freq][phase].rates,
                )
    np.testing.assert_array_equal(back.static, md.static)
    phase_keys = (
        phase
        for table in back.data.values()
        for freq_table in table.values()
        for phase in freq_table
    )
    assert all(isinstance(phase, int) for phase in phase_keys)


def test_rates_and_probe_rates_are_float32_in_the_npz(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    with np.load(tmp_path / "m.npz") as z:
        assert z["rates"].dtype == np.float32
        assert z["probe_rates"].dtype == np.float32
        assert z["rates"].shape == (2, 1, 4)
        assert z["probe_rates"].shape == (2, 1, 2)


def test_sidecar_is_written_beside_the_npz(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    sidecar = json.loads((tmp_path / "m.json").read_text())
    assert sidecar == {
        "schema_version": SCHEMA_VERSION,
        "machine": "magi_tp",
        "tag": "abc",
        "channels": ["cycles:u"],
        "bins": {"spec": 4, "hybrid": 4},
        "probe_T": 2,
        "source": "data/PerfCount_processed/magi_tp",
    }


# --- metadata misses --------------------------------------------------------


def test_bin_change_forces_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    assert load(tmp_path / "m.npz", _expect(bins={"spec": 8, "hybrid": 8})) is None


def test_extra_probe_bin_entry_forces_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    assert (
        load(
            tmp_path / "m.npz",
            _expect(bins={"spec": 4, "hybrid": 4, "probe": 2}),
        )
        is None
    )


def test_probe_T_change_forces_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    assert load(tmp_path / "m.npz", _expect(probe_T=4)) is None


def test_channel_order_forces_a_miss(tmp_path):
    channels = ["cycles:u", "branches:u"]
    save(tmp_path / "m.npz", _machine_data(), _meta(channels=channels))
    assert load(tmp_path / "m.npz", _expect(channels=channels[::-1])) is None


def test_schema_version_change_forces_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    sidecar_path = tmp_path / "m.json"
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["schema_version"] = SCHEMA_VERSION + 1
    sidecar_path.write_text(json.dumps(sidecar))
    assert load(tmp_path / "m.npz", _expect()) is None


def test_missing_sidecar_is_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    (tmp_path / "m.json").unlink()
    assert load(tmp_path / "m.npz", _expect()) is None


def test_missing_npz_is_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    (tmp_path / "m.npz").unlink()
    assert load(tmp_path / "m.npz", _expect()) is None


def test_corrupt_sidecar_is_a_miss(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    (tmp_path / "m.json").write_text("{")
    assert load(tmp_path / "m.npz", _expect()) is None


# --- storable invariants ----------------------------------------------------


def test_save_rejects_a_width_that_differs_from_bins(tmp_path):
    with pytest.raises(ValueError, match="width"):
        save(tmp_path / "m.npz", _machine_data(), _meta(bins={"spec": 2, "hybrid": 2}))


def test_save_rejects_unequal_spec_and_hybrid_bins(tmp_path):
    with pytest.raises(ValueError, match="spec.*hybrid|hybrid.*spec"):
        save(tmp_path / "m.npz", _machine_data(), _meta(bins={"spec": 4, "hybrid": 8}))


def test_save_rejects_mixed_widths_for_one_kind(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={
            "a": {"1.0GHz": {0: _ps(4)}},
            "b": {"1.0GHz": {0: _ps(8)}},
        },
        static=np.zeros(16),
        probe_library={},
    )
    with pytest.raises(ValueError, match="width"):
        save(tmp_path / "m.npz", md, {"tag": "abc", "channels": ["cycles:u"]})


def test_save_rejects_mixed_spec_and_hybrid_widths(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={
            "a": {"1.0GHz": {0: _ps(4)}},
            "b": {"1.0GHz": {0: _ps(8)}},
        },
        static=np.zeros(16),
        probe_library={},
    )
    meta = {
        "tag": "abc",
        "channels": ["cycles:u"],
        "kinds": {
            ("a", "1.0GHz", 0): "spec",
            ("b", "1.0GHz", 0): "hybrid",
        },
    }
    with pytest.raises(ValueError, match="spec.*hybrid|hybrid.*spec"):
        save(tmp_path / "m.npz", md, meta)


def test_save_rejects_probe_width_that_differs_from_probe_T(tmp_path):
    with pytest.raises(ValueError, match="probe"):
        save(tmp_path / "m.npz", _machine_data(), _meta(probe_T=4))


def test_save_rejects_inconsistent_channel_counts(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={
            "a": {"1.0GHz": {0: ProgressSeries(np.zeros((1, 4), np.float32))}},
            "b": {"1.0GHz": {0: ProgressSeries(np.zeros((2, 4), np.float32))}},
        },
        static=np.zeros(16),
        probe_library={},
    )
    with pytest.raises(ValueError, match="channel"):
        save(tmp_path / "m.npz", md, {"tag": "abc"})


def test_save_rejects_probe_channels_that_differ_from_data(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={"a": {"1.0GHz": {0: _ps()}}},
        static=np.zeros(16),
        probe_library={
            "probe": {"1.0GHz": {0: ProgressSeries(np.zeros((2, 2), np.float32))}}
        },
    )
    with pytest.raises(ValueError, match="channel"):
        save(tmp_path / "m.npz", md, {"tag": "abc"})


# --- on-disk ordering -------------------------------------------------------


def test_npz_key_columns_are_sorted(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={
            "z": {"1.0GHz": {2: _ps()}},
            "a": {"2.0GHz": {1: _ps()}},
            "m": {"1.0GHz": {0: _ps()}},
        },
        static=np.zeros(16),
        probe_library={
            "zz": {"1.0GHz": {0: _ps(2)}},
            "aa": {"1.0GHz": {0: _ps(2)}},
        },
    )
    save(tmp_path / "m.npz", md, _meta())
    with np.load(tmp_path / "m.npz") as z:
        assert z["bench"].tolist() == ["a", "m", "z"]
        assert z["probe_name"].tolist() == ["aa", "zz"]


def test_kind_is_stored_and_sorts_before_bench(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={
            "a": {"1.0GHz": {0: _ps()}},
            "z": {"1.0GHz": {0: _ps()}},
        },
        static=np.zeros(16),
        probe_library={},
    )
    meta = _meta(
        kinds={
            ("a", "1.0GHz", 0): "hybrid",
            ("z", "1.0GHz", 0): "spec",
        }
    )
    save(tmp_path / "m.npz", md, meta)
    with np.load(tmp_path / "m.npz") as z:
        assert z["kind"].tolist() == ["hybrid", "spec"]
        assert z["bench"].tolist() == ["a", "z"]


def test_empty_machine_round_trips(tmp_path):
    md = MachineData(
        machine="magi_tp",
        data={},
        static=np.zeros(16),
        probe_library={},
    )
    meta = {
        "tag": "abc",
        "channels": [],
        "bins": {"spec": 4, "hybrid": 4},
        "probe_T": 0,
    }
    save(tmp_path / "m.npz", md, meta)
    back = load(tmp_path / "m.npz", meta)
    assert back is not None
    assert back.data == {}
    assert back.probe_library == {}
    np.testing.assert_array_equal(back.static, md.static)


# --- atomic write -----------------------------------------------------------


def test_failure_during_npz_write_leaves_the_old_file_intact(
    tmp_path, monkeypatch
):
    path = tmp_path / "m.npz"
    path.write_bytes(b"old")

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("perf_pred.data.machinedata_cache.np.savez", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        save(path, _machine_data(), _meta())

    assert path.read_bytes() == b"old"
    assert not Path(f"{path}.tmp").exists()
    assert not (tmp_path / "m.json").exists()
    assert not (tmp_path / "m.json.tmp").exists()


def test_successful_save_leaves_no_temporary_files(tmp_path):
    save(tmp_path / "m.npz", _machine_data(), _meta())
    assert (tmp_path / "m.npz").exists()
    assert (tmp_path / "m.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


# --- cache tag --------------------------------------------------------------


def test_cache_tag_is_deterministic():
    assert cache_tag(CHANNELS, BINS, 2, "fp") == cache_tag(
        tuple(CHANNELS), dict(BINS), 2, "fp"
    )


def test_cache_tag_is_a_sha1_hex_digest():
    tag = cache_tag(CHANNELS, BINS, 2, "fp")
    assert len(tag) == 40
    int(tag, 16)


def test_cache_tag_changes_with_every_component():
    base = cache_tag(CHANNELS, BINS, 2, "fp")
    assert base != cache_tag(["branches:u"], BINS, 2, "fp")
    assert base != cache_tag(CHANNELS + ["branches:u"], BINS, 2, "fp")
    assert base != cache_tag(CHANNELS, {"spec": 8, "hybrid": 8}, 2, "fp")
    assert base != cache_tag(CHANNELS, {"spec": 4, "hybrid": 4, "probe": 2}, 2, "fp")
    assert base != cache_tag(CHANNELS, BINS, 4, "fp")
    assert base != cache_tag(CHANNELS, BINS, 2, "other")


def test_cache_tag_ignores_bin_mapping_order():
    assert cache_tag(CHANNELS, {"spec": 4, "hybrid": 4}, 2, "fp") == cache_tag(
        CHANNELS, {"hybrid": 4, "spec": 4}, 2, "fp"
    )


# --- fingerprint ------------------------------------------------------------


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


def test_fingerprint_is_a_sha1_hex_digest(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x")
    digest = fingerprint([_parsed(path)])
    assert len(digest) == 40
    int(digest, 16)


def test_fingerprint_changes_with_size(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x")
    before = fingerprint([_parsed(path)])
    path.write_text("xx")
    assert fingerprint([_parsed(path)]) != before


def test_fingerprint_changes_with_mtime(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x")
    before = fingerprint([_parsed(path)])
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert fingerprint([_parsed(path)]) != before


def test_fingerprint_changes_with_path(tmp_path):
    left = tmp_path / "a.csv"
    right = tmp_path / "b.csv"
    left.write_text("same")
    right.write_text("same")
    os.utime(left, ns=(1, 1))
    os.utime(right, ns=(1, 1))
    assert fingerprint([_parsed(left)]) != fingerprint([_parsed(right)])


def test_fingerprint_depends_on_file_order(tmp_path):
    left = tmp_path / "a.csv"
    right = tmp_path / "b.csv"
    left.write_text("a")
    right.write_text("b")
    assert fingerprint([_parsed(left), _parsed(right)]) != fingerprint(
        [_parsed(right), _parsed(left)]
    )
