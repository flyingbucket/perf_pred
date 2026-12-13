"""``[data]`` block parsing: defaults, normalisation and early validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from perf_pred.config.data import (
    DEFAULT_CHANNELS,
    DEFAULT_BINS,
    DataCfg,
    load_data_cfg,
    parse_data_cfg,
)


def test_defaults_cover_the_data_layer_contract():
    cfg = parse_data_cfg({})
    assert cfg.perfcount_root == Path("data/PerfCount_processed")
    assert cfg.machines_root == Path("data/machines")
    assert cfg.cache_dir == Path("data/cache")
    assert cfg.channels == DEFAULT_CHANNELS
    assert cfg.machines == ()
    assert cfg.bins == DEFAULT_BINS
    assert cfg.max_missing_frac == 0.1


def test_paths_are_coerced_from_strings():
    cfg = parse_data_cfg(
        {
            "perfcount_root": "corpus",
            "machines_root": "meta/machines",
            "cache_dir": "meta/cache",
        }
    )
    assert cfg.perfcount_root == Path("corpus")
    assert cfg.machines_root == Path("meta/machines")
    assert cfg.cache_dir == Path("meta/cache")


def test_channels_are_sorted_into_table_order_and_deduplicated():
    cfg = parse_data_cfg({"channels": ["branches", "cycles", "branches"]})
    assert cfg.channels == ("cycles", "branches")


def test_unknown_channel_fails_before_any_csv_read():
    with pytest.raises(ValueError, match="unknown event"):
        parse_data_cfg({"channels": ["cycles", "made_up_event"]})


def test_machines_keep_config_order_and_must_be_known():
    cfg = parse_data_cfg({"machines": ["magi_desktop", "magi_tp", "magi_tp"]})
    assert cfg.machines == ("magi_desktop", "magi_tp")
    with pytest.raises(ValueError, match="unknown machine"):
        parse_data_cfg({"machines": ["magi_tp", "not_a_machine"]})


def test_bins_must_hold_exactly_three_positive_widths():
    with pytest.raises(ValueError, match="bins"):
        parse_data_cfg({"bins": {"spec": 1024, "probe": 64}})
    with pytest.raises(ValueError, match="bins"):
        parse_data_cfg({"bins": {"spec": 1024, "hybrid": 1024, "probe": 64, "x": 1}})
    with pytest.raises(ValueError, match="bins"):
        parse_data_cfg({"bins": {"spec": 0, "hybrid": 0, "probe": 64}})


def test_spec_and_hybrid_must_match():
    with pytest.raises(ValueError, match="hybrid"):
        parse_data_cfg({"bins": {"spec": 1024, "hybrid": 512, "probe": 64}})


def test_max_missing_frac_must_be_a_fraction():
    parse_data_cfg({"max_missing_frac": 0})
    parse_data_cfg({"max_missing_frac": 1.0})
    for bad in (-0.1, 1.1, "half"):
        with pytest.raises(ValueError, match="max_missing_frac"):
            parse_data_cfg({"max_missing_frac": bad})


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        parse_data_cfg({"cache_path": "data/cache"})


def test_direct_construction_like_parsing_is_validated():
    with pytest.raises(ValueError, match="bins"):
        DataCfg(bins={"spec": 1024})


def test_load_data_cfg_reads_only_the_data_block(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        'model = "transformer"\n'
        'slug = "x"\n'
        "[data]\n"
        'cache_dir = "c"\n'
        'machines = ["magi_tp"]\n',
        encoding="utf-8",
    )
    cfg = load_data_cfg(path)
    assert cfg.cache_dir == Path("c")
    assert cfg.machines == ("magi_tp",)
    assert cfg.channels == DEFAULT_CHANNELS


def test_load_data_cfg_defaults_when_block_is_absent(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "transformer"\nslug = "x"\n', encoding="utf-8")
    assert load_data_cfg(path) == parse_data_cfg({})
