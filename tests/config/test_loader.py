"""Run-config loader: reserved keys, params block and ``[data]`` validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from perf_pred.config import DataCfg, load_run_config, parse_data_cfg
from perf_pred.config.loader import build_cfg

TOML = """\
model = "transformer"
slug = "demo"
description = "x"

[params]
lr = 0.001

[data]
cache_dir = "c"
machines = ["magi_tp"]
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_meta_and_params_are_split(tmp_path):
    meta, params = load_run_config(_write(tmp_path, TOML), validate=False)
    assert meta == {"model": "transformer", "slug": "demo", "description": "x"}
    assert params == {"lr": 0.001}


def test_data_block_is_validated_but_not_returned(tmp_path):
    path = _write(tmp_path, TOML)
    _meta, params = load_run_config(path, validate=False)
    assert "data" not in params
    cfg = parse_data_cfg({"cache_dir": "c", "machines": ["magi_tp"]})
    assert cfg == DataCfg(cache_dir=Path("c"), machines=("magi_tp",))


def test_bad_data_block_fails_at_load(tmp_path):
    with pytest.raises(ValueError, match="unknown machine"):
        load_run_config(
            _write(tmp_path, TOML.replace('"magi_tp"', '"nope"')), validate=False
        )


def test_params_block_without_data_still_works(tmp_path):
    text = 'model = "transformer"\nslug = "x"\n\n[params]\nlr = 0.1\n'
    meta, params = load_run_config(_write(tmp_path, text), validate=False)
    assert meta["slug"] == "x" and params == {"lr": 0.1}


def test_missing_required_meta_names_the_key(tmp_path):
    with pytest.raises(ValueError, match="slug"):
        load_run_config(_write(tmp_path, 'model = "transformer"\n'), validate=False)


def test_build_cfg_rejects_unknown_keys(tmp_path):
    from dataclasses import dataclass

    @dataclass
    class Cfg:
        lr: float = 0.1

    assert build_cfg(Cfg, {"lr": 0.2}) == Cfg(0.2)
    with pytest.raises(ValueError, match="unknown config key"):
        build_cfg(Cfg, {"lrr": 0.2})
