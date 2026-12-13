"""Run config: meta, data, pairing and the selected pipeline table."""

from __future__ import annotations

from pathlib import Path

import pytest

from perf_pred.config import load_experiment
from perf_pred.training.pipelines import staged_cv
from perf_pred.training.train import _override_epochs

TOML = """\
model = "transformer"
pipeline = "staged_cv"
slug = "demo"

[params]
lr = 0.001

[data]
machines = ["magi_tp", "magi_desktop"]

[pairing]
mode = "directed"
pairs = [
  { src = "magi_tp", dst = "magi_desktop" },
]

[pipelines.staged_cv]
folds = 2
epochs = 7
"""


def _write(tmp_path: Path, text: str = TOML) -> Path:
    path = tmp_path / "run.toml"
    path.write_text(text)
    return path


def test_load_experiment_parses_every_block(tmp_path):
    loaded = load_experiment(_write(tmp_path))
    assert loaded.meta["pipeline"] == "staged_cv"
    assert loaded.params == {"lr": 0.001}
    assert loaded.data.machines == ("magi_tp", "magi_desktop")
    assert loaded.pairing.pairs[0].src == "magi_tp"
    assert isinstance(loaded.pipeline, staged_cv.Cfg)
    assert loaded.pipeline.folds == 2 and loaded.pipeline.epochs == 7


def test_pipeline_table_must_match_selected_pipeline(tmp_path):
    text = TOML.replace("[pipelines.staged_cv]", "[pipelines.single_loop]")
    with pytest.raises(ValueError, match="pipelines"):
        load_experiment(_write(tmp_path, text))


def test_unknown_pipeline_key_fails(tmp_path):
    text = TOML.replace("folds = 2", "folds = 2\nffolds = 3")
    with pytest.raises(ValueError, match="unknown config key"):
        load_experiment(_write(tmp_path, text))


def test_override_epochs_sets_every_epoch_field(tmp_path):
    loaded = load_experiment(_write(tmp_path))
    _override_epochs(loaded, 1)
    assert loaded.pipeline.epochs == 1


def test_unknown_top_level_key_fails(tmp_path):
    text = TOML.replace('slug = "demo"', 'slug = "demo"\nstray = 1')
    with pytest.raises(ValueError, match="unknown top-level"):
        load_experiment(_write(tmp_path, text))
