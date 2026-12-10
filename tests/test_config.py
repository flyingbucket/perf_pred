"""Run config, experiment layout and auto-detected git state."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from perf_pred.config import (
    build_cfg,
    file_sha256,
    git_state,
    load_run_config,
    run_dir,
    write_config_snapshot,
    write_run_meta,
)
from perf_pred.training.train import RunCfg


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    return repo


def test_config_splits_meta_and_params(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        'model = "cnn-film"\nslug = "x-1"\ndescription = "d"\n'
        'stage_epochs = [2, 1]\nmodes = ["scratch"]\nprocessed = "data/x"\n'
    )
    meta, params = load_run_config(path)
    assert meta == {
        "model": "cnn-film",
        "pipeline": "staged_cv",
        "slug": "x-1",
        "description": "d",
    }
    cfg = build_cfg(RunCfg, params)
    assert cfg.stage_epochs == (2, 1)
    assert cfg.modes == ("scratch",)
    assert cfg.processed == Path("data/x")


def test_pipeline_is_a_meta_key(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "cnn-film"\npipeline = "staged_cv"\nslug = "x"\n')
    meta, params = load_run_config(path)
    assert meta["pipeline"] == "staged_cv"
    assert "pipeline" not in params


def test_pipeline_defaults_to_the_model_default(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "transformer"\nslug = "x"\n')
    meta, _params = load_run_config(path)
    assert meta["pipeline"] == "staged_cv"


def test_unknown_model_fails_at_config_load(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "nope"\nslug = "x"\n')
    with pytest.raises(ValueError, match="unknown model.*transformer"):
        load_run_config(path)


def test_unknown_pipeline_fails_at_config_load(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "transformer"\npipeline = "nope"\nslug = "x"\n')
    with pytest.raises(ValueError, match="unknown pipeline.*staged_cv"):
        load_run_config(path)


def test_both_models_declare_the_same_pipeline(tmp_path):
    for model in ("transformer", "cnn-film"):
        path = tmp_path / f"{model}.toml"
        path.write_text(f'model = "{model}"\nslug = "x"\n')
        meta, _params = load_run_config(path)
        assert meta["pipeline"] == "staged_cv"


def test_cnn_still_accepts_single_loop(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "cnn-film"\npipeline = "single_loop"\nslug = "x"\n')
    meta, _params = load_run_config(path)
    assert meta["pipeline"] == "single_loop"


def test_transformer_rejects_single_loop(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "transformer"\npipeline = "single_loop"\nslug = "x"\n')
    with pytest.raises(ValueError, match="does not support pipeline.*staged_cv"):
        load_run_config(path)


def test_validation_can_be_skipped_for_raw_parsing(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "nope"\nslug = "x"\n')
    meta, _params = load_run_config(path, validate=False)
    assert meta == {"model": "nope", "slug": "x"}


def test_config_requires_model_and_slug(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('slug = "x"\n')
    with pytest.raises(ValueError, match="missing required key"):
        load_run_config(path)


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown config key"):
        build_cfg(RunCfg, {"epochz": 1})


def test_run_dir_layout(tmp_path):
    got = run_dir(tmp_path, "cnn-film", "plan6d", "20260101T000000Z")
    assert got == tmp_path / "cnn-film" / "20260101T000000Z-plan6d"


def test_run_dir_rejects_unsafe_names(tmp_path):
    with pytest.raises(ValueError):
        run_dir(tmp_path, "CNN Film", "x", "20260101T000000Z")


def test_git_state_detects_dirty_tree(tmp_path):
    repo = _repo(tmp_path)
    tracked = repo / "code.py"
    tracked.write_text("x = 1\n")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-qm", "init")

    clean = git_state(repo)
    assert clean["dirty"] is False
    assert len(clean["sha"]) == 40

    tracked.write_text("x = 2\n")
    assert git_state(repo)["dirty"] is True


def test_run_meta_records_git_and_config(tmp_path):
    cfg = RunCfg(model="cnn-film", slug="s", stamp="20260101T000000Z")
    d = run_dir(tmp_path, cfg.model, cfg.slug, cfg.stamp)
    write_config_snapshot(d, cfg)
    meta = write_run_meta(d, cfg, None, command=["python", "-m", "x"])

    saved = json.loads((d / "run.json").read_text())
    assert saved == meta
    assert saved["run_id"] == "20260101T000000Z-s"
    assert saved["model"] == "cnn-film"
    assert saved["git"]["sha"]
    assert saved["command"] == ["python", "-m", "x"]
    assert (d / "config.json").exists()
    assert saved["config_sha256"] is None


def test_config_sha_tracks_the_toml(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('model = "cnn-film"\nslug = "s"\n')
    cfg = RunCfg(model="cnn-film", slug="s")
    d = tmp_path / "experiments" / "cnn-film" / "s"
    meta = write_run_meta(d, cfg, path)
    assert meta["config_sha256"] == file_sha256(path)
