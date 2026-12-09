"""Run configuration, experiment layout, and auto-detected run state.

One run is one directory::

    experiments/<model>/<stamp>-<slug>/
        config.json   resolved hyperparameters (frozen copy of the run)
        run.json      auto-detected status label (git sha, branch, dirty, command)
        checkpoints/  tb/  report.json  report.md

Hyperparameters are hand-written in ``configs/<model>/<slug>.toml``.  Only
``model``, ``slug`` and ``description`` are reserved top-level keys; every key
under ``[params]`` maps to a field of the run's config dataclass::

    model = "transformer"
    slug = "end2end"
    description = "staged patch-token transformer"

    [params]
    stage_epochs = [30, 60, 90, 150]
    stage_hybrid_frac = [1.0, 0.6, 0.3, 0.0]
    modes = ["scratch", "uniform", "attn"]

The ``git`` block in ``run.json`` is never written by hand: it is detected
from the working tree at run start, so a checkpoint always has a code
version even when the model directory name stays the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
import types
from dataclasses import asdict, fields
from dataclasses import is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

META_KEYS = ("model", "pipeline", "slug", "description")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def git_state(cwd: Path | str = Path(".")) -> dict[str, Any]:
    """Current HEAD, branch and tracked-file dirtiness of the working tree."""

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=str(cwd), capture_output=True, text=True
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""

    sha = _git("rev-parse", "HEAD")
    # Untracked files (configs/, experiments/) are not a code modification.
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": sha or None,
        "short": sha[:7] if sha else None,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(status),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_stamp(now: datetime | None = None) -> str:
    """UTC run stamp, e.g. ``20261208T153000Z``."""
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def _check_name(kind: str, value: str) -> None:
    if not _NAME_RE.match(value):
        raise ValueError(f"{kind} must match {_NAME_RE.pattern!r}, got {value!r}")


def run_dir(run_root: Path | str, model: str, slug: str, stamp: str) -> Path:
    """``experiments/<model>/<stamp>-<slug>``."""
    _check_name("model", model)
    _check_name("slug", slug)
    return Path(run_root) / model / f"{stamp}-{slug}"


def validate_run_meta(meta: dict[str, Any]) -> str:
    """Reject an unknown model/pipeline pair and resolve the default pipeline.

    Returns the concrete pipeline name and writes it back to ``meta`` so a
    loaded config always states both choices.  Imports are local: the config
    module stays importable without torch for pure path utilities.
    """
    from perf_pred.models.registry import get_model
    from perf_pred.training.pipelines import get_pipeline

    model = str(meta["model"])
    spec = get_model(model)
    pipeline = str(meta.get("pipeline") or spec.default_pipeline)
    get_pipeline(pipeline)
    if pipeline not in spec.allowed_pipelines:
        raise ValueError(
            f"model {model!r} does not support pipeline {pipeline!r}; "
            f"allowed: {sorted(spec.allowed_pipelines)}"
        )
    meta["pipeline"] = pipeline
    return pipeline


def load_run_config(
    path: Path | str, *, validate: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse a TOML run config into ``(meta, params)``.

    With ``validate`` (the default) the model and pipeline names are checked
    against the registries here, before any data is loaded.
    """
    path = Path(path)
    doc = tomllib.loads(path.read_text())
    meta = {k: doc.pop(k) for k in META_KEYS if k in doc}
    missing = [k for k in ("model", "slug") if not meta.get(k)]
    if missing:
        raise ValueError(f"{path}: missing required key(s) {missing}")
    _check_name("model", str(meta["model"]))
    _check_name("slug", str(meta["slug"]))
    if set(doc) == {"params"}:
        doc = doc["params"]
    if validate:
        validate_run_meta(meta)
    return meta, doc


def _coerce(value: Any, hint: Any) -> Any:
    if hint is None:
        return value
    origin = get_origin(hint)
    if origin in (types.UnionType, Union):
        options = [a for a in get_args(hint) if a is not type(None)]
        return _coerce(value, options[0]) if len(options) == 1 else value
    if hint is Path and isinstance(value, str):
        return Path(value)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def build_cfg(cls: type, params: dict[str, Any]) -> Any:
    """Instantiate a run-config dataclass, converting paths and tuples.

    Unknown keys are rejected: a typo in a TOML file must fail before training
    starts, not silently leave the default value in place.
    """
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(params) - known)
    if unknown:
        raise ValueError(
            f"{cls.__name__}: unknown config key(s) {unknown}; known keys: {sorted(known)}"
        )
    return cls(**{k: _coerce(v, hints.get(k)) for k, v in params.items()})


def write_run_meta(
    run_dir: Path,
    cfg: Any,
    config_path: Path | str | None = None,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Write ``run.json``: the state label of one run directory."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": run_dir.name,
        "model": getattr(cfg, "model", None),
        "slug": getattr(cfg, "slug", None),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "config_file": str(config_path) if config_path else None,
        "config_sha256": file_sha256(config_path)
        if config_path and Path(config_path).exists()
        else None,
        "command": list(command if command is not None else sys.argv),
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def write_config_snapshot(run_dir: Path, cfg: Any) -> Path:
    """Freeze the resolved hyperparameters next to the run."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.json"
    path.write_text(json.dumps(asdict(cfg), default=str, indent=2))
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="perf_pred.config")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("path", help="print the experiment directory a config will use")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-root", type=Path, default=Path("experiments"))
    p.add_argument("--stamp", default=None)
    args = ap.parse_args(argv)
    meta, _params = load_run_config(args.config)
    print(
        run_dir(
            args.run_root, meta["model"], meta["slug"], args.stamp or default_stamp()
        )
    )


if __name__ == "__main__":
    main()
