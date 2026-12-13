"""Experiment layout and auto-detected run state.

One run is one directory::

    experiments/<model>/<stamp>-<slug>/
        config.json   resolved hyperparameters (frozen copy of the run)
        run.json      auto-detected status label (git sha, branch, dirty, command)
        checkpoints/  tb/  report.json  report.md

The ``git`` block in ``run.json`` is never written by hand: it is detected
from the working tree at run start, so a checkpoint always has a code version
even when the model directory name stays the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from perf_pred.config.loader import _check_name, load_run_config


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


def run_dir(run_root: Path | str, model: str, slug: str, stamp: str) -> Path:
    """``experiments/<model>/<stamp>-<slug>``."""
    _check_name("model", model)
    _check_name("slug", slug)
    return Path(run_root) / model / f"{stamp}-{slug}"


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
