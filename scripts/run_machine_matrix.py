#!/usr/bin/env python
"""Run a matrix of machine-pair experiments from one base config.

Each cell is a copy of the base TOML with a few keys overridden, so the
comparison is one config file plus the axis that is being swept.  Reports land
in the usual ``experiments/<model>/<stamp>-<slug>`` directory.

Examples::

    # five stem policies at a fixed replay ratio
    python scripts/run_machine_matrix.py \
        --config configs/transformer/cross_machine.toml \
        --axis stem --slug-prefix stem

    # replay sweep afterwards
    python scripts/run_machine_matrix.py \
        --config configs/transformer/cross_machine.toml \
        --base stem_update_f1=freeze --base stem_update_f2=freeze \
        --axis replay --slug-prefix replay
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

#: (label, overrides) for each axis.  Labels become the report slug suffix.
AXES: dict[str, list[tuple[str, dict[str, object]]]] = {
    # F1 = PerfCount -> magi_train, F2 = magi_test -> magi_train.
    "stem": [
        ("t-t", {"stem_update_f1": "train", "stem_update_f2": "train"}),
        ("f-f", {"stem_update_f1": "freeze", "stem_update_f2": "freeze"}),
        ("m-m", {"stem_update_f1": "momentum", "stem_update_f2": "momentum"}),
        ("f-t", {"stem_update_f1": "freeze", "stem_update_f2": "train"}),
        ("t-f", {"stem_update_f1": "train", "stem_update_f2": "freeze"}),
    ],
    "replay": [
        ("r0.0", {"ft2_replay": 0.0}),
        ("r0.3", {"ft2_replay": 0.3}),
        ("r0.6", {"ft2_replay": 0.6}),
    ],
}


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return repr(value)


def _override(text: str, key: str, value: object) -> str:
    """Replace one ``key = ...`` line, or append it to the params table."""
    line = f"{key} = {_toml_value(value)}"
    out = []
    replaced = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith(f"{key} =") or stripped.startswith(f"{key}="):
            indent = raw[: len(raw) - len(raw.lstrip())]
            out.append(f"{indent}{line}")
            replaced = True
        else:
            out.append(raw)
    if not replaced:
        out.append(line)
    return "\n".join(out) + "\n"


def _parse_set(items: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--base/--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parsed = tomllib.loads(f"x = {raw}")["x"]
        out[key.strip()] = parsed
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--axis", choices=sorted(AXES), required=True)
    ap.add_argument("--slug-prefix", default=None)
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--base", action="append", default=[], help="key=value for every cell")
    ap.add_argument("--set", action="append", default=[], help="extra per-run override")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--continue-on-error",
        action="store_true",
        help="run every cell even if one fails",
    )
    args = ap.parse_args()

    base = args.config.read_text()
    over = _parse_set(args.base + args.set)
    for key, value in over.items():
        base = _override(base, key, value)
    prefix = args.slug_prefix or args.axis
    stamp = args.stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    cells = AXES[args.axis]
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="matrix-", dir="/tmp/opencode") as tmp:
        for label, cell in cells:
            slug = f"{prefix}-{label}"
            text = base
            for key, value in cell.items():
                text = _override(text, key, value)
            text = _override(text, "slug", slug)
            path = Path(tmp) / f"{slug}.toml"
            path.write_text(text)
            cmd = [
                sys.executable,
                "-m",
                "perf_pred.training.train",
                "--config",
                str(path),
                "--stamp",
                stamp,
            ]
            print(f"=== {slug} ===", flush=True)
            print(" ".join(cmd), flush=True)
            if args.dry_run:
                continue
            started = time.time()
            proc = subprocess.run(cmd)
            took = time.time() - started
            print(f"=== {slug} exit {proc.returncode} in {took:.0f}s ===", flush=True)
            if proc.returncode != 0:
                failures.append(slug)
                if not args.continue_on_error:
                    raise SystemExit(f"{slug} failed; stopping matrix")
    if failures:
        raise SystemExit(f"failed cells: {', '.join(failures)}")


if __name__ == "__main__":
    main()
