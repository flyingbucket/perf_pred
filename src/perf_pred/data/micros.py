"""Micro benchmark collection harness (plan 3 section 1).

Same measurement contract as the big programs: single thread, pinned physical
core, perf stat -I 100, no multiplexing, desktop event groups base/cache/tlb.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

from perf_pred.data.channels import CHANNELS
from perf_pred.data.progress import to_progress
from perf_pred.data.schemas import ProgressSeries

GROUPS = ["base", "cache", "tlb"]
EVENT_DIR = Path("data/machines/magi_desktop/events")


def parse_perf_csv(path: Path, run_id: str, group: str) -> pl.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 6:
            continue
        t_s, value, unit, event, enabled, pct = f[0], f[1], f[2], f[3], f[4], f[5]
        en = int(enabled)
        rows.append(
            {
                "machine": "magi_desktop",
                "spec_config": "micro",
                "benchmark": "micro",
                "size": "ref",
                "run_id": run_id,
                "event_group": group,
                "timestamp_mono_ns": int(float(t_s) * 1e9),
                "event": event,
                "value": int(value) if value not in ("", "<not counted>") else None,
                "unit": unit,
                "enabled_ns": en,
                "running_ns": int(en * float(pct) / 100),
                "enabled_pct": float(pct),
            }
        )
    return pl.DataFrame(rows)


def duration_status(dur_s: float) -> str:
    return "valid" if 5.0 <= dur_s <= 60.0 else "invalid"


def compile_micro(src: Path, bin_path: Path) -> None:
    subprocess.run(
        ["gcc", "-O2", "-march=native", "-o", str(bin_path), str(src)],
        check=True,
        capture_output=True,
    )


def _events(group: str) -> str:
    with open(EVENT_DIR / f"{group}.toml", "rb") as f:
        return ",".join(tomllib.load(f)["events"])


def collect_micro(
    bin_path: Path, micro_id: str, out_dir: Path, cores: list[int]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(i_group: tuple[int, str]) -> tuple[str, float]:
        i, group = i_group
        perf_out = out_dir / f"{group}.perf.csv"
        cmd = [
            "perf",
            "stat",
            "-I",
            "100",
            "-x,",
            "-o",
            str(perf_out),
            "-e",
            _events(group),
            "--",
            "taskset",
            "-c",
            str(cores[i]),
            str(bin_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        df = parse_perf_csv(perf_out, f"micro_{micro_id}_{group}", group)
        df.write_parquet(out_dir / f"{group}.parquet")
        dur = (df["timestamp_mono_ns"].max() - df["timestamp_mono_ns"].min()) / 1e9
        return group, float(dur)

    with ThreadPoolExecutor(max_workers=len(GROUPS)) as ex:
        results = list(ex.map(one, enumerate(GROUPS)))
    durs = [d for _, d in results]
    dfs = [pl.read_parquet(out_dir / f"{g}.parquet") for g in GROUPS]
    all_df = pl.concat(dfs)
    ok = (all_df["enabled_ns"] == all_df["running_ns"]).all()
    meta = {
        "micro_id": micro_id,
        "durations_s": dict(results),
        "duration_s": max(durs),
        "cores": cores,
        "status": "valid"
        if ok and all(duration_status(d) == "valid" for d in durs)
        else "invalid",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def load_micro_series(out_dir: Path, T_m: int = 32) -> ProgressSeries:
    df = pl.concat([pl.read_parquet(out_dir / f"{g}.parquet") for g in GROUPS])
    return to_progress(df, CHANNELS, T_m)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--src", type=Path, required=True)
    c.add_argument("--id", type=str, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--cores", type=str, default="0,1,2")
    args = ap.parse_args()
    bin_path = args.out / "bin"
    args.out.mkdir(parents=True, exist_ok=True)
    compile_micro(args.src, bin_path)
    collect_micro(bin_path, args.id, args.out, [int(x) for x in args.cores.split(",")])
    print((args.out / "meta.json").read_text())


if __name__ == "__main__":
    main()
