"""``scripts/build_magi_perfcount.py``: long-form magi parquet -> PerfCount CSV."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import polars as pl

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_magi_perfcount.py"

SCHEMA = {
    "machine": pl.Utf8,
    "spec_config": pl.Utf8,
    "benchmark": pl.Utf8,
    "size": pl.Utf8,
    "run_id": pl.Utf8,
    "event_group": pl.Utf8,
    "timestamp_mono_ns": pl.Int64,
    "event": pl.Utf8,
    "value": pl.Int64,
    "unit": pl.Utf8,
    "enabled_ns": pl.Int64,
    "running_ns": pl.Int64,
    "enabled_pct": pl.Float64,
}


def _module():
    spec = importlib.util.spec_from_file_location("build_magi_perfcount", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(group: str, event: str, values: list[int], start_ns: int, step_ns: int) -> list[dict]:
    rows = []
    for i, value in enumerate(values):
        rows.append(
            {
                "machine": "magi_tp",
                "spec_config": "cfg",
                "benchmark": "500.perlbench_r",
                "size": "train",
                "run_id": f"20260101T000000Z_{group}_r01",
                "event_group": group,
                "timestamp_mono_ns": start_ns + i * step_ns,
                "event": event,
                "value": value,
                "unit": "count",
                "enabled_ns": step_ns,
                "running_ns": step_ns,
                "enabled_pct": 100.0,
            }
        )
    return rows


def _parquet(
    tmp_path: Path,
    n: int = 10,
    instr: int = 4_000_000,
    cycles: int = 12_000_000,
    branch_misses: int = 5,
) -> Path:
    # Event groups sampled in separate, non-overlapping time windows, the way
    # magi runs them.
    rows = _rows(
        "base",
        "cpu_core/instructions/u",
        [instr] * n,
        start_ns=1_000_000_000,
        step_ns=100_000_000,
    )
    rows += _rows(
        "base",
        "cpu_core/cycles/u",
        [cycles] * n,
        start_ns=1_000_000_000,
        step_ns=100_000_000,
    )
    rows += _rows(
        "branch_miss",
        "cpu_core/branch-misses/u",
        [branch_misses] * n,
        start_ns=5_000_000_000,
        step_ns=100_000_000,
    )
    # A single event in the whole run: its per-row share is 0.25, so rounding
    # each interval separately would drop it entirely.
    rows += _rows(
        "system",
        "major-faults/u",
        [0] * (n - 1) + [1],
        start_ns=9_000_000_000,
        step_ns=100_000_000,
    )
    # Wall-clock duration: must not reach the output.
    rows += _rows(
        "system",
        "task-clock:u",
        [100] * n,
        start_ns=9_000_000_000,
        step_ns=100_000_000,
    )
    path = tmp_path / "500.perlbench_r_train.parquet"
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(path)
    return path


def test_convert_emits_one_row_per_step(tmp_path: Path):
    mod = _module()
    table, meta = mod.convert_file(_parquet(tmp_path), 10_000_000)
    assert meta["rows"] == 4  # 40M retired instructions, 4 whole 10M blocks
    assert meta["last_block"] == 10_000_000
    assert table.height == 4
    assert table["instructions"].to_list() == [10_000_000] * 4
    assert table["sample_index"].to_list() == [0, 1, 2, 3]


def test_partial_tail_block_is_kept(tmp_path: Path):
    mod = _module()
    # 9 x 5M = 45M instructions: four full blocks plus a 5M tail.
    path = _parquet(tmp_path, n=9, instr=5_000_000, cycles=15_000_000)
    table, meta = mod.convert_file(path, 10_000_000)
    assert meta["i_total"] == 45_000_000
    assert meta["rows"] == 5
    assert meta["last_block"] == 5_000_000
    assert table["instructions"].to_list() == [10_000_000] * 4 + [5_000_000]
    # Counts in the tail block survive: 45M instructions, 3 cycles each.
    assert table["cpu_cycles"].sum() == 135_000_000


def test_wall_clock_columns_are_dropped(tmp_path: Path):
    mod = _module()
    table, meta = mod.convert_file(_parquet(tmp_path), 10_000_000)
    assert "task_clock" not in table.columns
    assert meta["dropped_wall_clock"] == ["task-clock:u"]


def test_counts_are_conserved_across_event_groups(tmp_path: Path):
    mod = _module()
    table, _ = mod.convert_file(_parquet(tmp_path), 10_000_000)
    assert table["cpu_cycles"].sum() == 120_000_000
    # 3 cycles per instruction on every row.
    assert table["cpu_cycles"].to_list() == [30_000_000] * 4


def test_rare_counters_survive_rounding(tmp_path: Path):
    mod = _module()
    table, _ = mod.convert_file(_parquet(tmp_path), 10_000_000)
    # 50 branch misses over 40M instructions is below one per row.
    assert table["branch_misses"].sum() == 50
    # A lone page fault must not round away to zero.
    assert table["major_faults"].sum() == 1


def test_event_column_maps_perfcount_spellings():
    mod = _module()
    assert mod.event_column("cpu_core/L1-dcache-loads/u") == "l1_dcache_loads"
    assert mod.event_column("cpu_core/cycles/u") == "cpu_cycles"
    assert mod.event_column("cpu_core/inst_retired.any/u") == "inst_retired_any"
    assert mod.event_column("context-switches:u") == "context_switches"


def test_select_r01_prefers_lowest_repeat(tmp_path: Path):
    mod = _module()
    df = pl.DataFrame(
        _rows("base", "cpu_core/instructions/u", [1, 1], 0, 100), schema=SCHEMA
    ).with_columns(pl.lit("x_r02").alias("run_id"))
    df = pl.concat(
        [df, df.with_columns(pl.lit("x_r01").alias("run_id"))]
    )
    picked = mod.select_r01(df)
    assert picked["run_id"].unique().to_list() == ["x_r01"]


def test_hybrid_jobs_use_phase0_micro_layout(tmp_path: Path):
    mod = _module()
    processed = tmp_path / "processed"
    (processed / "magi_tp").mkdir(parents=True)
    for stem in ("hybrid_cfg007_r_micro", "probe_tlb_2m_r_micro"):
        (processed / "magi_tp" / f"{stem}.parquet").write_bytes(b"stub")
    jobs = mod._hybrid_jobs(processed, tmp_path / "out", "magi_tp")
    assert len(jobs) == 1
    job = jobs[0]
    assert job.kind == "hybrid"
    assert job.benchmark == "hybrid_cfg007"
    assert job.phase == 0
    assert job.size == "micro"
    assert job.out_path == (
        tmp_path
        / "out"
        / "magi_tp"
        / "hybrid"
        / "hybrid_4.2GHz"
        / "aligned_hybrid_cfg007_4.2GHz_phase0.csv"
    )


def test_compositions_are_copied_per_cfg(tmp_path: Path):
    mod = _module()
    raw = tmp_path / "raw"
    run_dir = raw / "magi_tp" / "hybrid_microbench" / "hybrid_cfg007_r" / "micro"
    label = b'{"segments": [{"name": "tt"}]}\n'
    for group in ("base", "cache_l1"):
        group_dir = run_dir / f"20260101T000000Z_micro_mem_{group}_r01"
        group_dir.mkdir(parents=True)
        (group_dir / "composition.json").write_bytes(label)
    copied = mod.copy_compositions(raw, tmp_path / "out", "magi_tp", ["cfg007"])
    dest = tmp_path / "out" / "magi_tp" / "hybrid" / "hybrid_4.2GHz" / "composition"
    assert copied == {"cfg007": "magi_tp/hybrid/hybrid_4.2GHz/composition/cfg007.json"}
    assert (dest / "cfg007.json").read_bytes() == label
    assert not (dest / "cfg007.json.tmp").exists()


def test_disagreeing_compositions_are_rejected(tmp_path: Path):
    mod = _module()
    raw = tmp_path / "raw"
    run_dir = raw / "magi_tp" / "hybrid_microbench" / "hybrid_cfg007_r" / "micro"
    for group, label in (("base", b"a"), ("cache_l1", b"b")):
        group_dir = run_dir / f"20260101T000000Z_micro_mem_{group}_r01"
        group_dir.mkdir(parents=True)
        (group_dir / "composition.json").write_bytes(label)
    try:
        mod.copy_compositions(raw, tmp_path / "out", "magi_tp", ["cfg007"])
    except ValueError as exc:
        assert "differs across runs" in str(exc)
    else:
        raise AssertionError("mismatched compositions must not be copied")
