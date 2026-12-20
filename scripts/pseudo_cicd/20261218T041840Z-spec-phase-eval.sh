#!/usr/bin/env bash
# Replay the two December 18 SPEC test sets from checkpoints and publish phase-labelled metrics.
set -euo pipefail
sha=${1:?expected SHA}
gpu=${2:?GPU index}
[[ "$(pwd -P)" == "$(realpath "$(git rev-parse --show-toplevel)")" && "$(git rev-parse HEAD)" == "$sha" ]]
out="artifact_cicd/$(basename "$0" .sh)"
mkdir -p "$out"
exec > "$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\ngpu=%s\n' "$sha" "$(date -u +%FT%TZ)" "$gpu" > "$out/status"
trap 'printf "exit_code=%s\nend=%s\n" "$?" "$(date -u +%FT%TZ)" >> "$out/status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4
.venv/bin/python -m pytest -q tests > "$out/pytest.log" 2>&1
.venv/bin/python -u - "$out" <<'PY'
import csv
import json
import shutil
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from perf_pred.config import Reporter, RunCfg, build_cfg, load_experiment
from perf_pred.evaluation.layout import log_files
from perf_pred.evaluation.summary import summarize_metrics
from perf_pred.models.registry import get_model
from perf_pred.models.static import fit_static_stats
from perf_pred.training import runner
from perf_pred.training.pipelines.cross_machine import _select
from perf_pred.training.run import RunContext, load_run_data

run_id = "20261218T024400Z-spec-invocations-spec-invocations-12ch"
out = Path(sys.argv[1])
keys = ("benchmark", "src_machine", "dst_machine", "src_freq", "dst_freq", "src_phase", "dst_phase")


def check_rows(new, old, expected):
    counts = Counter()
    with new.open(newline="") as a, old.open(newline="") as b:
        fresh, saved = csv.DictReader(a), csv.DictReader(b)
        for i, (row, previous) in enumerate(zip(fresh, saved, strict=True), 2):
            if any(row[k] != v for k, v in previous.items()):
                raise ValueError(f"{old}:{i}: reevaluation differs: {row} vs {previous}")
            key = tuple(row[k] for k in keys)
            assert key in expected
            if row["metric"] == "log1p_rmse":
                counts[key] += 1
    assert counts == Counter(expected)
    return i - 1


with ExitStack() as stack:
    outputs = []
    for family in ("resnet-film", "resnet_sep"):
        run_dir = Path("experiments") / family / run_id
        snapshot = json.loads((run_dir / "config.json").read_text())
        loaded = load_experiment(Path(snapshot["config_file"]))
        cfg = build_cfg(RunCfg, loaded.params)
        cfg.model, cfg.pipeline = loaded.meta["model"], loaded.meta["pipeline"]
        assert cfg.model == family and cfg.pipeline == "cross_machine"
        assert list(cfg.modes) == snapshot["modes"] and cfg.batch_size == snapshot["batch_size"]
        spec = get_model(family)
        torch.set_num_threads(cfg.threads)
        torch.use_deterministic_algorithms(cfg.deterministic)
        torch.manual_seed(cfg.seed)
        data = load_run_data(loaded.data, loaded.pairing, spec.target_probe_library)
        train = _select(data.pairs, loaded.pipeline.training_pairs, "training")
        test = _select(data.pairs, loaded.pipeline.test_pairs, "test")
        assert len(train) == 496 and len(test) == 76
        expected = {(p.bench_name, p.src_machine, p.dst_machine, str(p.src_freq_float),
                     str(p.dst_freq_float), str(p.src_phase), str(p.dst_phase)) for p in test}
        assert len(expected) == 76 and all(k[5] == k[6] for k in expected)
        sizes = Counter()
        for p in test:
            sizes[{-2: "train", -1: "test"}.get(p.src_phase, "ref")] += 1
        assert sizes == {"train": 24, "test": 15, "ref": 37}
        stage = Path(stack.enter_context(TemporaryDirectory(dir=run_dir)))
        # Reporter also opens a history file; all replay output stays staged until verified.
        reporter = Reporter(stage, cfg.modes[0])
        try:
            stats = fit_static_stats({m: d for m, d in data.machines.items() if m in loaded.pipeline.training_machines})
            ctx = RunContext(cfg, loaded.data, data, spec, loaded.pipeline, stats,
                             runner.resolve(cfg.device), run_dir, reporter)
            for variant in ctx.variants():
                model, aux = ctx.build(variant)
                checkpoint = run_dir / "checkpoints" / f"cross_machine_{variant.name}.pt"
                states = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(states["model"])
                assert (aux is None) == (states["aux"] is None)
                if aux is not None:
                    aux.load_state_dict(states["aux"])
                reporter.metrics(runner.evaluate(ctx.env(variant), spec, model, aux, variant, test, split="test"))
            for name in spec.baselines:
                reporter.metrics(runner.baseline(ctx.env(), name, train, test, split="test"))
        finally:
            reporter.close()

        saved = {p.name: p for p in log_files(run_dir, "metrics")}
        assert {p.name for p in log_files(stage, "metrics")} == saved.keys()
        backup = out / "original" / family
        backup.mkdir(parents=True, exist_ok=True)
        for path in log_files(stage, "metrics"):
            old = saved[path.name]
            n = check_rows(path, old, expected)
            if not (backup / path.name).exists():
                shutil.copy2(old, backup / path.name)
            outputs.append((path, old))
            print(f"{family} {path.name}: {n} rows; 76 unique pairs; all original fields identical")
        reports = run_dir / "evaluation" if (run_dir / "evaluation/metrics_summary.csv").exists() else run_dir
        summarize_metrics(stage)
        for name in ("metrics_summary.csv", "metrics_overview.csv"):
            assert (stage / "evaluation" / name).read_bytes() == (reports / name).read_bytes(), (family, name)
        print(f"{family}: both reports byte-identical; SPEC inputs {dict(sizes)}")
    for new, old in outputs:
        new.replace(old)
    print(f"Published {len(outputs)} phase-labelled metric files.")
PY
