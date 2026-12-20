#!/usr/bin/env bash
# Verify the full suite and five parallel ResNet modes on one GPU.
# Inputs: commit and GPU index. Outputs: test log and one-epoch experiment.
set -euo pipefail
[[ $(pwd -P) == "$(git rev-parse --show-toplevel)" && $(git rev-parse HEAD) == "$1" ]]
id=$(basename "$0" .sh)
logs=artifact_cicd/$id
mkdir -p "$logs"
exec >"$logs/script.log" 2>&1
trap 'printf "exit_code=%s end=%s\n" "$?" "$(date -u +%FT%TZ)"' EXIT
echo "start=$(date -u +%FT%TZ) sha=$1 gpu=$2"
export CUDA_VISIBLE_DEVICES="$2" PYTHONPATH="$PWD/src"
config=configs/resnet-film/cross_machine_x86_magi_two_targets.toml
experiment="experiments/resnet-film/$id-x86-magi-two-targets"
[[ -x .venv/bin/python && -r $config && -d data/machines && -d data/PerfCount_processed ]]
[[ -w experiments && ! -e $experiment ]]
set -x
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0))'
tests=0
.venv/bin/python -m pytest -q tests >"$logs/test.log" 2>&1 || tests=$?
echo "pytest_exit_code=$tests experiment=$experiment"
.venv/bin/python -u -m perf_pred.training.train --config "$config" --epochs 1 --stamp "$id" >"$logs/train.log" 2>&1
.venv/bin/python - "$experiment" "$config" <<'PY'
import csv, math, sys, tomllib
from pathlib import Path

run, config = map(Path, sys.argv[1:])
modes = set(tomllib.loads(config.read_text())["training"]["modes"])
def rows(name):
    with (run / name).open(newline="") as stream:
        return list(csv.DictReader(stream))

for mode in modes:
    history = rows(f"training/history/history.{mode}.csv")
    assert len(history) == 1 and math.isfinite(float(history[0]["train_loss"]))
    assert (run / "checkpoints" / f"cross_machine_{mode}.pt").stat().st_size
for mode in modes | {"identity", "affine"}:
    metrics = rows(f"evaluation/metrics/metrics.{mode}.csv")
    assert metrics and all(r["mode"] == mode and (math.isfinite(float(r["value"])) or (r.get("channel") and float(r["denominator"]) == 0 and math.isfinite(float(r["numerator"])))) for r in metrics)
    print(mode, len(metrics))
assert {r["mode"] for r in rows("evaluation/metrics_summary.csv")} == modes | {"identity", "affine"}
assert len(rows("evaluation/metrics_overview.csv")) == len(modes) + 2
PY
exit "$tests"
