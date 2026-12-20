#!/usr/bin/env bash
# Train and evaluate ResNet-FiLM with the two-target x86-to-Magi configuration.
# Inputs: checkout commit and CUDA device index. Outputs: training logs and reports.
set -Eeuo pipefail

if [[ $# != 2 || ! $1 =~ ^[0-9a-f]{40}$ || ! $2 =~ ^[0-9]+$ ]]; then
    printf 'Usage: %s EXPECTED_SHA GPU_INDEX\n' "$0" >&2
    exit 2
fi
sha=$1
gpu=$2
run_id=${0##*/}
run_id=${run_id%.sh}
root=$(cd "$(dirname "$0")/../.." && pwd -P)
[[ $(pwd -P) == "$root" && $(git rev-parse --show-toplevel) == "$root" ]]

logs="$root/artifact_cicd/$run_id"
mkdir -p "$logs"
[[ -w $logs ]]
exec >"$logs/script.log" 2>&1
status="$logs/status.tsv"
finish() {
    local result=$?
    printf 'ended_utc\t%s\nexit_code\t%s\n' "$(date -u +%FT%TZ)" "$result" >>"$status"
}
trap finish EXIT

actual_sha=$(git rev-parse HEAD)
printf 'started_utc\t%s\nrun_id\t%s\npid\t%s\nexpected_sha\t%s\nactual_sha\t%s\nbranch\t%s\n' \
    "$(date -u +%FT%TZ)" "$run_id" "$$" "$sha" "$actual_sha" \
    "$(git branch --show-current)" >"$status"
if [[ $actual_sha != "$sha" ]]; then
    printf 'Expected %s, found %s\n' "$sha" "$actual_sha" >&2
    exit 2
fi

python="$root/.venv/bin/python"
config=configs/resnet-film/cross_machine_x86_magi_two_targets.toml
[[ -x $python && -r $config && -d data/PerfCount_processed && -d data/machines ]]
[[ -d experiments && -w experiments ]]
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpu"
{
    "$python" -V
    "$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")'
} >"$logs/environment.log" 2>&1

experiment=$("$python" - "$config" "$run_id" <<'PY'
import sys
from pathlib import Path

from perf_pred.config import RunCfg, build_cfg, load_experiment, run_dir

loaded = load_experiment(Path(sys.argv[1]))
cfg = build_cfg(RunCfg, loaded.params)
print(run_dir(cfg.run_root, loaded.meta["model"], loaded.meta["slug"], sys.argv[2]))
PY
)
[[ ! -e $experiment ]]
cp "$config" "$logs/train.toml"
printf 'gpu_index\t%s\nexperiment\t%s/%s\ncommand\t.venv/bin/python -u -m perf_pred.training.train --config %s --stamp %s\n' \
    "$gpu" "$root" "$experiment" "$config" "$run_id" >>"$status"

result=0
"$python" -u -m perf_pred.training.train --config "$config" --stamp "$run_id" \
    >"$logs/train.log" 2>&1 || result=$?
printf 'train_exit_code\t%s\n' "$result" >>"$status"
if (( result != 0 )); then
    exit "$result"
fi
for report in "$experiment"/{training/history/history.*,evaluation/metrics/metrics.*,evaluation/metrics_summary,evaluation/metrics_overview}.csv; do
    [[ -s "$report" ]]
done
