#!/usr/bin/env bash
# Sweep global rate multipliers for ResNet-FiLM with parallel mode workers.
# Inputs: expected Git SHA and two GPU indexes, or one GPU for the high-scale retry.
# Outputs: per-scale smoke/full logs and experiment CSVs in the usual locations.
set -euo pipefail

if [[ ( $# != 2 && $# != 3 ) || ! $1 =~ ^[0-9a-f]{40}$ || ! $2 =~ ^[0-9]+$ ||
      ( $# == 3 && ( ! $3 =~ ^[0-9]+$ || $2 == "$3" ) ) ]]; then
    printf 'Usage: %s EXPECTED_SHA GPU_A [GPU_B]\n' "$0" >&2
    exit 2
fi
run_id=${0##*/}
run_id=${run_id%.sh}
if (( $# == 2 )); then
    run_id="$run_id-stable"
fi
root=$(cd "$(dirname "$0")/../.." && pwd -P)
actual_sha=$(git rev-parse HEAD)
[[ $(pwd -P) == "$root" && $(git rev-parse --show-toplevel) == "$root" && $actual_sha == "$1" ]]

logs="$root/artifact_cicd/$run_id"
mkdir -p "$logs"
exec >"$logs/script.log" 2>&1
status="$logs/status.tsv"
finish() {
    local result=$?
    printf 'ended_utc\t%s\nexit_code\t%s\n' "$(date -u +%FT%TZ)" "$result" >>"$status"
}
trap finish EXIT
printf 'started_utc\t%s\nrun_id\t%s\npid\t%s\nactual_sha\t%s\nbranch\t%s\ngpus\t%s,%s\n' \
    "$(date -u +%FT%TZ)" "$run_id" "$$" "$actual_sha" "$(git branch --show-current)" "$2" "${3:-}" >"$status"

python="$root/.venv/bin/python"
config=configs/resnet-film/cross_machine_x86_magi_two_targets.toml
[[ -x $python && -r $config && -d data/PerfCount_processed && -d data/machines && -w experiments ]]
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
"$python" -V
nvidia-smi --query-gpu=index,name,memory.used --format=csv

verify() {
    "$python" - "$1" "$2" "$3" <<'PY'
import csv
import math
import sys
import tomllib
from pathlib import Path

run, config, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
params = tomllib.loads(config.read_text())
epochs = 1 if stage == "smoke" else params["training"]["cross_machine"]["epochs"]
modes = set(params["training"]["modes"])

def rows(name):
    with (run / name).open(newline="") as stream:
        return list(csv.DictReader(stream))

for mode in sorted(modes):
    history = rows(f"training/history/history.{mode}.csv")
    assert len(history) == epochs, (mode, len(history), epochs)
    for row in history:
        for field in ("train_loss", "val_loss"):
            assert math.isfinite(float(row[field])), (mode, row["epoch"], field, row[field])
    assert (run / "checkpoints" / f"cross_machine_{mode}.pt").is_file(), mode
for mode in sorted(modes | {"identity", "affine"}):
    metrics = rows(f"evaluation/metrics/metrics.{mode}.csv")
    assert metrics, mode
    for row in metrics:
        assert (math.isfinite(float(row["value"])) or (row.get("channel") and float(row["denominator"]) == 0 and math.isfinite(float(row["numerator"])))), (mode, row["metric"], row["value"])
assert len(rows("evaluation/metrics_overview.csv")) == len(modes) + 2
print(f"{stage}: {len(modes)} trained modes, {epochs} epochs per mode, finite metrics")
PY
}

prepare_config() {
    "$python" - "$config" "$1" "$2" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

source, dest, scale = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
text = source.read_text()
before = tomllib.loads(text)
assert "rate_scale" not in before["data"]
text, n = re.subn(r"^mode_workers\s*=\s*\d+\s*$", "mode_workers = 4", text, flags=re.M)
if not n:
    text = text.replace("[training]\n", "[training]\nmode_workers = 4\n", 1)
text = text.replace("[data]\n", f"[data]\nrate_scale = {scale}\n", 1)
before["training"]["mode_workers"] = 4
before["data"]["rate_scale"] = scale
assert tomllib.loads(text) == before
dest.write_text(text)
PY
}

run_scale() (
    scale=$1
    export CUDA_VISIBLE_DEVICES="$2"
    dir="$logs/x$scale"
    mkdir "$dir" || return 1
    exec >"$dir/script.log" 2>&1
    trap 'code=$?; printf "ended_utc\t%s\nexit_code\t%s\n" "$(date -u +%FT%TZ)" "$code" >>"$dir/status.tsv"' EXIT
    printf 'started_utc\t%s\nscale\t%s\ngpu\t%s\nmode_workers\t4\n' \
        "$(date -u +%FT%TZ)" "$scale" "$2" >"$dir/status.tsv"
    effective="$dir/train.toml"
    prepare_config "$effective" "$scale" || return 1
    for stage in smoke full; do
        stamp="$run_id-x$scale-$stage"
        experiment="experiments/resnet-film/$stamp-x86-magi-two-targets"
        args=(--config "$effective" --stamp "$stamp")
        if [[ $stage == smoke ]]; then
            args+=(--epochs 1)
        fi
        printf '%s_experiment\t%s\n' "$stage" "$experiment" >>"$dir/status.tsv"
        printf 'command:'
        printf ' %q' "$python" -u -m perf_pred.training.train "${args[@]}"
        printf '\n'
        result=0
        "$python" -u -m perf_pred.training.train "${args[@]}" >"$dir/$stage.log" 2>&1 || result=$?
        printf '%s_train_exit_code\t%s\n' "$stage" "$result" >>"$dir/status.tsv"
        (( result == 0 )) || return "$result"
        verify "$experiment" "$effective" "$stage" >>"$dir/verify.log" 2>&1 || return 1
    done
)

run_queue() {
    local gpu=$1 scale result=0
    shift
    for scale in "$@"; do
        run_scale "$scale" "$gpu" || result=1
    done
    return "$result"
}

if (( $# == 2 )); then
    run_queue "$2" 10000000
    exit
fi

run_queue "$2" 10000000 1 &
first=$!
run_queue "$3" 10000 100 &
second=$!
result=0
wait "$first" || result=1
wait "$second" || result=1
exit "$result"
