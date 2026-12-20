#!/usr/bin/env bash
# Run the full test suite and ResNet x86 smoke test in an isolated checkout.
# Inputs: origin-verified commit and bundle, shared data and Python environment.
# Outputs: CI logs and experiment files. The main checkout is read-only to this task.
set -Eeuo pipefail

if (( $# < 6 || $# > 9 )); then
    printf 'Usage: %s REMOTE_ROOT REMOTE BRANCH SHA RUN_ID EPOCHS [ORIGIN_BUNDLE] [SMOKE_BATCH_SIZE] [CACHE_SEED]\n' "$0" >&2
    exit 2
fi
remote_root=$1
remote=$2
branch=$3
sha=$4
run_id=$5
epochs=$6
bundle=${7:-}
smoke_batch_size=${8:-}
cache_seed=${9:-}
[[ $remote_root = /* && $sha =~ ^[0-9a-f]{40}$ && $run_id =~ ^[a-zA-Z0-9._-]+$ &&
    $run_id != . && $run_id != .. && $epochs =~ ^[1-9][0-9]*$ ]]

logs="$remote_root/artifact_cicd/$run_id"
mkdir -p "$logs"
[[ -w $logs ]]
exec >"$logs/script.log" 2>&1
status="$logs/status.tsv"
finish() {
    local result=$?
    printf 'ended_utc\t%s\nexit_code\t%s\n' "$(date -u +%FT%TZ)" "$result" >>"$status"
}
trap finish EXIT
printf 'started_utc\t%s\nrun_id\t%s\nexpected_sha\t%s\nbranch\t%s\n' \
    "$(date -u +%FT%TZ)" "$run_id" "$sha" "$branch" >"$status"

checkout=$(git rev-parse --show-toplevel)
[[ $(pwd -P) == "$checkout" && "$checkout" == "$logs/worktree" ]] || {
    printf 'Expected worktree at %s/worktree, got %s\n' "$logs" "$checkout" >&2
    exit 2
}
{
    fetch_source=$remote
    if [[ -n $bundle ]]; then
        # The launcher verifies the bundle against the branch published to origin.
        [[ $bundle == "$logs/origin.bundle" && -r $bundle ]]
        [[ $(git bundle list-heads "$bundle" "refs/heads/$branch") == "$sha refs/heads/$branch" ]]
        git bundle verify "$bundle"
        fetch_source=$bundle
    fi
    printf 'Fetch source: %s\n' "$fetch_source"
    timeout --kill-after=5s 45s git fetch "$fetch_source" "refs/heads/$branch"
    git cat-file -e "$sha^{commit}"
    git merge-base --is-ancestor "$sha" FETCH_HEAD
    [[ $(git rev-parse HEAD) == "$sha" ]]
    git status --short --branch
} >"$logs/git.log" 2>&1
printf 'actual_sha\t%s\nworktree\t%s\n' "$(git rev-parse HEAD)" "$checkout" >>"$status"
printf 'main_checkout_sha\t%s\n' "$(git -C "$remote_root" rev-parse HEAD)" >>"$status"

python="$remote_root/.venv/bin/python"
config=configs/resnet-film/cross_machine_x86.toml
run_root="$remote_root/experiments/pseudo_cicd/$run_id"
experiment="$run_root/resnet-film/$run_id-x86-magi-tp-test"
[[ -x $python && -f $config ]]
[[ -d "$remote_root/data/PerfCount_processed" && -d "$remote_root/data/machines" ]]
[[ -d "$remote_root/experiments" && -w "$remote_root/experiments" ]]
mkdir -p data "$run_root"
ln -s "$remote_root/data/PerfCount_processed" data/PerfCount_processed
ln -s "$remote_root/data/machines" data/machines
if [[ -n $cache_seed ]]; then
    [[ $cache_seed == "$remote_root/artifact_cicd/"*/worktree/data/cache && -d $cache_seed ]]
    mkdir -p data/cache
    cp -a "$cache_seed/." data/cache/
    printf 'cache_seed\t%s\n' "$cache_seed" >>"$status"
fi
# Prioritize the detached checkout over any editable install in the shared venv.
export PYTHONPATH="$checkout/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n $smoke_batch_size ]]; then
    [[ $smoke_batch_size =~ ^[1-9][0-9]*$ ]]
    "$python" - "$config" "$logs/smoke.toml" "$smoke_batch_size" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

original, effective = map(Path, sys.argv[1:3])
batch_size = int(sys.argv[3])
text = original.read_text()
before = tomllib.loads(text)
rendered, count = re.subn(r"^batch_size\s*=\s*\d+\s*$", f"batch_size = {batch_size}", text, flags=re.M)
before["training"]["batch_size"] = batch_size
assert count == 1 and tomllib.loads(rendered) == before
effective.write_text(rendered)
PY
    config="$logs/smoke.toml"
    printf 'smoke_batch_size\t%s\n' "$smoke_batch_size" >>"$status"
fi
{
    "$python" -V
    "$python" -c 'import pathlib, perf_pred, pytest, torch, polars; assert pathlib.Path(perf_pred.__file__).resolve().is_relative_to(pathlib.Path.cwd() / "src"); print(f"pytest={pytest.__version__} torch={torch.__version__} polars={polars.__version__}")'
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits
} >"$logs/environment.log" 2>&1
if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        sort -t, -k2,2n | awk -F, 'NR == 1 {print $1}')
    [[ $gpu =~ ^[0-9]+$ ]]
    export CUDA_VISIBLE_DEVICES="$gpu"
fi
printf 'cuda_visible_devices\t%s\nexperiment\t%s\n' "$CUDA_VISIBLE_DEVICES" "$experiment" >>"$status"

result=0
run_step() {
    local name=$1 exit_code=0
    shift
    printf '%s argv:' "$name"
    printf ' %q' "$@"
    printf '\n'
    "$@" >"$logs/$name.log" 2>&1 || exit_code=$?
    printf '%s_exit_code\t%s\n' "$name" "$exit_code" >>"$status"
    if (( exit_code != 0 && result == 0 )); then
        result=$exit_code
    fi
    return "$exit_code"
}

run_step test "$python" -m pytest -q || true
if run_step train "$python" -m perf_pred.training.train --config "$config" \
    --epochs "$epochs" --run-root "$run_root" --stamp "$run_id"; then
    run_step verify "$python" - "$config" "$experiment" "$epochs" <<'PY' || true
import csv
import math
import sys
import tomllib
from collections import Counter
from pathlib import Path

cfg, experiment, epochs = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
modes = tomllib.loads(cfg.read_text())["training"]["modes"]

def report_rows(table):
    from perf_pred.evaluation.layout import log_files
    for path in log_files(experiment, table):
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)


history = Counter((row["mode"], row["stage"]) for row in report_rows("history"))
metrics = list(report_rows("metrics"))
expected_pairs = {
    (pair["src"], pair["dst"])
    for pair in tomllib.loads(cfg.read_text())["training"]["cross_machine"]["test_pairs"]
}
for mode in modes:
    for stage in ("pretrain", "finetune"):
        assert history[mode, stage] == epochs, (mode, stage, history[mode, stage])
    rows = [row for row in metrics if row["mode"] == mode and row["split"] == "test"]
    assert {(row["src_machine"], row["dst_machine"]) for row in rows} == expected_pairs, mode
    assert all((math.isfinite(float(row["value"])) or (row.get("channel") and float(row["denominator"]) == 0 and math.isfinite(float(row["numerator"])))) for row in rows), mode
    assert (experiment / "checkpoints" / f"cross_machine_{mode}.pt").is_file(), mode
    print(f"{mode}: {epochs} pretrain + {epochs} finetune epochs, {len(rows)} finite metric rows")
PY
fi
exit "$result"
