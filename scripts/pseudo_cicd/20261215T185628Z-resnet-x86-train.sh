#!/usr/bin/env bash
# Train all modes in a ResNet cross-machine config from a pinned checkout.
# Inputs: shared Python environment, machine data, and optional Git bundle/cache seed.
# Outputs: training logs, experiment metrics, history, and one checkpoint per mode.
set -Eeuo pipefail

if (( $# < 8 || $# > 11 )); then
    printf 'Usage: %s REMOTE_ROOT REMOTE BRANCH SHA RUN_ID BATCH_SIZE EPOCHS FINETUNE_EPOCHS [ORIGIN_BUNDLE] [CACHE_SEED] [CONFIG]\n' "$0" >&2
    exit 2
fi
remote_root=$(cd "$1" && pwd -P)
remote=$2
branch=$3
sha=$4
run_id=$5
batch_size=$6
epochs=$7
finetune_epochs=$8
bundle=${9:-}
cache_seed=${10:-}
source_config=${11:-configs/resnet-film/cross_machine_x86.toml}
[[ $sha =~ ^[0-9a-f]{40}$ && $run_id =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]
for value in "$batch_size" "$epochs"; do
    [[ $value =~ ^[1-9][0-9]*$ ]]
done
[[ $finetune_epochs =~ ^(0|[1-9][0-9]*)$ ]]
git check-ref-format "refs/heads/$branch"

logs="$remote_root/artifact_cicd/$run_id"
checkout=$(git rev-parse --show-toplevel)
if [[ $(pwd -P) != "$checkout" || "$checkout" != "$logs/worktree" ]]; then
    printf 'Run this script from the detached worktree at %s/worktree\n' "$logs" >&2
    exit 2
fi
mkdir "$logs/.training-started"
exec >"$logs/script.log" 2>&1
status="$logs/status.tsv"
finish() {
    local exit_code=$?
    printf 'ended_utc\t%s\nexit_code\t%s\n' "$(date -u +%FT%TZ)" "$exit_code" >>"$status"
}
trap finish EXIT
printf 'started_utc\t%s\nrun_id\t%s\nexpected_sha\t%s\nbranch\t%s\npid\t%s\n' \
    "$(date -u +%FT%TZ)" "$run_id" "$sha" "$branch" "$$" >"$status"

{
    fetch_source=$remote
    if [[ -n $bundle ]]; then
        # The launcher compares the bundle head with the published origin branch.
        [[ $(git bundle list-heads "$bundle" "refs/heads/$branch") == "$sha refs/heads/$branch" ]]
        git bundle verify "$bundle"
        fetch_source=$bundle
    fi
    printf 'Fetch source: %s\n' "$fetch_source"
    timeout --kill-after=5s 45s git fetch "$fetch_source" "refs/heads/$branch"
    git merge-base --is-ancestor "$sha" FETCH_HEAD
    [[ $(git rev-parse HEAD) == "$sha" ]]
    [[ -z $(git status --porcelain --untracked-files=no) ]]
} >"$logs/git.log" 2>&1
printf 'actual_sha\t%s\nworktree\t%s\n' "$sha" "$checkout" >>"$status"

python="$remote_root/.venv/bin/python"
config="$logs/train.toml"
run_root="$remote_root/experiments/pseudo_cicd/$run_id"
[[ -x $python && -f $source_config ]]
[[ -d "$remote_root/data/PerfCount_processed" && -d "$remote_root/data/machines" ]]
[[ -d "$remote_root/experiments" && -w "$remote_root/experiments" ]]
mkdir -p data
mkdir -p "$(dirname "$run_root")"
mkdir "$run_root"
ln -s "$remote_root/data/PerfCount_processed" data/PerfCount_processed
ln -s "$remote_root/data/machines" data/machines
if [[ -n $cache_seed ]]; then
    [[ -d $cache_seed ]]
    mkdir -p data/cache
    cp -a "$cache_seed/." data/cache/
    printf 'cache_seed\t%s\n' "$cache_seed" >>"$status"
fi
export PYTHONPATH="$checkout/src${PYTHONPATH:+:$PYTHONPATH}"

"$python" - "$source_config" "$config" "$batch_size" "$epochs" "$finetune_epochs" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

source, effective = map(Path, sys.argv[1:3])
batch_size, epochs, finetune_epochs = map(int, sys.argv[3:])
text = source.read_text()
expected = tomllib.loads(text)
training = expected["training"]
pipeline = training["cross_machine"]
training["batch_size"] = batch_size
pipeline["epochs"] = epochs
overrides = {"batch_size": batch_size, "epochs": epochs}
if pipeline.get("finetune_pairs"):
    pipeline["finetune_epochs"] = overrides["finetune_epochs"] = finetune_epochs
elif finetune_epochs:
    raise ValueError("Finetune epochs require a configured finetune direction")
for key, value in overrides.items():
    text, count = re.subn(rf"^{key}[ \t]*=[ \t]*[0-9]+[ \t]*$", f"{key} = {value}", text, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one setting for {key}, found {count}")
if tomllib.loads(text) != expected:
    raise ValueError("The generated training configuration contains unexpected changes")
effective.write_text(text)
PY
printf 'effective_config\t%s\n' "$config" >>"$status"

if [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
    gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
        sort -t, -k2,2n | awk -F, 'NR == 1 {print $1}')
    [[ $gpu =~ ^[0-9]+$ ]]
    export CUDA_VISIBLE_DEVICES="$gpu"
fi
"$python" - "$config" "$run_root" "$run_id" >>"$status" 2>"$logs/environment.log" <<'PY'
import sys
from pathlib import Path

import perf_pred
import torch
from perf_pred.config import RunCfg, build_cfg, load_experiment, run_dir

config, run_root, stamp = sys.argv[1:]
assert Path(perf_pred.__file__).resolve().is_relative_to(Path.cwd() / "src")
loaded = load_experiment(config)
cfg = build_cfg(RunCfg, loaded.params)
assert loaded.meta["pipeline"] == "cross_machine"
assert torch.cuda.is_available(), "CUDA is required for the x86 training configuration"
print(f"python={sys.version.split()[0]} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}", file=sys.stderr)
print(f"experiment\t{run_dir(run_root, loaded.meta['model'], loaded.meta['slug'], stamp)}")
stage = "train" if loaded.pipeline.train_pairs else "pretrain"
print(f"{stage}_epochs\t{loaded.pipeline.epochs}")
if loaded.pipeline.finetune_pairs:
    print(f"finetune_epochs\t{loaded.pipeline.finetune_epochs}")
print(f"batch_size\t{cfg.batch_size}")
PY
experiment=$(awk -F '\t' '$1 == "experiment" { print $2 }' "$status")
printf 'cuda_visible_devices\t%s\n' "$CUDA_VISIBLE_DEVICES" >>"$status"

command=("$python" -m perf_pred.training.train --config "$config"
    --run-root "$run_root" --stamp "$run_id")
printf 'train argv:'
printf ' %q' "${command[@]}"
printf '\n'
train_exit_code=0
"${command[@]}" >"$logs/train.log" 2>&1 || train_exit_code=$?
printf 'train_exit_code\t%s\n' "$train_exit_code" >>"$status"
if (( train_exit_code != 0 )); then
    exit "$train_exit_code"
fi

verify_exit_code=0
"$python" - "$config" "$experiment" "$sha" >"$logs/verify.log" 2>&1 <<'PY' || verify_exit_code=$?
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from perf_pred.config import load_experiment

config, experiment = map(Path, sys.argv[1:3])
expected_sha = sys.argv[3]
loaded = load_experiment(config)
pipeline = loaded.pipeline
modes = loaded.params.get("modes") or list(loaded.params["model_variants"])
stage = "train" if pipeline.train_pairs else "pretrain"
stage_epochs = {stage: pipeline.epochs}
if pipeline.finetune_pairs:
    stage_epochs["finetune"] = pipeline.finetune_epochs

provenance = json.loads((experiment / "run.json").read_text())
assert provenance["git"]["sha"] == expected_sha
assert not provenance["git"]["dirty"]

def report_rows(table):
    from perf_pred.evaluation.layout import log_files
    for path in log_files(experiment, table):
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)


completed_epochs = defaultdict(list)
for row in report_rows("history"):
    assert math.isfinite(float(row["train_loss"])), row
    completed_epochs[row["mode"], row["stage"]].append(int(row["epoch"]))
metrics = defaultdict(list)
for row in report_rows("metrics"):
    if row["split"] == "test":
        metrics[row["mode"]].append(row)
expected_pairs = {(pair.src, pair.dst) for pair in pipeline.test_pairs}
for mode in modes:
    for stage, count in stage_epochs.items():
        assert completed_epochs[mode, stage] == list(range(count)), (mode, stage)
    rows = metrics[mode]
    assert {(row["src_machine"], row["dst_machine"]) for row in rows} == expected_pairs, mode
    assert all((math.isfinite(float(row["value"])) or (row.get("channel") and float(row["denominator"]) == 0 and math.isfinite(float(row["numerator"])))) for row in rows), mode
    assert (experiment / "checkpoints" / f"cross_machine_{mode}.pt").stat().st_size > 0, mode
    print(f"{mode}: {stage_epochs}, {len(rows)} finite test metrics")
PY
printf 'verify_exit_code\t%s\n' "$verify_exit_code" >>"$status"
exit "$verify_exit_code"
