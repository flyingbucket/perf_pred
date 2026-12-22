#!/usr/bin/env bash
# Audit SPEC bin targets and train two matched ranker-proj ablations; reuse the archived twelve-channel baseline.
set -euo pipefail
sha=${1:?expected SHA}
id=$(basename "$0" .sh)
out="artifact_cicd/$id"
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" && $(git rev-parse HEAD) == "$sha" ]]
[[ -d data/PerfCount_processed && -d data/machines && -x .venv/bin/python ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\n' "$sha" "$(date -u +%FT%TZ)" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
export OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
py=.venv/bin/python
set -x
"$py" scripts/audit_small_channels.py truth "$out"
"$py" -m pytest -q tests >"$out/pytest.log" 2>&1
CUDA_VISIBLE_DEVICES="${2:?six-channel GPU}" "$py" -u -m perf_pred.training.train --config configs/resnet-film/spec_small_six.toml --stamp "$id" >"$out/six.log" 2>&1 &
six=$!
CUDA_VISIBLE_DEVICES="${3:?scaled GPU}" "$py" -u -m perf_pred.training.train --config configs/resnet-film/spec_scaled_twelve.toml --stamp "$id" >"$out/scaled.log" 2>&1 &
scaled=$!
rc=0
wait "$six" || rc=1
wait "$scaled" || rc=1
[[ $rc == 0 ]]
"$py" scripts/audit_small_channels.py compare "$out" --stamp "$id"
