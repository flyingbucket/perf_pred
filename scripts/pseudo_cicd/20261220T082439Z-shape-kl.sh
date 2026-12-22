#!/usr/bin/env bash
# Validate amplitude-independent shape KL and rescore the three existing ranker checkpoints on CPU.
set -euo pipefail
sha=${1:?expected SHA}
stamp=20261220T080159Z-small-channels
out="artifact_cicd/$(basename "$0" .sh)"
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" && $(git rev-parse HEAD) == "$sha" ]]
[[ -d data/PerfCount_processed && -x .venv/bin/python ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\ninput_stamp=%s\n' "$sha" "$(date -u +%FT%TZ)" "$stamp" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
set -x
.venv/bin/python -m pytest -q tests >"$out/pytest.log" 2>&1
.venv/bin/python scripts/audit_small_channels.py compare "$out" --stamp "$stamp"
