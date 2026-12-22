#!/usr/bin/env bash
# Four paired scale ablations on the previous seven-mode SPEC protocol.
# Pass the pushed commit and two GPU indices. Keep native evaluation output.
set -euo pipefail
sha=${1:?expected commit}
first_gpu=${2:?first GPU}
second_gpu=${3:?second GPU}
id=$(basename "$0" .sh)
out=artifact_cicd/$id
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" && $(git rev-parse HEAD) == "$sha" ]]
[[ -x .venv/bin/python && -d data/PerfCount_processed && $first_gpu != "$second_gpu" ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\ngpus=%s,%s\n' "$sha" "$(date -u +%FT%TZ)" "$first_gpu" "$second_gpu" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
py=.venv/bin/python
"$py" - "$out" <<'PY'
import sys
import tomllib
from pathlib import Path

out = Path(sys.argv[1])
configs = Path("configs/resnet-film")
base = (configs / "cross_machine_spec_invocations_proj_cosine.toml").read_text()
original = tomllib.loads((configs / "spec_scaled_twelve.toml").read_text())["data"]["channel_scales"]
for arm, exponent in [("quarter", 0.25), ("half", 0.5), ("three-quarter", 0.75), ("tlb-only", 0.5)]:
    scales = {name: round(value ** exponent) for name, value in original.items()}
    if arm == "tlb-only":
        for name in original.keys() - {"dtlb_load_misses", "itlb_load_misses"}:
            scales[name] = original[name]
    cfg = base.replace('slug = "spec-invocations-12ch"', f'slug = "{arm}"').replace("mode_workers = 4", "mode_workers = 2")
    cfg += "\n[data.channel_scales]\n" + "".join(f"{k} = {v}\n" for k, v in scales.items())
    (out / f"{arm}.toml").write_text(cfg)
PY
for arm in quarter half three-quarter tlb-only; do
    [[ ! -e "experiments/resnet-film/$id-$arm" ]]
done
train() {
    local gpu=$1 arm=$2
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m perf_pred.training.train --config "$out/$arm.toml" --stamp "$id" >"$out/$arm.log" 2>&1
}
set -x
train "$first_gpu" quarter &
first=$!
train "$second_gpu" half &
second=$!
rc=0
wait "$first" || rc=1
wait "$second" || rc=1
[[ $rc == 0 ]]
train "$first_gpu" three-quarter &
first=$!
train "$second_gpu" tlb-only &
second=$!
wait "$first" || rc=1
wait "$second" || rc=1
exit "$rc"
