#!/usr/bin/env bash
# Matched 60-epoch SPEC runs: identity and frozen training-fit log-affine SEP priors.
set -euo pipefail
sha=${1:?expected SHA}
gpu_identity=${2:?control GPU}
gpu_affine=${3:?affine GPU}
id=$(basename "$0" .sh)
out="artifact_cicd/$id"
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" ]]
[[ $(git rev-parse HEAD) == "$sha" && $(git rev-parse '@{u}') == "$sha" && -z $(git status --porcelain) ]]
[[ $gpu_identity != "$gpu_affine" && -d data/PerfCount_processed && -d data/machines ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
py=.venv/bin/python
cfg=configs/resnet_sep/cross_machine_spec_invocations
control="experiments/resnet_sep/$id-spec-invocations-12ch"
affine="experiments/resnet_sep/$id-spec-invocations-affine-skip"
printf 'start=%s\nsha=%s\ncontrol=%s\naffine=%s\n' "$(date -u +%FT%TZ)" "$sha" "$control" "$affine" > "$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >> "$out/status"' EXIT
[[ -x $py && ! -e $control && ! -e $affine ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4 MPLBACKEND=Agg
set -x
"$py" -m pytest -q tests > "$out/pytest.log" 2>&1
CUDA_VISIBLE_DEVICES="$gpu_identity" "$py" -u -m perf_pred.training.train --config "$cfg.toml" --stamp "$id" > "$out/identity.log" 2>&1 &
pid_identity=$!
CUDA_VISIBLE_DEVICES="$gpu_affine" "$py" -u -m perf_pred.training.train --config "${cfg}_affine.toml" --stamp "$id" > "$out/affine.log" 2>&1 &
pid_affine=$!
rc=0
wait "$pid_identity" || rc=1
wait "$pid_affine" || rc=1
[[ $rc == 0 ]]
"$py" - "$control" "$affine" "${cfg}_affine.toml" <<'PY'
import csv, sys
from pathlib import Path

import torch
from perf_pred.config import load_experiment
from perf_pred.models.baselines import fit_affine
from perf_pred.training.run import load_run_data
from perf_pred.training.pipelines.cross_machine import _select

control, affine, cfg = map(Path, sys.argv[1:])
loaded = load_experiment(cfg)
pairs = load_run_data(loaded.data, loaded.pairing, target_probe_library=True).pairs
stages = [_select(pairs, getattr(loaded.pipeline, stage+"_pairs"), stage) for stage in ("train","val","test")]
assert list(map(len,stages)) == [496,76,76]
coefs = torch.tensor(fit_affine(stages[0]).coefs)
for mode in loaded.params["modes"]:
    for run in (control, affine):
        with (run/f"training/history/history.{mode}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 60
        for suffix in ("","@val_macro_nrmse"):
            path=run/f"evaluation/metrics/metrics.{mode}{suffix}.csv"
            with path.open() as f:
                assert sum(r["metric"]=="shape_kl" and r["split"]=="test" for r in csv.DictReader(f))==76
    weights=torch.load(affine/f"checkpoints/cross_machine_{mode}.pt",map_location="cpu",weights_only=True)["model"]
    torch.testing.assert_close(weights["affine_coefs"],coefs)
print("Verified train-only affine coefficients for every model, pair counts, histories and test selections.")
PY
