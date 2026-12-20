#!/usr/bin/env bash
# Train seven ResNet-FiLM variants on SPEC invocations; verify validation minima and both test selections.
set -euo pipefail
sha=${1:?expected SHA}
gpu=${2:?GPU index}
id=$(basename "$0" .sh)
out="artifact_cicd/$id"
[[ $(pwd -P) == "$(realpath "$(git rev-parse --show-toplevel)")" ]]
[[ $(git rev-parse HEAD) == "$sha" && $(git rev-parse '@{u}') == "$sha" && -z $(git status --porcelain) ]]
mkdir -p "$out"
exec >"$out/script.log" 2>&1
cfg=configs/resnet-film/cross_machine_spec_invocations_proj_cosine.toml
run="experiments/resnet-film/$id-spec-invocations-12ch"
py=.venv/bin/python
echo "start=$(date -u +%FT%TZ) sha=$sha gpu=$gpu run=$run" >"$out/status"
trap 'rc=$?; printf "exit_code=%d\nend=%s\n" "$rc" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
[[ -x $py && -d data/PerfCount_processed && -d data/machines && -r $cfg && ! -e $run ]]
export OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES="$gpu"
set -x
"$py" -m pytest -q tests >"$out/pytest.log" 2>&1
"$py" -u -m perf_pred.training.train --config "$cfg" --stamp "$id" >"$out/train.log" 2>&1
"$py" - "$run" "$cfg" <<'PY'
import csv, math, sys, tomllib
from pathlib import Path
from perf_pred.evaluation import METRICS

root, cfg = map(Path, sys.argv[1:])
modes = tomllib.loads(cfg.read_text())["training"]["modes"]
def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

for mode in modes:
    history = rows(root / f"training/history/history.{mode}.csv")
    assert len(history) == 60
    directory = root / "checkpoints/validation/cross_machine" / mode / "train"
    minima = {r["metric"]: r for r in rows(directory / "minima.csv")}
    names = ["val_loss", *(f"val_{n}" for n in METRICS)]
    for name in names:
        finite = [(float(r[name]), int(r["epoch"])+1) for r in history
                  if r[name] and math.isfinite(float(r[name]))]
        if not finite:
            assert name not in minima
            continue
        r = minima[name]
        assert (float(r["value"]), int(r["epoch_1based"])) == min(finite)
        assert (directory / r["checkpoint"]).stat().st_size > 0
    assert set(directory.glob("*.pt")) == {directory / r["checkpoint"] for r in minima.values()}
    assert (root / f"checkpoints/cross_machine_{mode}.pt").is_file()
    for label in (mode, f"{mode}@val_macro_nrmse"):
        metrics = rows(root / f"evaluation/metrics/metrics.{label}.csv")
        samples = [r for r in metrics if r["metric"] == "log1p_rmse"]
        assert len(samples) == 76
        assert all((r["split"], r["src_machine"], r["dst_machine"]) ==
                   ("test","magi_tp","magi_desktop") for r in samples)
    print(mode, minima["val_loss"]["epoch_1based"], minima["val_macro_nrmse"]["epoch_1based"])
PY
