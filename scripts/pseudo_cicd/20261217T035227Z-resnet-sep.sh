#!/usr/bin/env bash
# Train the separated ResNet on the two-target split; retain tests and original-scale metrics.
set -euo pipefail
sha=${1:?expected commit}
gpu=${2:?GPU index}
root=$(git rev-parse --show-toplevel)
[[ $(pwd -P) == "$root" && $(git rev-parse HEAD) == "$sha" ]]
id=$(basename "$0" .sh)
out="artifact_cicd/$id"
mkdir -p "$out"
exec >"$out/script.log" 2>&1
trap 'printf "exit_code\t%s\nended_utc\t%s\n" "$?" "$(date -u +%FT%TZ)" >>"$out/status.tsv"' EXIT
exp="experiments/resnet_sep/$id-x86-magi-two-targets"
printf 'sha\t%s\ngpu\t%s\nexperiment\t%s\nstarted_utc\t%s\n' "$sha" "$gpu" "$exp" "$(date -u +%FT%TZ)" >"$out/status.tsv"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$root/src" OMP_NUM_THREADS=1
py=.venv/bin/python
config=configs/resnet_sep/cross_machine_x86_magi_two_targets.toml
[[ -x $py && -r $config && -d data/PerfCount_processed && -d data/machines && -w experiments ]]
"$py" -m pytest -q tests >"$out/pytest.log" 2>&1
"$py" -u -m perf_pred.training.train --config "$config" --stamp "$id" >"$out/train.log" 2>&1
"$py" - "$exp" "$config" <<'PY'
import csv
import math
import sys
import tomllib
from pathlib import Path

root = Path(sys.argv[1])
cfg = tomllib.loads(Path(sys.argv[2]).read_text())["training"]
for mode in cfg["modes"]:
    with (root / "training/history" / f"history.{mode}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == cfg["cross_machine"]["epochs"]
    assert all(math.isfinite(float(row[k])) for row in rows for k in ("train_loss","val_loss"))
    assert (root / "checkpoints" / f"cross_machine_{mode}.pt").stat().st_size > 0
for mode in [*cfg["modes"], "identity", "affine"]:
    with (root / "evaluation/metrics" / f"metrics.{mode}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert sum(not r.get("channel") for r in rows) == 410 * 4
    assert all(row["split"] == "test" and (math.isfinite(float(row["value"])) or (row.get("channel") and float(row["denominator"]) == 0 and math.isfinite(float(row["numerator"])))) for row in rows)
print((root / "evaluation" / "metrics_overview.csv").read_text())
PY
