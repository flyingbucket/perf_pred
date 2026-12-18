#!/usr/bin/env bash
# Run repository tests and the two-target CVAE experiment; verify all checkpoints and metrics.
set -euo pipefail
sha=${1:?expected commit}
gpu=${2:?GPU index}
id=$(basename "$0" .sh)
root=$(git rev-parse --show-toplevel)
[[ $(pwd -P) == "$root" && $(git rev-parse HEAD) == "$sha" ]]
out="artifact_cicd/$id"
cfg=configs/gaussian_cvae/cross_machine_x86_magi_two_targets.toml
exp="experiments/gaussian_cvae/$id-x86-magi-two-targets"
mkdir -p "$out"
exec >"$out/script.log" 2>&1
trap 'printf "exit_code\t%s\nended_utc\t%s\n" "$?" "$(date -u +%FT%TZ)" >>"$out/status.tsv"' EXIT
printf 'sha\t%s\ngpu\t%s\nexperiment\t%s\nstarted_utc\t%s\n' "$sha" "$gpu" "$exp" "$(date -u +%FT%TZ)" >"$out/status.tsv"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$root/src" OMP_NUM_THREADS=1
py=.venv/bin/python
[[ -x $py && -r $cfg && -d data/PerfCount_processed && -d data/machines && -w experiments ]]
"$py" -m pytest -q tests >"$out/pytest.log" 2>&1
"$py" -u -m perf_pred.training.train --config "$cfg" --stamp "$id" >"$out/train.log" 2>&1
"$py" - "$exp" "$cfg" <<'PY'
import csv, math, sys, tomllib
from pathlib import Path
root, cfg = Path(sys.argv[1]), tomllib.loads(Path(sys.argv[2]).read_text())
modes = cfg["training"]["modes"]
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))
for mode in modes:
    history = read(f"training/history/history.{mode}.csv")
    epochs = cfg["training"]["cross_machine"]["epochs"]
    assert len(history) == epochs
    variant = next(v for v in cfg["model"] if v["variant_name"] == mode)
    fraction = variant["backbone"].get("shape_fraction", 0.)
    if fraction and epochs > 1:
        first = max(1,min(epochs-1,round(epochs*fraction)))
        assert [r["stage"] for r in history] == ["train/shape"]*first + ["train/amplitude"]*(epochs-first)
    assert all(math.isfinite(float(r[k])) for r in history for k in ("train_loss","val_loss"))
    assert (root/"checkpoints"/f"cross_machine_{mode}.pt").stat().st_size
overview = read("evaluation/metrics_overview.csv")
assert {r["model"] for r in overview} == set(modes)|{"affine","identity"}
for r in overview:
    for k in ("macro_nrmse","amplitude_wape","shape_w1","log1p_rmse"):
        assert math.isfinite(float(r[k].split()[0]))
    rows = read(f"evaluation/metrics/metrics.{r['model']}.csv")
    assert sum(x["metric"] == "log1p_rmse" for x in rows) == 410
    assert all(x["split"]=="test" and (x["src_machine"],x["dst_machine"])==("magi_tp","magi_desktop") for x in rows)
print((root/"evaluation"/"metrics_overview.csv").read_text())
PY
