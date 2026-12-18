#!/usr/bin/env bash
# Verify the actual twelve-channel pairs, train both backbones, and collect test summaries.
set -euo pipefail
sha=${1:?expected SHA}
gpu_resnet=${2:?ResNet GPU}
gpu_sep=${3:?ResNet_sep GPU}
root=$(git rev-parse --show-toplevel)
[[ $(pwd -P) == "$(realpath "$root")" && $(git rev-parse HEAD) == "$sha" && "$gpu_resnet" != "$gpu_sep" ]]
id=$(basename "$0" .sh)
out="artifact_cicd/$id"
mkdir -p "$out"
exec > "$out/script.log" 2>&1
trap 'printf "exit_code=%s\nend=%s\n" "$?" "$(date -u +%FT%TZ)" >> "$out/status"' EXIT
printf 'sha=%s\nstart=%s\ngpus=%s,%s\n' "$sha" "$(date -u +%FT%TZ)" "$gpu_resnet" "$gpu_sep" > "$out/status"
export OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4
py=.venv/bin/python
cfg=cross_machine_spec_invocations.toml
"$py" -m pytest -q tests > "$out/pytest.log" 2>&1
"$py" -u - "$cfg" > "$out/pairs.log" 2>&1 <<'PY'
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from perf_pred.config import load_experiment
from perf_pred.training.run import load_run_data

film, sep = (load_experiment(Path("configs")/family/sys.argv[1]) for family in ("resnet-film","resnet_sep"))
assert film.data == sep.data and film.pairing == sep.pairing and len(film.data.channels) == 12
data = load_run_data(film.data, film.pairing, target_probe_library=True)
counts = Counter()
for pair in data.pairs:
    assert pair.src_phase == pair.dst_phase
    for curve in (pair.src_rate, pair.dst_rate):
        assert curve.shape == (12,1024) and np.isfinite(curve).all() and (curve >= 0).all()
    size = {-2:"train",-1:"test"}.get(pair.src_phase,"ref")
    counts[pair.src_machine,pair.dst_machine,size] += 1
expected = Counter()
for dst in ("magi_tp","magi_desktop"):
    for src, n in (("x86_server",108),("x86_desktop_heterogeneous_cpu0",140)):
        expected[src,dst,"ref"] = n
    other = "magi_tp" if dst == "magi_desktop" else "magi_desktop"
    for size,n in (("ref",37),("train",24),("test",15)):
        expected[other,dst,size] = n
    library=data.machines[dst].probe_library
    assert len(library)==45
    for frequencies in library.series.values():
        for phases in frequencies.values():
            for s in phases.values():
                assert s.rates.shape==(12,64) and np.isfinite(s.rates).all()
print(sorted(counts.items()),flush=True)
assert counts == expected
PY
train() {
    local family=$1 gpu=$2
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m perf_pred.training.train --config "configs/$family/$cfg" --stamp "$id" > "$out/$family.log" 2>&1
}
train resnet-film "$gpu_resnet" &
film_pid=$!
train resnet_sep "$gpu_sep" &
sep_pid=$!
status=0
wait "$film_pid" || status=1
wait "$sep_pid" || status=1
[[ $status == 0 ]]
for family in resnet-film resnet_sep; do
    exp="experiments/$family/$id-spec-invocations-12ch"
    "$py" - "$exp" "configs/$family/$cfg" <<'PY'
import csv,math,sys,tomllib
from pathlib import Path
exp=Path(sys.argv[1])
cfg=tomllib.loads(Path(sys.argv[2]).read_text())["training"]
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
for mode in cfg["modes"]:
    rows=read(exp/"training/history"/f"history.{mode}.csv")
    assert len(rows)==cfg["cross_machine"]["epochs"] and all(math.isfinite(float(r[k])) for r in rows for k in ("train_loss","val_loss"))
    assert (exp/"checkpoints"/f"cross_machine_{mode}.pt").stat().st_size
for mode in [*cfg["modes"],"affine","identity"]:
    rows=read(exp/"evaluation/metrics"/f"metrics.{mode}.csv")
    assert sum(r["metric"]=="log1p_rmse" for r in rows)==76
    assert all((r["split"],r["src_machine"],r["dst_machine"])==("test","magi_tp","magi_desktop") for r in rows)
PY
    cp "$exp/evaluation/metrics_overview.csv" "$out/$family-overview.csv"
    cp "$exp/evaluation/metrics_summary.csv" "$out/$family-summary.csv"
done
