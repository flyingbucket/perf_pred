#!/usr/bin/env bash
# Test report generation and organize only the two phase-labelled SPEC runs.
set -euo pipefail
sha=${1:?expected SHA}
[[ "$(pwd -P)" == "$(realpath "$(git rev-parse --show-toplevel)")" && "$(git rev-parse HEAD)" == "$sha" ]]
out="artifact_cicd/$(basename "$0" .sh)"
mkdir -p "$out"
exec >"$out/script.log" 2>&1
printf 'sha=%s\nstart=%s\n' "$sha" "$(date -u +%FT%TZ)" >"$out/status"
trap 'printf "exit_code=%s\nend=%s\n" "$?" "$(date -u +%FT%TZ)" >>"$out/status"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
py=.venv/bin/python
"$py" -m pytest -q tests >"$out/pytest.log" 2>&1
for model in resnet-film resnet_sep; do
    run="experiments/$model/20261218T024400Z-spec-invocations-spec-invocations-12ch"
    "$py" -m perf_pred.evaluation.report run "$run" --organize
    "$py" - "$run" <<'PY'
import csv
import math
import sys
from pathlib import Path
from PIL import Image

run = Path(sys.argv[1])
with (run/"evaluation/comparisons.csv").open() as f:
    rows = list(csv.DictReader(f))
with (run/"evaluation/metrics_summary.csv").open() as f:
    scores = {r["mode"]: float(r["mean"]) for r in csv.DictReader(f)
              if r["metric"] == "macro_nrmse" and r["scope"] == "overall"}
expected = {(m, b) for m in scores.keys() - {"identity", "affine"}
            for b in ("identity", "affine", "scratch") if m != b}
assert {(r["model"], r["baseline"]) for r in rows} == expected and len(rows) == len(expected)
for row in rows:
    assert row["status"] == "ok" and (row["pairs"], row["benchmarks"]) == ("76", "24")
    assert math.isclose(float(row["model_macro_nrmse"]), scores[row["model"]], rel_tol=1e-7)
    assert math.isclose(float(row["baseline_macro_nrmse"]), scores[row["baseline"]], rel_tol=1e-7)
for path in ("training/figures/loss.png", "evaluation/figures/paired_deltas.png",
             "evaluation/figures/benchmark_deltas.png", "evaluation/figures/channel_nrmse.png"):
    with Image.open(run/path) as image:
        image.verify()
print(run, len(rows), "paired comparisons and four PNGs verified")
PY
done
