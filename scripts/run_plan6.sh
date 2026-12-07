#!/usr/bin/env bash
# Post-sync pipeline: perf_data processed -> adapters -> audit -> plan 6 training.
# Run after the tp hybrid tree has been rsynced to the desktop.
set -euo pipefail
cd "$(dirname "$0")/.."
PERF_DATA=${PERF_DATA:-$HOME/CODE/perf_data}
RUN_ID=${1:-$(date -u +%Y%m%dT%H%M%SZ)_plan6}
EPOCHS1=${EPOCHS1:-150}
EPOCHS2=${EPOCHS2:-150}
EPOCHS3=${EPOCHS3:-200}
PURE_ABLATION=${PURE_ABLATION:-0}

echo "[1/6] process_raw"
(cd "$PERF_DATA" && uv run python scripts/process_raw.py)
echo "[2/6] copy processed"
rsync -a "$PERF_DATA/data/processed/" data/processed/
echo "[3/6] pure adapter"
for m in magi_desktop magi_tp; do
  uv run python -m perf_pred.data.micro_adapter pure --machine "$m" --out data/demo/micro_npz
done
echo "[4/6] hybrid adapter"
for m in magi_desktop magi_tp; do
  uv run python -m perf_pred.data.micro_adapter compositions --machine "$m"
  uv run python -m perf_pred.data.micro_adapter hybrid --machine "$m" --out data/demo/micro_npz
done
echo "[5/6] probe audit"
uv run python -m perf_pred.audit.probe_audit
echo "[6/6] train"
mkdir -p "experiments/$RUN_ID"
EXTRA=()
if [ "$PURE_ABLATION" = "1" ]; then EXTRA+=(--pure-ablation); fi
uv run python -m perf_pred.training.ranker_pipeline \
  --run-id "$RUN_ID" --epochs1 "$EPOCHS1" --epochs2 "$EPOCHS2" --epochs3 "$EPOCHS3" \
  "${EXTRA[@]}" > "experiments/$RUN_ID/train.log" 2>&1
echo "done: experiments/$RUN_ID/report.md"
