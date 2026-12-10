#!/usr/bin/env bash
# Post-sync pipeline: perf_data processed -> adapters -> audit -> end-to-end training.
# Run after the tp hybrid tree has been rsynced to the desktop.
set -euo pipefail
cd "$(dirname "$0")/.."
PERF_DATA=${PERF_DATA:-$HOME/CODE/perf_data}
CONFIG=${CONFIG:-configs/transformer/end2end.toml}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
# Widths must cover every [params.bins] value in CONFIG (plus 32/128 for the audit).
HYBRID_BINS=${HYBRID_BINS:-32,64,128,1024}

echo "[1/6] process_raw"
(cd "$PERF_DATA" && uv run python scripts/process_raw.py)
echo "[2/6] copy processed"
rsync -a "$PERF_DATA/data/processed/" data/processed/
echo "[3/6] probe adapter"
# tp first, desktop last: the desktop build writes the library, so an
# incomplete tp tree cannot shrink it.
for m in magi_tp magi_desktop; do
  uv run python -m perf_pred.data.micro_adapter probe --machine "$m" --out data/demo/micro_npz --library data/demo/probe_library.json --bins "$HYBRID_BINS" --raw-root "$PERF_DATA/data/raw"
done
echo "[4/6] hybrid adapter"
for m in magi_desktop magi_tp; do
  uv run python -m perf_pred.data.micro_adapter compositions --machine "$m"
  uv run python -m perf_pred.data.micro_adapter hybrid --machine "$m" --out data/demo/micro_npz --bins "$HYBRID_BINS"
done
echo "[5/6] probe audit"
uv run python -m perf_pred.audit.probe_audit
echo "[6/6] train"

RUN_DIR=$(uv run python -m perf_pred.config path --config "$CONFIG" --stamp "$STAMP")
mkdir -p "$RUN_DIR"
uv run python -m perf_pred.training.train --config "$CONFIG" --stamp "$STAMP" 2>&1 | tee "$RUN_DIR/train.log"
echo "done: $RUN_DIR/report.md"
