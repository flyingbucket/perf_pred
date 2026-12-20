#!/usr/bin/env bash
# Train Magi TP -> desktop for 50 epochs on SPEC and hybrid workloads, then test in reverse.
# The shared runner validates the pinned worktree and writes logs, metrics, and checkpoints.
set -euo pipefail

if (( $# < 5 || $# > 7 )); then
    printf 'Usage: %s REMOTE_ROOT REMOTE BRANCH SHA RUN_ID [ORIGIN_BUNDLE] [CACHE_SEED]\n' "$0" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "$0")" && pwd -P)
exec bash "$script_dir/20261215T185628Z-resnet-x86-train.sh" \
    "$1" "$2" "$3" "$4" "$5" 16 50 0 "${6:-}" "${7:-}" \
    configs/resnet-film/cross_machine_magi_hybrid.toml
