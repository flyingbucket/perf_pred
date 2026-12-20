#!/usr/bin/env bash
# Repeat the Magi SPEC + hybrid experiment using the five non-cycle channels.
# Train TP -> desktop for 50 epochs at batch size 16, then evaluate desktop -> TP.
set -euo pipefail

if (( $# < 5 || $# > 7 )); then
    printf 'Usage: %s REMOTE_ROOT REMOTE BRANCH SHA RUN_ID [ORIGIN_BUNDLE] [CACHE_SEED]\n' "$0" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "$0")" && pwd -P)
exec bash "$script_dir/20261215T185628Z-resnet-x86-train.sh" \
    "$1" "$2" "$3" "$4" "$5" 16 50 0 "${6:-}" "${7:-}" \
    configs/resnet-film/cross_machine_magi_hybrid.toml
