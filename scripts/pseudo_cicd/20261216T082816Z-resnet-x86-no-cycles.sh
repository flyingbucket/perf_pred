#!/usr/bin/env bash
# Repeat the x86 transfer experiment with the configured five non-cycle channels.
# Run all five modes with batch size 32, 60 pretrain epochs, and 30 finetune epochs.
set -euo pipefail

if (( $# < 5 || $# > 7 )); then
    printf 'Usage: %s REMOTE_ROOT REMOTE BRANCH SHA RUN_ID [ORIGIN_BUNDLE] [CACHE_SEED]\n' "$0" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "$0")" && pwd -P)
exec bash "$script_dir/20261215T185628Z-resnet-x86-train.sh" \
    "$1" "$2" "$3" "$4" "$5" 32 60 30 "${6:-}" "${7:-}" \
    configs/resnet-film/cross_machine_x86.toml
