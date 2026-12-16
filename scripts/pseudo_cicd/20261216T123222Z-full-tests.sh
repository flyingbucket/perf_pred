#!/usr/bin/env bash
# Run the full pytest suite in the synced perf_pred checkout.
# Input: the expected commit SHA. Output: logs and status in artifact_cicd.
set -Eeuo pipefail

if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ ]]; then
    printf 'Usage: %s EXPECTED_SHA\n' "$0" >&2
    exit 2
fi
sha=$1
run_id=${0##*/}
run_id=${run_id%.sh}
root=$(cd "$(dirname "$0")/../.." && pwd -P)
[[ $(pwd -P) == "$root" && $(git rev-parse --show-toplevel) == "$root" ]]

logs="$root/artifact_cicd/$run_id"
mkdir -p "$logs"
[[ -w $logs ]]
exec >"$logs/script.log" 2>&1
status="$logs/status.tsv"
finish() {
    local result=$?
    printf 'ended_utc\t%s\nexit_code\t%s\n' "$(date -u +%FT%TZ)" "$result" >>"$status"
}
trap finish EXIT

actual_sha=$(git rev-parse HEAD)
printf 'started_utc\t%s\nrun_id\t%s\npid\t%s\nexpected_sha\t%s\nactual_sha\t%s\nbranch\t%s\ncheckout\t%s\n' \
    "$(date -u +%FT%TZ)" "$run_id" "$$" "$sha" "$actual_sha" \
    "$(git branch --show-current)" "$root" >"$status"
if [[ $actual_sha != "$sha" ]]; then
    printf 'Expected %s, found %s\n' "$sha" "$actual_sha" >&2
    exit 2
fi

python="$root/.venv/bin/python"
[[ -x $python && -d tests && -r pyproject.toml ]]
[[ -d data/PerfCount_processed && -d data/machines ]]
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
{
    "$python" -V
    "$python" -c 'import pytest, torch; print(f"pytest={pytest.__version__} torch={torch.__version__}")'
} >"$logs/environment.log" 2>&1

printf 'command\t.venv/bin/python -m pytest -q tests\ntest_log\t%s\n' "$logs/test.log" >>"$status"
result=0
"$python" -m pytest -q tests >"$logs/test.log" 2>&1 || result=$?
printf 'pytest_exit_code\t%s\n' "$result" >>"$status"
exit "$result"
