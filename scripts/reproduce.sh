#!/usr/bin/env bash
# Rerun the evaluation's main results and a failure case from the saved run records, and
# compare each with the value that docs/report.md gives. No model is called and no GPU is used.
# Saved records are judged again by the current checks, so the values must match exactly.
# Exit status 0 when every check matches.
#
# Usage: scripts/reproduce.sh            (about 1 minute)
#        scripts/reproduce.sh --full     (also the whole CPU test suite, about 5 minutes)
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${WORKSHOP_PYTHON:-.venv/bin/python}"
export PYTHONPATH=backend QT_QPA_PLATFORM=offscreen WORKSHOP_DEVICE=cpu
failures=0

check() {
    # check NAME EXPECTED COMMAND...: PASS when the command's output contains EXPECTED.
    local name="$1" expected="$2"
    shift 2
    local output
    output="$("$@" 2>&1)"
    if grep -qF -- "$expected" <<<"$output"; then
        echo "PASS  $name"
    else
        echo "FAIL  $name: expected \"$expected\" in the output of: $*"
        failures=$((failures + 1))
    fi
}

no_failures() {
    # no_failures NAME COMMAND...: PASS when pytest reports passed tests and no failed ones.
    local name="$1"
    shift
    local output
    output="$("$@" 2>&1 | tail -n 1)"
    if grep -q " passed" <<<"$output" && ! grep -q "failed" <<<"$output"; then
        echo "PASS  $name: $output"
    else
        echo "FAIL  $name: $output"
        failures=$((failures + 1))
    fi
}

report() { "$PY" -m workshop.benchmark report "eval/results/$1"; }
v1=2026-12-01-heldout
v2=2026-12-03-heldout-v2

echo "Commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- backend eval || echo ', with uncommitted changes')"
check "lint" "All checks passed!" "$PY" -m ruff check backend scripts
check "every saved run judged as on record" "Gate passed" "$PY" -m workshop.benchmark gate
check "held-out v1, agent: 20/24" "| $v1 | all tasks | agent | 24 | 20/24 (64%–93%)" report $v1
check "held-out v1, agent: accepted 2/15, 9 need review" "| 2/15 | 9 |" report $v1
check "held-out v1, scripted: 3/3" "| $v1 | all tasks | scripted | 3 | 3/3 (44%–100%)" report $v1
check "held-out v2, agent: 19/33" "| $v2 | all tasks | agent | 33 | 19/33 (41%–73%)" report $v2
check "held-out v2, agent: accepted 6/18, 4 need review" "| 6/18 | 4 |" report $v2
check "held-out v2, scripted: 3/3" "| $v2 | all tasks | scripted | 3 | 3/3 (44%–100%)" report $v2
check "a failure case as a trace: the loaded calf (F16)" "settled outside 0.03" \
    "$PY" -m workshop.benchmark trace "eval/results/$v1/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json"
no_failures "regression tests of the fixed failures" "$PY" -m pytest -q -p no:cacheprovider -m failure backend/tests
if [[ "${1:-}" == "--full" ]]; then
    no_failures "CPU test suite" "$PY" -m pytest -q -p no:cacheprovider backend/tests
fi

if ((failures)); then
    echo "$failures check(s) differ from the report."
    exit 1
fi
echo "Every check matches the report."
