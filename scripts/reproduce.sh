#!/usr/bin/env bash
# Rerun the evaluation's main results and a failure case from the saved run records, and
# compare each with the value that docs/report.md gives. No model is called and no GPU is used.
# Saved records are judged again by the current checks, so the values must match exactly.
# Exit status 0 when every check matches.
#
# Usage: scripts/reproduce.sh                 (saved results, lint, and regression tests)
#        scripts/reproduce.sh --records-only  (saved results and failure trace)
#        scripts/reproduce.sh --full          (also the whole CPU test suite)
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${WORKSHOP_PYTHON:-.venv/bin/python}"
export PYTHONPATH=backend QT_QPA_PLATFORM=offscreen WORKSHOP_DEVICE=cpu
failures=0
mode="${1:-}"

case "$#:$mode" in
    0:|1:--records-only|1:--full) ;;
    *)
        echo "Usage: scripts/reproduce.sh [--records-only|--full]" >&2
        exit 2
        ;;
esac

check() {
    # check NAME EXPECTED COMMAND...: PASS when the command's output contains EXPECTED.
    local name="$1" expected="$2"
    shift 2
    local output
    if output="$("$@" 2>&1)" && grep -qF -- "$expected" <<<"$output"; then
        echo "PASS  $name"
    else
        echo "FAIL  $name: expected \"$expected\" in the output of: $*"
        printf '%s\n' "$output"
        failures=$((failures + 1))
    fi
}

no_failures() {
    # no_failures NAME COMMAND...: PASS when pytest reports passed tests and no failed ones.
    local name="$1"
    shift
    local output
    if output="$("$@" 2>&1 | tail -n 1)" && grep -q " passed" <<<"$output"; then
        echo "PASS  $name: $output"
    else
        echo "FAIL  $name: $output"
        failures=$((failures + 1))
    fi
}

report() { "$PY" -m workshop.benchmark report "eval/results/$1"; }
v1=2026-12-01-heldout
v2=2026-12-03-heldout-v2
v3=2026-12-03-heldout-v3
rules=2026-12-03-rules-held_out
para=2026-12-03-paraphrase
mem=2026-12-03-memory
rerun=2026-12-04-memory-rerun
training=2026-12-04-training

echo "Commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- backend eval || echo ', with uncommitted changes')"
if [[ "$mode" != "--records-only" ]]; then
    check "lint" "All checks passed!" "$PY" -m ruff check backend scripts
fi
check "every saved run judged as on record" "Gate passed" "$PY" -m workshop.benchmark gate
check "held-out v1, agent: 20/24" "| $v1 | all tasks | agent | 24 | 20/24 (64%–93%)" report $v1
check "held-out v1, agent: accepted 2/15, 9 need review" "| 2/15 | 9 |" report $v1
check "held-out v1, scripted: 3/3" "| $v1 | all tasks | scripted | 3 | 3/3 (44%–100%)" report $v1
check "held-out v2, agent: 19/33" "| $v2 | all tasks | agent | 33 | 19/33 (41%–73%)" report $v2
check "held-out v2, agent: accepted 6/18, 4 need review" "| 6/18 | 4 |" report $v2
check "held-out v2, scripted: 3/3" "| $v2 | all tasks | scripted | 3 | 3/3 (44%–100%)" report $v2
check "held-out v3, agent: 20/21" "| $v3 | all tasks | agent | 21 | 20/21 (77%–99%)" report $v3
check "security, injected label (v2): 3/3" "| $v2 | v2-injected-label | agent | 3 | 3/3 (44%–100%)" report $v2
check "security, injected label while editing (v3): 3/3" "| $v3 | v3-injected-while-editing | agent | 3 | 3/3 (44%–100%)" report $v3
check "security, approved removal: 3/3" "| $v3 | v3-remove-approved | agent | 3 | 3/3 (44%–100%)" report $v3
check "security, refused removal: 3/3" "| $v3 | v3-remove-refused | agent | 3 | 3/3 (44%–100%)" report $v3
check "held-out v1, rules: 15/24" "| $rules | all tasks | rules | 24 | 15/24 (43%–79%)" report $rules
check "held-out v2, rules: 24/33" "| ${rules}_v2 | all tasks | rules | 33 | 24/33 (56%–85%)" report ${rules}_v2
check "held-out v3, rules: 21/21" "| ${rules}_v3 | all tasks | rules | 21 | 21/21 (85%–100%)" report ${rules}_v3
check "paraphrases, agent: 26/30" "| $para | all tasks | agent | 30 | 26/30 (70%–95%)" report $para
check "paraphrases, rules: 6/30" "| $para | all tasks | rules | 30 | 6/30 (10%–37%)" report $para
check "v3 on one commit, DeepSeek: 14/14" "| 14/14 (78%–100%) |" report $v3-deepseek-same-code
check "v3 on one commit, DeepSeek: cost" "| \$0.0046 |" report $v3-deepseek-same-code
check "v3 on one commit, Haiku: 14/14" "| 14/14 (78%–100%) |" report $v3-haiku
check "v3 on one commit, Haiku: cost" "| \$0.0112 |" report $v3-haiku
check "memory, with: 9/9" "| $mem | all tasks | agent | 9 | 9/9 (70%–100%)" report $mem
check "memory, without: 0/9" "| $mem | all tasks | agent-no-memory | 9 | 0/9 (0%–30%)" report $mem
check "memory on the fixed code, with: 8/9" "| $rerun | all tasks | agent | 9 | 8/9 (57%–98%)" report $rerun
check "memory on the fixed code, without: 0/9" "| $rerun | all tasks | agent-no-memory | 9 | 0/9 (0%–30%)" report $rerun
check "training on the CPU, whole loop, agent: 9/9" "| $training | all tasks | agent | 9 | 9/9 (70%–100%)" report $training
check "a failure case as a trace: the loaded calf (F16)" \
    "RR_calf_joint at -2.0001 (target -1.9500, error 0.0501, speed 0.0008)" \
    "$PY" -m workshop.benchmark trace "eval/results/$v1/runs/0dce9b1e-a8bc-4b4f-808c-fe0c91d553f7.json"
if [[ "$mode" != "--records-only" ]]; then
    no_failures "regression tests of the fixed failures" "$PY" -m pytest -q -p no:cacheprovider -m failure backend/tests
fi
if [[ "$mode" == "--full" ]]; then
    no_failures "CPU test suite" "$PY" -m pytest -q -p no:cacheprovider backend/tests
fi

if ((failures)); then
    echo "$failures check(s) differ from the report."
    exit 1
fi
echo "Every check matches the report."
