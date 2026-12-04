#!/usr/bin/env bash
# For a teammate or reviewer with a GPU that runs MuJoCo Warp (Volta or newer): reproduce the
# report's numbers, then run the rules and scripted baselines on every held-out task on the CPU
# and on the GPU, from the same commit, and compare the verdicts task by task. No model is
# called, so it needs no API key and costs nothing. About 30-40 minutes.
#
# Usage: scripts/gpu-check.sh
#        DEVICES="cpu" SPLITS="held_out" scripts/gpu-check.sh   (a short dry run)
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${WORKSHOP_PYTHON:-.venv/bin/python}"
export PYTHONPATH=backend QT_QPA_PLATFORM=offscreen
DEVICES="${DEVICES:-cpu cuda:0}"
SPLITS="${SPLITS:-held_out held_out_v2 held_out_v3}"
stamp="$(date +%Y-%m-%d)-$(git rev-parse --short HEAD)"

echo "== Commit $(git rev-parse --short HEAD) on $(hostname)"
if [[ " $DEVICES " == *" cuda"* ]]; then
    if ! "$PY" -c "from workshop import runtime_install as r; import sys; print('GPU:', r.nvidia_gpu(), 'compute', r.gpu_compute_capability()); sys.exit(0 if r.physics_gpu() else 1)"; then
        echo "This GPU cannot run MuJoCo Warp (Volta or newer is needed). Run on another machine."
        exit 1
    fi
fi

echo "== 1. Reproduce the report from the saved runs (CPU, no key)"
[[ -n "${SKIP_REPRODUCE:-}" ]] || WORKSHOP_PYTHON="$PY" scripts/reproduce.sh || echo "reproduce.sh reported a mismatch: note it."

echo "== 2. Rules and scripted baselines on each device"
batches=()
for device in $DEVICES; do
    tag="${device%%:*}"
    for split in $SPLITS; do
        out="eval/results/${stamp}-device-${tag}-${split}"
        echo "-- $split on $device -> $out"
        "$PY" -m workshop.benchmark run --out "$out" --split "$split" \
            --condition rules --condition scripted --repeats 1 --device "$device" >/dev/null 2>&1 \
            || echo "   run failed on $device ($split): see $out"
        batches+=("$out")
    done
done

echo "== 3. Verdicts per task, CPU against GPU"
"$PY" - "${batches[@]}" <<'EOF'
import json, sys
from collections import defaultdict
from pathlib import Path
seen = defaultdict(dict)
for batch in map(Path, sys.argv[1:]):
    device = batch.name.split("-device-")[1].split("-", 1)[0]
    rows = batch / "rows.jsonl"
    if not rows.exists():
        continue
    for line in rows.read_text().splitlines():
        row = json.loads(line)
        if "run_id" in row:
            seen[(row["task"], row["condition"])][device] = row["success"]
devices = sorted({d for v in seen.values() for d in v})
same = sum(1 for v in seen.values() if len(set(v.values())) == 1 and len(v) == len(devices))
print(f"{'task':32} {'condition':9} " + " ".join(f"{d:>6}" for d in devices))
for (task, condition), by in sorted(seen.items()):
    marks = " ".join(f"{('pass' if by.get(d) else 'fail') if d in by else '-':>6}" for d in devices)
    flag = "" if len(set(by.values())) == 1 else "   <- differs"
    print(f"{task:32} {condition:9} {marks}{flag}")
print(f"\nSame verdict on every device: {same} of {len(seen)} task-condition pairs.")
EOF

echo "== 4. To record the result"
echo "   scripts/run-benchmark.sh gate --update"
echo "   git add eval/results/${stamp}-device-* eval/gate.json && git commit -m '[docs] Add the CPU and GPU baselines on the same commit'"
