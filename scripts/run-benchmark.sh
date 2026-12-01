#!/usr/bin/env bash
# Run Workshop's benchmark headless with the same settings ./workshop uses (.env).
#   scripts/run-benchmark.sh run --out eval/results/NAME --repeats 5
#   scripts/run-benchmark.sh report eval/results/NAME
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
PYTHON="${WORKSHOP_PYTHON:-.venv/bin/python}"
export PYTHONPATH="$PWD/backend${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -m workshop.benchmark "$@"
