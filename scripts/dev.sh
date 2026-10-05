#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Load local settings before starting either process.
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
WORKSHOP_RUNTIME_PYTHON="${WORKSHOP_PYTHON:-.venv/bin/python}"
if [[ ! -x "$WORKSHOP_RUNTIME_PYTHON" ]] && ! command -v "$WORKSHOP_RUNTIME_PYTHON" >/dev/null; then
  echo "Install requirements.txt into .venv or set WORKSHOP_PYTHON to your Python environment." >&2
  exit 1
fi

cleanup() {
  kill "$WORKSHOP_API_PID" "$WORKSHOP_UI_PID" 2>/dev/null || true
  wait "$WORKSHOP_API_PID" "$WORKSHOP_UI_PID" 2>/dev/null || true
}

PYTHONPATH=backend "$WORKSHOP_RUNTIME_PYTHON" -m uvicorn workshop.app:app --host 127.0.0.1 --port 8010 &
WORKSHOP_API_PID=$!
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 3000 --strictPort &
WORKSHOP_UI_PID=$!
trap cleanup EXIT INT TERM
wait -n "$WORKSHOP_API_PID" "$WORKSHOP_UI_PID"
