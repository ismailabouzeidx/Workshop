#!/usr/bin/env bash
set -euo pipefail

WORKSHOP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSHOP_PYTHON="${WORKSHOP_API_PYTHON:-python3}"
WORKSHOP_NODE_DIR="/home/ismo/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin"
WORKSHOP_API_URL="${WORKSHOP_BACKEND_URL:-http://127.0.0.1:8010}"
WORKSHOP_WEB_URL="http://127.0.0.1:3000"
WORKSHOP_VINEXT_LOCK="$WORKSHOP_DIR/.vinext/dev/lock.json"
WORKSHOP_API_PID=""

if [[ -d "$WORKSHOP_NODE_DIR" ]]; then
  export PATH="$WORKSHOP_NODE_DIR:$PATH"
fi
export PYTHONPATH="$WORKSHOP_DIR/backend${PYTHONPATH:+:$PYTHONPATH}"

cd "$WORKSHOP_DIR"

cleanup() {
  if [[ -n "$WORKSHOP_API_PID" ]]; then
    kill "$WORKSHOP_API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if curl --silent --fail --max-time 1 "$WORKSHOP_API_URL/api/health" >/dev/null; then
  echo "Workshop API is already running at $WORKSHOP_API_URL"
else
  "$WORKSHOP_PYTHON" -m uvicorn workshop.app:app --host 127.0.0.1 --port 8010 &
  WORKSHOP_API_PID=$!
  for _ in {1..50}; do
    if curl --silent --fail --max-time 1 "$WORKSHOP_API_URL/api/health" >/dev/null; then
      break
    fi
    if ! kill -0 "$WORKSHOP_API_PID" 2>/dev/null; then
      wait "$WORKSHOP_API_PID"
      exit $?
    fi
    sleep 0.1
  done
  if ! curl --silent --fail --max-time 1 "$WORKSHOP_API_URL/api/health" >/dev/null; then
    echo "Workshop API did not become ready at $WORKSHOP_API_URL" >&2
    exit 1
  fi
fi

if curl --silent --fail --max-time 1 "$WORKSHOP_WEB_URL" >/dev/null; then
  echo "Workshop UI is already running at $WORKSHOP_WEB_URL"
  if [[ -n "$WORKSHOP_API_PID" ]]; then
    wait "$WORKSHOP_API_PID"
  fi
  exit 0
fi

if [[ -f "$WORKSHOP_VINEXT_LOCK" ]]; then
  mv "$WORKSHOP_VINEXT_LOCK" "$WORKSHOP_VINEXT_LOCK.stale.$$"
  echo "Recovered a stale Workshop UI development lock."
fi

npm run dev
