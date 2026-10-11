#!/usr/bin/env bash
# Use Ollama's own server; support a system or task-local portable installation.
set -euo pipefail

if command -v ollama >/dev/null 2>&1; then
  exec ollama serve
fi

workshop_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ollama_binary="$workshop_root/artifacts/ollama-runtime/bin/ollama"
if [[ -x "$ollama_binary" ]]; then
  export OLLAMA_MODELS="${OLLAMA_MODELS:-$workshop_root/artifacts/ollama-models}"
  exec "$ollama_binary" serve
fi

printf '%s\n' 'Install Ollama first: https://docs.ollama.com/linux' >&2
exit 1
