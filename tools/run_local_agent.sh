#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
  PY="${PYTHON_BIN}"
elif [[ -x "${ROOT_DIR}/.venv/bin/python3" ]]; then
  PY="${ROOT_DIR}/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  PY="/usr/bin/python3"
fi

exec "${PY}" -m linux_cu.local_agent "$@"
