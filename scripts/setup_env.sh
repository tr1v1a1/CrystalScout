#!/usr/bin/env bash
set +x
set -euo pipefail


# ===========================================================
#                  Project Directory and Help
# ===========================================================
cd -- "$(dirname -- "${BASH_SOURCE[0]:-${0:-scripts/setup_env.sh}}")/.."
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo 'Creates .venv and installs requirements.txt. Python 3.11 or 3.12 is recommended. Set PYTHON_BIN to choose the interpreter.'
  exit 0
fi


# ===========================================================
#                    Interpreter Selection
# ===========================================================
uv_path=$(command -v uv || true)
py_path=$(command -v -- "${PYTHON_BIN:-python3}" || true)
if [[ -n "$py_path" && "$py_path" != /* ]]; then py_path="$PWD/$py_path"; fi
if [[ -n "${PYTHON_BIN:-}" || -z "$uv_path" ]]; then
  [[ -n "$py_path" ]] || { echo "Python interpreter not found: ${PYTHON_BIN:-python3}" >&2; exit 1; }
  "$py_path" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ required; set PYTHON_BIN or install uv.")'
elif [[ -z "$py_path" ]] || ! "$py_path" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))'; then
  py_path=3.12
fi


# ===========================================================
#                     Virtual Environment
# ===========================================================
if [[ ! -x .venv/bin/python ]]; then
  if [[ -n "$uv_path" ]]; then
    "$uv_path" venv --python "$py_path" .venv
  else
    "$py_path" -m venv .venv || { echo 'Install python3-venv or uv, then repeat bash generate.sh --setup.' >&2; exit 1; }
  fi
fi


# ===========================================================
#                   Dependency Installation
# ===========================================================
if [[ -n "$uv_path" ]]; then
  "$uv_path" pip install --python .venv/bin/python -r requirements.txt
else
  .venv/bin/python -m pip install -r requirements.txt
fi
