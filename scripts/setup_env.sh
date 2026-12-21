#!/usr/bin/env bash
set +x
set -euo pipefail


# ===========================================================
#                  Project Directory and Help
# ===========================================================
case "${1:-}" in
  --help|-h)
    printf '%s\n' 'Usage: bash scripts/setup_env.sh [--cuda]' \
      'Create .venv and install requirements.txt. Set PYTHON_BIN to select Python 3.11 or 3.12.' \
      'Linux defaults to CPU PyTorch. Use --cuda for CUDA or TORCH_INDEX_URL for a custom wheel index.'
    exit 0 ;;
  --cuda) [[ $# -eq 1 ]] || exit 2 ;;
  *) [[ $# -eq 0 ]] || { echo 'Use --help for setup options.' >&2; exit 2; } ;;
esac
if [[ "${PYTHON_BIN:-}" == */* && "$PYTHON_BIN" != /* ]]; then
  PYTHON_BIN="$PWD/$PYTHON_BIN"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]:-${0:-scripts/setup_env.sh}}")/.."


# ===========================================================
#                    Interpreter Selection
# ===========================================================
uv_path=$(command -v uv || true)
if [[ -z "${PYTHON_BIN:-}" && -x .venv/bin/python ]]; then
  PYTHON_BIN="$PWD/.venv/bin/python"
fi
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
  installer=("$uv_path" pip install --python .venv/bin/python)
else
  installer=(.venv/bin/python -m pip install)
fi

torch_index="${TORCH_INDEX_URL:-}"
if [[ -z "$torch_index" && "$(uname -s)" == Linux ]]; then
  if [[ "${1:-}" == --cuda ]]; then
    torch_index=https://download.pytorch.org/whl/cu128
  else
    torch_index=https://download.pytorch.org/whl/cpu
  fi
fi
if [[ -n "$torch_index" ]]; then
  # Keep the dedicated wheel index scoped to torch. Other packages use the normal index.
  torch_spec=$(grep -E '^torch[<>=!~]' requirements.txt)
  reinstall=()
  if [[ "${1:-}" == --cuda || -n "${TORCH_INDEX_URL:-}" ]]; then
    if [[ -n "$uv_path" ]]; then reinstall=(--reinstall-package torch); else reinstall=(--force-reinstall); fi
  fi
  "${installer[@]}" "${reinstall[@]}" --no-deps --index-url "$torch_index" "$torch_spec"
fi
"${installer[@]}" -r requirements.txt
