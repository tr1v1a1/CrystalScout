#!/usr/bin/env bash
set +x
set -euo pipefail


# ===========================================================
#        External LLM API Configuration (Live Run Only)
# ===========================================================
clear_api_credentials() {
  unset API_KEY MODEL API_BASE_URL REASONING_EFFORT
}


# ===========================================================
#              Evaluation & Runtime Configuration
# ===========================================================
select_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin="$PYTHON_BIN"
  elif [[ -x "$root/.venv/bin/python" ]]; then
    python_bin="$root/.venv/bin/python"
  else
    python_bin=python3
  fi
}

setup_environment() {
  cd -- "$root"
  bash scripts/setup_env.sh "$@"
  select_python
  "$python_bin" -B scripts/setup_resources.py --download
  COMPUTE_BACKEND=local LOCAL_PYTHON="$root/.venv/bin/python" RESOURCE_DIR="$root/runtime/resources" \
    exec bash generate.sh --check-env
}


# ===========================================================
#             Path Resolution & Credential Loading
# ===========================================================
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-${0:-generate.sh}}")" && pwd -P)"
if [[ "${PYTHON_BIN:-}" == */* && "$PYTHON_BIN" != /* ]]; then
  export PYTHON_BIN="$PWD/$PYTHON_BIN"
fi
select_python
# API setup may need the environment for --from-env. Live runners load their own settings.
case "${1:-}" in
  --DEVICE|--device|--setup-device|--device-setup|--DEVICE-setup|--setup|--setup-resources|--verify)
    clear_api_credentials ;;
esac


# ===========================================================
#                   CLI Mode Dispatch & Help
# ===========================================================
option() {
  printf '  %-28s  %s\n' "${1:-}" "${2:-}"
}

show_help() {
  printf '%s\n' 'CrystalScout' 'Usage: bash generate.sh MODE [options]' '' 'Search materials'
  option '--prepare [--ranked]' 'Index the four-file development bundle. Use --check to validate.'
  option '--search' 'Default: 150 exports, development.json required, no model API.'
  option '  --target-exports 150|1000' 'Set the target. Use --run-dir DIR to select the output folder.'
  option '  --goal TEXT [--live]' 'Reuse a saved recipe. Only --live permits paid model calls.'
  option '  --inspect | --refresh' 'Inspect a goal recipe or rebuild it with --live.'
  option '  --ranked' 'Use --goal with the ranking from --prepare --ranked.'
  option '  --mp-blind' 'Use MP and geometry only until terminal novelty scoring.'
  option '  --r4-panel 80|200|1000' 'Use bundled parents without development data. Optional --live.'
  option '  --decision-tools' 'Use with --goal TEXT. Add --panel-pilot for the 400-parent panel.'
  option '--smoke-test [--run-dir DIR]' 'Test real physics on two crystals without API calls.'
  option '--evaluate [FILE]' 'Re-score structures (default input.json). Optional --reference FILE.'
  option '--verify' 'Verify the MP blind benchmark offline.'
  printf '\n%s\n' 'Configure and check'
  option '--DEVICE setup' 'Configure compute (default Colab CPU). --test checks access without a VM.'
  option '--API setup [--effort LEVEL]' 'Configure the model. --test sends a potentially billable request.'
  option '' 'Omit effort by default or use none, minimal, low, medium, high or xhigh.'
  option '  Setup options' '--show, --test, --from-env, --clear or --help for either setup command.'
  option '--check-env' 'Verify the scientific environment on the selected backend.'
  option '--setup [--cuda]' 'Install locally (Linux defaults to CPU) and download resources.'
  option '--setup-resources' 'Download scientific resources. Neither installer supplies development data.'
  printf '\n%s\n' 'Seed-based generation'
  option '--run' 'Generate 1,000 by default. Only the llm selector uses API access.'
  option '  --selector MODE' 'Choose llm (default), utility or random.'
  option '  --seeds FILE' 'Set the seed file. Optional --reference FILE and --seed INT.'
  option '  --target-exports N' 'Set the target. Optional --token-limit N.'
  option '  --run-dir DIR' 'Set the working directory. Optional --output FILE.'
  option '  --no-gap-model' 'Accepted for compatibility. Gap scoring was removed.'
  option '--resume DIR' 'Resume a seed-based run or a smoke test.'
  printf '\n%s\n' 'Use --search --help, --API setup --help or --DEVICE setup --help. See docs/usage.md.'
}

if (( $# == 0 )); then set -- --help; fi
case "${1:-}" in
  --help|-h)
    show_help
    exit 0 ;;
  --DEVICE|--device|--API|--api)
    mode="${1:-}"
    if [[ "${2:-}" != setup ]]; then echo "Use $mode setup --help." >&2; exit 2; fi
    shift 2
    case "$mode" in
      --DEVICE|--device) set -- --setup-device "$@" ;;
      *) set -- --setup-api "$@" ;;
    esac ;;
esac


# ===========================================================
#                  Execution & Runner Handoff
# ===========================================================
case "${1:-}" in
  --setup-device|--device-setup|--DEVICE-setup)
    shift
    exec "$python_bin" -B "$root/scripts/setup_device.py" "$@" ;;
  --setup-api|--api-setup|--API-setup)
    shift
    exec "$python_bin" -B "$root/scripts/setup_api.py" "$@" ;;
  --setup)
    shift
    [[ $# -eq 0 || ( $# -eq 1 && "${1:-}" == --cuda ) ]] || exit 2
    setup_environment "$@" ;;
  --setup-resources)
    [[ $# -eq 1 ]] || exit 2
    exec "$python_bin" -B "$root/scripts/setup_resources.py" --download ;;
  --verify)
    [[ $# -eq 1 ]] || { echo 'Use --verify alone.' >&2; exit 2; }
    exec "$python_bin" -I -B "$root/scripts/portable.py" --verify ;;
  *)
    exec "$python_bin" -B "$root/scripts/portable.py" "$@" ;;
esac
