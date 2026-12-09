#!/usr/bin/env bash
# Unified CLI entrypoint for WheelLeg RL (MuJoCo & Isaac Gym).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python}}"

usage() {
  cat <<'HELP'
Usage: ./manage.sh <command> [args]

Dual-Backend Workflows (position_velocity_v1):
  train             Train shared balance policy (--backend isaacgym|mujoco)
  eval              Run continuous-standing acceptance (--backend isaacgym|mujoco)
  check-backend     Verify timing, actuator caps, and reset isolation (--backend isaacgym|mujoco)

MuJoCo Interactive & Audit (Python 3.10+, wheelleg_mujoco env):
  demo              Launch MuJoCo keyboard viewer with bundled RL H723 policy
  sim               Run non-RL classical controllers (default: --backend mujoco --controller lqr)
  mujoco-check      Run URDF->MJCF physical parity audit
  mujoco-eval       Deterministic multi-seed MuJoCo playback

Deployment & Verification:
  check-model       Static CAD URDF / mesh / closed-chain pose check (no simulator needed)
  export-policy     Export deterministic TorchScript / ONNX actor
  export-c          Export portable heap-free float32 C actor (actor.c / actor.h)
  test              Run unit tests and architecture boundary checks

General:
  run <args>        Run any Python module (`-m ...`) or script with workspace env configured

Examples:
  ./manage.sh demo --terrain flat --seconds 300
  ./manage.sh sim --controller lqr --viewer --terrain flat --seconds 300
  ./manage.sh sim --backend isaacgym --controller lqr --num-envs 16 --seconds 10
  ./manage.sh train --backend isaacgym --num-envs 512 --iterations 200
  ./manage.sh train --backend mujoco --experiment balance_direct_pd --num-envs 8
  ./manage.sh eval --backend mujoco --checkpoint <path> --heights 0.09 --seeds 42 --report logs/eval.json
  ./manage.sh check-backend --backend mujoco --report logs/check_mujoco.json
  ./manage.sh export-policy --checkpoint <path> --output exports/my_policy --require-onnx
  ./manage.sh test

Tip: Activate the matching conda environment first (`isaacgym` or `wheelleg_mujoco`),
     or override the interpreter via `PYTHON_BIN=/path/to/python ./manage.sh ...`.
HELP
}

has_help_flag() {
  for arg in "$@"; do
    case "$arg" in
      -h|--help) return 0 ;;
    esac
  done
  return 1
}

extract_backend() {
  local prev=""
  for arg in "$@"; do
    if [[ "$prev" == "--backend" ]]; then
      printf '%s' "$arg"
      return 0
    fi
    case "$arg" in
      --backend=*)
        printf '%s' "${arg#--backend=}"
        return 0
        ;;
    esac
    prev="$arg"
  done
  return 1
}

run_python() {
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'Error: Python interpreter not found: %s\n' "$PYTHON_BIN" >&2
    printf 'Activate your conda environment or set PYTHON_BIN=/path/to/python.\n' >&2
    exit 2
  fi
  local prefix
  prefix="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
  export PATH="$prefix/bin:$PATH"
  # Isaac Gym's Python 3.8 extension needs libpython from the active environment.
  export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  cd "$ROOT"
  exec "$PYTHON_BIN" "$@"
}

check_python_module() {
  local module="$1"
  local env_hint="$2"
  local req_file="$3"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'Error: Python interpreter not found: %s\n' "$PYTHON_BIN" >&2
    printf 'Activate your conda environment or set PYTHON_BIN=/path/to/python.\n' >&2
    exit 2
  fi
  local prefix
  prefix="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
  if ! LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$PYTHON_BIN" -c "import $module" >/dev/null 2>&1; then
    printf 'Error: Python module "%s" is not available in %s.\n' "$module" "$PYTHON_BIN" >&2
    printf 'Please activate the "%s" environment (or set PYTHON_BIN=...).\n' "$env_hint" >&2
    printf 'Install guide: %s (see README.md for full setup).\n' "$req_file" >&2
    exit 2
  fi
}

check_backend_env() {
  if has_help_flag "$@"; then
    return 0
  fi
  local backend=""
  if backend="$(extract_backend "$@")"; then
    case "$backend" in
      mujoco)
        check_python_module "mujoco" "wheelleg_mujoco" "requirements/mujoco.txt"
        ;;
      isaacgym)
        check_python_module "isaacgym" "isaacgym" "requirements/isaacgym.txt"
        ;;
    esac
  fi
}

command="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi

case "$command" in
  help|-h|--help)
    usage
    ;;
  train)
    check_backend_env "$@"
    run_python -m wheelleg.workflows.train "$@"
    ;;
  eval|evaluate)
    check_backend_env "$@"
    run_python -m wheelleg.workflows.evaluate "$@"
    ;;
  check-backend)
    check_backend_env "$@"
    run_python -m wheelleg.workflows.check_backend "$@"
    ;;
  demo)
    has_help_flag "$@" || check_python_module "mujoco" "wheelleg_mujoco" "requirements/mujoco.txt"
    run_python -m wheelleg.backends.mujoco.viewer --viewer "$@"
    ;;
  sim)
    if ! has_help_flag "$@"; then
      if backend="$(extract_backend "$@")"; then
        check_backend_env "$@"
      else
        check_python_module "mujoco" "wheelleg_mujoco" "requirements/mujoco.txt"
      fi
    fi
    run_python -m wheelleg.workflows.simulate "$@"
    ;;
  mujoco-check)
    has_help_flag "$@" || check_python_module "mujoco" "wheelleg_mujoco" "requirements/mujoco.txt"
    run_python -m wheelleg.backends.mujoco.check_model "$@"
    ;;
  mujoco-eval)
    has_help_flag "$@" || check_python_module "mujoco" "wheelleg_mujoco" "requirements/mujoco.txt"
    run_python -m wheelleg.backends.mujoco.evaluate "$@"
    ;;
  check-model)
    run_python -m wheelleg.deployment.check_model "$@"
    ;;
  export-policy)
    run_python -m wheelleg.deployment.export_policy "$@"
    ;;
  export-c)
    run_python -m wheelleg.deployment.export_actor_c "$@"
    ;;
  test)
    run_python -m unittest discover -s tests -v "$@"
    ;;
  run)
    run_python "$@"
    ;;
  *)
    printf 'Unknown command: %s\nRun ./manage.sh --help to list available commands.\n' "$command" >&2
    exit 2
    ;;
esac
