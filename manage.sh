#!/usr/bin/env bash
# Unified CLI entrypoint for WheelLeg RL (MuJoCo Warp CUDA & Isaac Gym CUDA).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

PYTHON_WAS_EXPLICIT="${PYTHON_BIN:-${PYTHON:-}}"
CONDA_ROOT="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
CONDA_ROOT="${CONDA_ROOT%/bin/conda}"
PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-$CONDA_ROOT/envs/wheelleg_mujoco_gpu/bin/python}}"

usage() {
  cat <<'HELP'
Usage: ./manage.sh <command> [args]

WheelLeg V3 Workflows (1 kHz real-robot aligned, dead-beat cruise, STM32H723 C99):
  drive             Interactive 3D native MuJoCo keyboard preview (default: exports/wheelleg_v3/policy.pt)
  train-v3          Train WheelLeg V3 policy (1 kHz inner loop, mirror symmetry, mixed curb/step terrain)
  distill-v3        Distill speed-gated dead-beat pitch stiffness into pure Actor MLP weights
  eval-v3           Run V3 real-robot acceptance benchmarks (Symmetry, Cruise, Dead-Beat, High-Leg Brake)
  export-v3         Export & verify STM32H723 FP32 C99 bundle (host C + ARM Cortex-M7 -Werror)

Quadruped / Robot Dog Workflows (12-DOF & generic N-DOF, MuJoCo Warp CUDA + C99):
  train-quadruped   Train 12-DOF quadruped (or custom N-DOF robot) with Sim2Real MIT-PD lag/DR & mirror symmetry
  drive-quadruped   Interactive 3D MuJoCo keyboard drive (or --check-only headless check) for quadrupeds
  export-quadruped  Export & verify heap-free FP32 C99 MCU bundle for any N-DOF quadruped checkpoint

GPU Workflows (position_velocity_v1):
  train             Train shared balance policy (--backend isaacgym|mujoco_warp)
  eval              Run continuous-standing acceptance (--backend isaacgym|mujoco_warp)
  check-backend     Verify timing, actuator caps, and reset isolation (--backend isaacgym|mujoco_warp)

MuJoCo Warp CUDA (Python 3.10+, wheelleg_mujoco_gpu env):
  demo              Retired CPU viewer (GPU headless evaluation: eval)
  sim               Run non-RL classical controllers (use --backend isaacgym)
  mujoco-check      Check CUDA clocks, native loops and reset isolation
  mujoco-eval       GPU continuous evaluation (same options as eval)

Deployment & Verification:
  check-model       Static CAD URDF / mesh / closed-chain pose check (no simulator needed)
  export-policy     Export deterministic TorchScript / ONNX actor
  export-c          Export portable heap-free float32 C actor (actor.c / actor.h)
  test              Run unit tests and architecture boundary checks

General:
  run <args>        Run any Python module (`-m ...`) or script with workspace env configured

Examples:
  ./manage.sh drive --mass-kg 1.45 --up-mm 10 --down-mm 20
  ./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt
  ./manage.sh export-v3 --checkpoint exports/wheelleg_v3/policy.pt
  ./manage.sh sim --backend isaacgym --controller lqr --num-envs 16 --seconds 10
  ./manage.sh train --backend isaacgym --num-envs 512 --iterations 200
  ./manage.sh train --backend mujoco_warp --experiment balance_rainforce --num-envs 128
  ./manage.sh eval --backend mujoco --checkpoint <path> --heights 0.09 --seeds 42 --report logs/eval.json
  ./manage.sh check-backend --backend mujoco --report logs/check_mujoco.json
  ./manage.sh export-policy --checkpoint <path> --output exports/my_policy --require-onnx
  ./manage.sh test

Tip: Activate the matching conda environment first (`isaacgym` or `wheelleg_mujoco_gpu`),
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
  export PYTHONNOUSERSITE=1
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
      mujoco|mujoco_warp)
        if [[ -z "$PYTHON_WAS_EXPLICIT" ]]; then
          PYTHON_BIN="$CONDA_ROOT/envs/wheelleg_mujoco_gpu/bin/python"
        fi
        check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
        ;;

      isaacgym)
        export PYTHONUTF8=1
        if [[ -z "$PYTHON_WAS_EXPLICIT" ]]; then
          PYTHON_BIN="$CONDA_ROOT/envs/isaacgym/bin/python"
        fi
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
  drive)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.v3.drive "$@"
    ;;
  train-v3)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.v3.train "$@"
    ;;
  distill-v3)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.v3.distill "$@"
    ;;
  eval-v3)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.v3.evaluate "$@"
    ;;
  export-v3)
    run_python -m wheelleg.workflows.v3.export_h7 "$@"
    ;;
  train-quadruped)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.quadruped.train "$@"
    ;;
  drive-quadruped)
    has_help_flag "$@" || check_python_module "mujoco" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.quadruped.drive "$@"
    ;;
  export-quadruped)
    run_python -m wheelleg.workflows.quadruped.export_c "$@"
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
    printf 'The CPU viewer was removed. Use ./manage.sh eval --backend mujoco_warp for GPU evaluation.\n' >&2
    exit 2
    ;;
  sim)
    if ! has_help_flag "$@"; then
      if backend="$(extract_backend "$@")"; then
        check_backend_env "$@"
      else
        check_backend_env --backend isaacgym "$@"
      fi
    fi
    run_python -m wheelleg.workflows.simulate "$@"
    ;;
  mujoco-check)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.check_backend --backend mujoco_warp "$@"
    ;;
  mujoco-eval)
    has_help_flag "$@" || check_python_module "mujoco_warp" "wheelleg_mujoco_gpu" "requirements/mujoco.txt"
    run_python -m wheelleg.workflows.evaluate --backend mujoco_warp "$@"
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
