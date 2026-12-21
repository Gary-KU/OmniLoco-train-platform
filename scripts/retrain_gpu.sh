#!/usr/bin/env bash
# Fresh training only. Reuse no previous Actor, Critic, optimizer or run logs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

expect_value=0
for arg in "$@"; do
  if ((expect_value)); then
    if [[ ! "$arg" =~ ^[0-9]+$ ]]; then
      printf 'Training budget options require an integer value.\n' >&2
      exit 2
    fi
    expect_value=0
    continue
  fi
  case "$arg" in
    --checkpoint|--checkpoint=*|--actor-only)
      printf 'This launcher starts from scratch; checkpoint transfer is disabled.\n' >&2
      exit 2
      ;;
    --iterations|--rollout-steps|--num-envs|--seed)
      expect_value=1
      ;;
    --iterations=*|--rollout-steps=*|--num-envs=*|--seed=*)
      if [[ ! "${arg#*=}" =~ ^[0-9]+$ ]]; then
        printf 'Training budget options require an integer value.\n' >&2
        exit 2
      fi
      ;;
    *)
      printf 'Only iterations, rollout-steps, num-envs and seed may override this launcher. Edit the recipe to change the checked controller or model.\n' >&2
      exit 2
      ;;
  esac
done
if ((expect_value)); then
  printf 'Missing integer value for a training budget option.\n' >&2
  exit 2
fi

if ! recovery="$(timeout 10s nvidia-smi --id=0 --query-gpu=gpu_recovery_action --format=csv,noheader,nounits)"; then
  printf 'Could not query NVIDIA GPU recovery state; training has not started.\n' >&2
  exit 3
fi
case "$recovery" in
  None|N/A) ;;
  *)
    printf 'NVIDIA GPU recovery action: %s. Restore the GPU before training; no new run was created.\n' "$recovery" >&2
    exit 3
    ;;
esac

if command -v systemd-inhibit >/dev/null 2>&1 && [[ "${WHEELLEG_SLEEP_INHIBITED:-0}" != 1 ]]; then
  exec systemd-inhibit --what=sleep --mode=block --who=WheelLeg \
    --why='MuJoCo Warp CUDA validation and training' \
    env WHEELLEG_SLEEP_INHIBITED=1 "$ROOT/scripts/retrain_gpu.sh" "$@"
fi

# A short CUDA integration check is required after source changes. This verifies
# the selected recipe and measurement clocks, not locomotion/parking quality.
./manage.sh check-backend --backend mujoco_warp --device cuda:0 \
  --experiment fudan_reference_100hz \
  --report "$ROOT/logs/fudan_reference_100hz/preflight_gpu.json"

command=(./manage.sh train --backend mujoco_warp --device cuda:0
  --experiment fudan_reference_100hz
  --log-root "$ROOT/logs/fudan_reference_100hz")
exec "${command[@]}" "$@"
