"""Train an N-DOF quadruped locomotion policy on MuJoCo Warp CUDA with Sim2Real DR and mirror symmetry.

Usage:
    ./manage.sh train-quadruped --num-envs 512 --iterations 400
    ./manage.sh train-quadruped --robot configs/my_dog/robot.json --iterations 1000
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import torch

from omniloco import REPO_ROOT
from omniloco.backends.mujoco.quadruped_env import QuadrupedWarpEnv
from omniloco.learning.generic_mirror import GenericJointMirror
from omniloco.learning.ppo_trainer import PPOTrainer

DEFAULT_RECIPE = REPO_ROOT / "configs/experiments/quadruped_12dof.json"


def load_quadruped_recipe(recipe_path: Path = DEFAULT_RECIPE, overrides: dict | None = None):
    raw = json.loads(Path(recipe_path).read_text())
    env_cfg = deepcopy(raw["env"])
    train_cfg = deepcopy(raw["train"])
    if overrides:
        if overrides.get("robot") is not None:
            env_cfg["robot"] = str(overrides["robot"])
        if overrides.get("num_envs") is not None:
            env_cfg["num_envs"] = int(overrides["num_envs"])
        if overrides.get("seed") is not None:
            env_cfg["seed"] = int(overrides["seed"])
        if overrides.get("lr") is not None:
            lr = float(overrides["lr"])
            train_cfg["algorithm"]["learning_rate"] = lr
            train_cfg["algorithm"]["max_learning_rate"] = lr
        if overrides.get("save_interval") is not None:
            train_cfg["save_interval"] = int(overrides["save_interval"])
        if overrides.get("mirror_weight") is not None:
            train_cfg["mirror_weight"] = float(overrides["mirror_weight"])
    return env_cfg, train_cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a 12-DOF quadruped locomotion policy on MuJoCo Warp CUDA.")
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--robot", type=str, default=None, help="Optional robot name (configs/<name>/robot.json) or JSON path.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional warm-start checkpoint (.pt).")
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--mirror-weight", type=float, default=None)
    ap.add_argument("--save-interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-root", type=Path, default=REPO_ROOT / "logs/quadruped")
    args = ap.parse_args(argv)

    env_cfg, train_cfg = load_quadruped_recipe(args.recipe, vars(args))
    env = QuadrupedWarpEnv(env_cfg, num_envs=env_cfg["num_envs"], seed=env_cfg["seed"], device="cuda:0", training=True)

    log_dir = args.log_root / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{env.robot.name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "resolved_config.json").write_text(json.dumps({"env": env_cfg, "train": train_cfg}, indent=2) + "\n")

    def metadata():
        return {
            "simulator": "mujoco_warp",
            "morphology": env.robot.morphology,
            "robot_name": env.robot.name,
            "num_obs": env.num_obs,
            "num_privileged_obs": env.num_privileged_obs,
            "num_actions": env.num_actions,
            "simulation_only": True,
            "hardware_verified": False,
        }

    trainer = PPOTrainer(env, log_dir, train_cfg, environment_config=env_cfg, checkpoint_metadata=metadata)
    mirror_w = float(train_cfg.get("mirror_weight", 0.5))
    if mirror_w > 0.0:
        mirror = GenericJointMirror(
            env.robot.mirror_joint_perm,
            env.robot.mirror_joint_sign,
            history_frames=env.history_frames,
            weight=mirror_w,
            device=env.device,
        )
        trainer.algorithm.generic_mirror_loss_fn = mirror.loss

    if args.checkpoint is not None:
        trainer.load(args.checkpoint, load_optimizer=False)

    try:
        trainer.learn(args.iterations, init_at_random_ep_len=True)
        final_ckpt = log_dir / f"model_{trainer.iteration}.pt"
        trainer.save(final_ckpt)
        print(f"QUADRUPED_TRAIN_DONE iter={trainer.iteration} ckpt={final_ckpt}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
