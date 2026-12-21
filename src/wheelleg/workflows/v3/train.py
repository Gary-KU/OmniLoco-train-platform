"""WheelLeg V3 PPO training workflow (1 kHz inner loop, mirror symmetry, mixed curb/step terrain).

Usage:
    ./manage.sh train-v3 --checkpoint exports/wheelleg_v3/policy.pt --iterations 150
    ./manage.sh train-v3 --iterations 1000 --lr 3e-4   # fresh training from scratch
"""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import torch

from wheelleg import REPO_ROOT
from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg
from wheelleg.core.control.leg_control import hip_targets
from wheelleg.core.control.rainforce import action_contract
from wheelleg.core.model.geometry import asset_fingerprint
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.observations.sensors import encoder_leg_state
from wheelleg.core.observations.spatial import projected_gravity
from wheelleg.learning.guarded_resume import prepare as guarded_prepare
from wheelleg.learning.mirror_symmetry import (
    DEFAULT_MIRROR_CFG,
    reflect_action,
    reflect_latent,
    reflect_obs,
)
from wheelleg.learning.policy import make_policy
from wheelleg.learning.ppo_trainer import PPOTrainer

DEFAULT_RECIPE = REPO_ROOT / "configs/experiments/wheelleg_v3.json"


def load_v3_recipe(recipe_path: Path = DEFAULT_RECIPE, overrides: dict | None = None):
    raw = json.loads(Path(recipe_path).read_text())
    env_cfg = deepcopy(raw["env"])
    train_cfg = deepcopy(raw["train"])
    if overrides:
        if overrides.get("robot") is not None:
            env_cfg["robot"] = str(overrides["robot"])
        if overrides.get("num_envs") is not None:
            env_cfg["env"]["num_envs"] = int(overrides["num_envs"])
        if overrides.get("seed") is not None:
            env_cfg["seed"] = int(overrides["seed"])
        if overrides.get("leg_kp") is not None:
            env_cfg["control"]["leg_kp"] = float(overrides["leg_kp"])
        if overrides.get("leg_kd") is not None:
            env_cfg["control"]["leg_kd"] = float(overrides["leg_kd"])
            env_cfg["control"]["leg_differential_kd"] = float(overrides["leg_kd"])
        if overrides.get("f_support") is not None:
            env_cfg["control"]["leg_feedforward_force"] = float(overrides["f_support"])
        if overrides.get("hip_scale") is not None:
            env_cfg["control"]["hip_target_scale"] = float(overrides["hip_scale"])
            env_cfg["rainforce"]["hip_position_scale_rad"] = float(overrides["hip_scale"])
        if overrides.get("wheel_kv") is not None:
            env_cfg["rainforce"]["wheel_velocity_kd_nm_s_rad"] = float(overrides["wheel_kv"])
        if overrides.get("tau_cap") is not None:
            env_cfg["rainforce"]["wheel_budget_end_nm"] = float(overrides["tau_cap"])
            env_cfg["damping_experiment"]["wheel_reference_nm"] = float(overrides["tau_cap"])
        if overrides.get("lr") is not None:
            lr = float(overrides["lr"])
            train_cfg["algorithm"]["learning_rate"] = lr
            train_cfg["algorithm"]["max_learning_rate"] = lr
            train_cfg["algorithm"]["extra_learning_rate"] = lr
        if overrides.get("rollout_steps") is not None:
            train_cfg["num_steps_per_env"] = int(overrides["rollout_steps"])
        if overrides.get("save_interval") is not None:
            train_cfg["save_interval"] = int(overrides["save_interval"])
    return env_cfg, train_cfg


def probe_open_loop_symmetry(policy, spec, hip_scale: float = 0.35, device: str = "cuda:0", leg_lengths=None):
    """Measure max open-loop static L/R leg length & angle asymmetry across pitch in [-2, +3.5] deg."""
    if leg_lengths is None:
        lo, hi = spec.leg_length_range_m
        leg_lengths = (lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo), hi) if abs(lo - 0.08) > 1e-4 else (0.090, 0.100, 0.105)
    max_dl_mm = 0.0
    max_da_deg = 0.0
    with torch.no_grad():
        for leg_m in leg_lengths:
            ik_q = hip_targets(torch.tensor([leg_m], device=device), robot=spec)
            for p_deg in (-2.0, 0.0, 1.6, 2.0, 3.5):
                f = torch.zeros(1, 25, device=device)
                f[:, 3:6] = projected_gravity(
                    torch.tensor([math.radians(p_deg)], device=device),
                    torch.zeros(1, device=device),
                )
                f[:, 8] = leg_m * 5.0
                mu = policy.act_inference(f.repeat(1, 5))
                q_tgt = ik_q + hip_scale * mu[:, :4].clamp(-1.0, 1.0)
                legs = encoder_leg_state(q_tgt, torch.zeros_like(q_tgt), robot=spec)
                max_dl_mm = max(max_dl_mm, float((legs[0, 0, 1] - legs[0, 1, 1]).abs() * 1000.0))
                max_da_deg = max(max_da_deg, float(math.degrees((legs[0, 0, 0] - legs[0, 1, 0]).abs())))
    return max_dl_mm, max_da_deg


def distill_symmetric_init(trainer, env, spec, device: str = "cuda:0", *, hip_scale: float = 0.35, leg_range=(0.085, 0.105)):
    """Project inherited weights onto exact L/R mirror symmetry before Critic warmup."""
    ref = deepcopy(trainer.policy).eval()
    leg_lo, leg_hi = float(leg_range[0]), float(leg_range[1])
    probe_legs = (leg_lo + 0.25 * (leg_hi - leg_lo), leg_lo + 0.75 * (leg_hi - leg_lo), leg_hi)

    def sym_teacher(obs_b):
        obs_m = reflect_obs(obs_b)
        lat1 = ref.encode(obs_b)
        lat2 = reflect_latent(ref.encode(obs_m))
        lat_sym = 0.5 * (lat1 + lat2)
        mu1 = ref.actor(ref.actor_input(obs_b, lat1))
        mu2 = reflect_action(ref.actor(ref.actor_input(obs_m, lat2)))
        return lat_sym, 0.5 * (mu1 + mu2)

    dl0, da0 = probe_open_loop_symmetry(trainer.policy, spec, hip_scale=hip_scale, device=device, leg_lengths=probe_legs)
    print(f"[SymDistill] Before: max_dL={dl0:.3f} mm, max_dAng={da0:.3f} deg", flush=True)

    collected = []
    obs, _ = env.reset()
    with torch.no_grad():
        for _ in range(28):
            collected.append(obs.clone())
            _, mu_s = sym_teacher(obs)
            obs, _, _, _, _ = env.step(mu_s)

        n_syn = 1024
        g = torch.Generator(device=device).manual_seed(3755)
        f_syn = torch.zeros(n_syn, 25, device=device)
        p_syn = (torch.rand(n_syn, device=device, generator=g) - 0.5) * 0.30
        r_syn = (torch.rand(n_syn, device=device, generator=g) - 0.5) * 0.16
        f_syn[:, 0:3] = (torch.randn(n_syn, 3, device=device, generator=g) * 0.35) * 0.25
        f_syn[:, 3:6] = projected_gravity(p_syn, r_syn)
        f_syn[:, 6] = ((torch.rand(n_syn, device=device, generator=g) - 0.5) * 1.40) * 2.0
        f_syn[:, 7] = ((torch.rand(n_syn, device=device, generator=g) - 0.5) * 2.40) * 0.25
        f_syn[:, 8] = (leg_lo + torch.rand(n_syn, device=device, generator=g) * (leg_hi - leg_lo)) * 5.0
        half = n_syn // 2
        f_syn[:half, 0] = 0.0
        f_syn[:half, 2] = 0.0
        f_syn[:half, 3:6] = projected_gravity(p_syn[:half], torch.zeros_like(p_syn[:half]))
        f_syn[:half, 7] = 0.0
        collected.append(f_syn.repeat(1, 5))

        raw_bank = torch.cat(collected, dim=0)
        full_bank = torch.cat([raw_bank, reflect_obs(raw_bank)], dim=0)
        tgt_lat, tgt_mu = sym_teacher(full_bank)

    opt = torch.optim.Adam(
        list(trainer.policy.encoder.parameters()) + list(trainer.policy.actor.parameters()),
        lr=6e-4,
    )
    bs, n_tot = 1024, full_bank.shape[0]
    for _ in range(320):
        idx = torch.randint(0, n_tot, (bs,), device=device)
        ob, ob_m = full_bank[idx], reflect_obs(full_bank[idx])
        lat, lat_m = trainer.policy.encode(ob), trainer.policy.encode(ob_m)
        loss_enc = (lat - tgt_lat[idx]).square().mean() + 2.0 * (lat_m - reflect_latent(lat)).square().mean()
        mu = trainer.policy.actor(trainer.policy.actor_input(ob, lat.detach()))
        mu_m = trainer.policy.actor(trainer.policy.actor_input(ob_m, lat_m.detach()))
        loss_act = (mu - tgt_mu[idx]).square().mean() + 4.0 * (mu_m - reflect_action(mu)).square().mean()
        opt.zero_grad()
        (loss_enc + loss_act).backward()
        opt.step()

    trainer.algorithm.optimizer.state.clear()
    if trainer.algorithm.extra_optimizer is not None:
        trainer.algorithm.extra_optimizer.state.clear()

    dl1, da1 = probe_open_loop_symmetry(trainer.policy, spec, hip_scale=hip_scale, device=device, leg_lengths=probe_legs)
    print(f"[SymDistill] After: max_dL={dl1:.4f} mm, max_dAng={da1:.4f} deg", flush=True)
    return full_bank


def wrap_symmetric_save(trainer, spec, base_bank, policy_cfg, device: str = "cuda:0", *, hip_scale: float = 0.35, leg_range=(0.085, 0.105)):
    """Project each saved checkpoint copy onto exact L/R mirror symmetry without perturbing live PPO."""
    orig_save = trainer.save
    leg_lo, leg_hi = float(leg_range[0]), float(leg_range[1])
    probe_legs = (leg_lo + 0.25 * (leg_hi - leg_lo), leg_lo + 0.75 * (leg_hi - leg_lo), leg_hi)
    ref = make_policy(125, 6, device, policy_cfg, num_critic_obs=58).eval()
    sym_pol = make_policy(125, 6, device, policy_cfg, num_critic_obs=58).train()

    def sym_save(checkpoint, infos=None):
        orig_sd = {k: v.detach().clone() for k, v in trainer.policy.state_dict().items()}
        ref.load_state_dict(orig_sd, strict=True)
        ref.eval()

        with torch.no_grad():
            live_obs = trainer.algorithm.storage.observations.flatten(0, 1)
            bank = (
                torch.cat([base_bank, live_obs, reflect_obs(live_obs)], dim=0)
                if live_obs.abs().max().item() > 0
                else base_bank
            )
            obs_m = reflect_obs(bank)
            lat1 = ref.encode(bank)
            lat2 = reflect_latent(ref.encode(obs_m))
            t_lat = 0.5 * (lat1 + lat2)
            mu1 = ref.actor(ref.actor_input(bank, lat1))
            mu2 = reflect_action(ref.actor(ref.actor_input(obs_m, lat2)))
            t_mu = 0.5 * (mu1 + mu2)

        sym_pol.load_state_dict(orig_sd, strict=True)
        sym_pol.train()
        opt = torch.optim.Adam(
            list(sym_pol.encoder.parameters()) + list(sym_pol.actor.parameters()),
            lr=5e-4,
        )
        n_tot = bank.shape[0]
        for _ in range(240):
            idx = torch.randint(0, n_tot, (1024,), device=device)
            ob, ob_m = bank[idx], reflect_obs(bank[idx])
            lat, lat_m = sym_pol.encode(ob), sym_pol.encode(ob_m)
            l_e = (lat - t_lat[idx]).square().mean() + 2.5 * (lat_m - reflect_latent(lat)).square().mean()
            mu = sym_pol.actor(sym_pol.actor_input(ob, lat.detach()))
            mu_m = sym_pol.actor(sym_pol.actor_input(ob_m, lat_m.detach()))
            l_a = (mu - t_mu[idx]).square().mean() + 5.0 * (mu_m - reflect_action(mu)).square().mean()
            opt.zero_grad()
            (l_e + l_a).backward()
            opt.step()

        dl_s, da_s = probe_open_loop_symmetry(sym_pol.eval(), spec, hip_scale=hip_scale, device=device, leg_lengths=probe_legs)
        print(f"[SymSave] {Path(checkpoint).name}: max_dL={dl_s:.4f} mm, max_dAng={da_s:.4f} deg", flush=True)
        trainer.policy.load_state_dict(sym_pol.state_dict(), strict=True)
        try:
            orig_save(checkpoint, infos=infos)
        finally:
            trainer.policy.load_state_dict(orig_sd, strict=True)

    trainer.save = sym_save


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train WheelLeg V3 (1 kHz inner loop, mirror symmetry, mixed terrain).")
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--robot", type=str, default=None, help="Optional robot name (configs/<name>/robot.json) or JSON path.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional warm-start checkpoint (.pt).")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leg-kp", type=float, default=None)
    ap.add_argument("--leg-kd", type=float, default=None)
    ap.add_argument("--f-support", type=float, default=None)
    ap.add_argument("--wheel-kv", type=float, default=None)
    ap.add_argument("--tau-cap", type=float, default=None)
    ap.add_argument("--hip-scale", type=float, default=None)
    ap.add_argument("--warmup-blocks", type=int, default=5)
    ap.add_argument("--log-root", type=Path, default=REPO_ROOT / "logs/wheelleg_v3")
    args = ap.parse_args(argv)

    env_cfg, train_cfg = load_v3_recipe(args.recipe, vars(args))
    fingerprint = asset_fingerprint(env_cfg["robot"])
    contract = action_contract(env_cfg["rainforce"], environment_config=env_cfg)
    spec = resolve_robot_spec(env_cfg["robot"])

    log_dir = args.log_root / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_wheelleg_v3")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "resolved_config.json").write_text(
        json.dumps(dict(env=env_cfg, train=train_cfg, args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}), indent=2) + "\n"
    )

    env = MujocoWarpWheelLeg(
        env_cfg,
        num_envs=env_cfg["env"]["num_envs"],
        seed=args.seed,
        episode_seconds=float(env_cfg["env"]["episode_length_s"]),
        device="cuda:0",
        training="stand",
    )
    env.asset_fingerprint = fingerprint

    ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None
    provenance = dict(
        experiment="wheelleg_v3",
        backend="mujoco_warp",
        seed=args.seed,
        source_checkpoint=str(args.checkpoint) if args.checkpoint else None,
        source_checkpoint_sha256=ckpt_sha,
        hardware_verified=False,
        simulation_only=True,
    )

    def metadata():
        return dict(
            simulator="mujoco_warp",
            experiment_name="wheelleg_v3",
            legged_gym_env_config=env_cfg,
            policy_action_contract=contract,
            balance_provenance=provenance,
        )

    trainer = PPOTrainer(env, log_dir, train_cfg, environment_config=env_cfg, checkpoint_metadata=metadata)
    trainer.algorithm.sequence_guard = True
    trainer.algorithm.mirror_enabled = True
    trainer.algorithm.mirror_config = dict(DEFAULT_MIRROR_CFG)

    hip_scale = float(env_cfg["rainforce"]["hip_position_scale_rad"])
    leg_range = tuple(float(x) for x in env_cfg["commands"].get("leg_length_range", spec.leg_length_range_m))
    probe_legs = (leg_range[0] + 0.25 * (leg_range[1] - leg_range[0]), leg_range[0] + 0.75 * (leg_range[1] - leg_range[0]), leg_range[1])

    if args.checkpoint is not None:
        source = torch.load(args.checkpoint, map_location="cuda:0", weights_only=False)
        trainer.policy.load_state_dict(source["model_state_dict"], strict=True)
        with torch.no_grad():
            lo_std = trainer.policy.std.new_tensor([0.025, 0.025, 0.025, 0.025, 0.065, 0.065])
            hi_std = trainer.policy.std.new_tensor([0.045, 0.045, 0.045, 0.045, 0.110, 0.110])
            trainer.policy.std.copy_(trainer.policy.std.clamp(lo_std, hi_std))
        if hasattr(env, "curriculum") and env.curriculum is not None:
            env.curriculum.level = len(env.curriculum.limits) - 1
        trainer.iteration = int(source.get("iter", 0))
        trainer.total_steps = int(source.get("total_steps", 0))
        base_bank = distill_symmetric_init(trainer, env, spec, hip_scale=hip_scale, leg_range=leg_range)
        wrap_symmetric_save(trainer, spec, base_bank, train_cfg["policy"], hip_scale=hip_scale, leg_range=leg_range)

    trainer.save(log_dir / f"model_{trainer.iteration}.pt")
    try:
        if args.checkpoint is not None and args.warmup_blocks > 0:
            guarded_prepare(trainer, args.warmup_blocks)
        trainer.learn(args.iterations, init_at_random_ep_len=False)
        dl_end, da_end = probe_open_loop_symmetry(trainer.policy, spec, hip_scale=hip_scale, leg_lengths=probe_legs)
        print(f"WHEELLEG_V3_DONE final_iter={trainer.iteration} max_dL={dl_end:.4f} mm max_dAng={da_end:.4f} deg log={log_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
