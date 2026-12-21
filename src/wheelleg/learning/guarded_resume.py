"""Critic-only warmup with bitwise Actor/Encoder/std invariance verification."""
import json
import torch


def prepare(trainer, blocks: int = 5):
    """Run ``blocks`` critic-only rollout updates before enabling Actor/Encoder optimization."""
    env, alg, policy = trainer.env, trainer.algorithm, trainer.policy
    if env.curriculum is None or not policy.is_sequence:
        raise ValueError("Guarded resume requires a sequence policy with continuous curriculum")
    if blocks < 1:
        raise ValueError("Warmup blocks must be positive")
    alg.sequence_guard = True
    original = env.curriculum.checkpoint_metadata()
    trace = trainer.log_dir / "warmup.jsonl"

    def log(**row):
        with trace.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print("WARMUP", row, flush=True)

    def reset():
        env.curriculum.restore_checkpoint(original)
        for key in ("floor_counts", "startup_counts"):
            if hasattr(env.curriculum, key):
                with torch.inference_mode():
                    getattr(env.curriculum, key).zero_()
        obs, critic = env.reset()
        if env.episode_length_buf.any() or env.command_age_steps.any():
            raise RuntimeError("Environment reset did not zero step counters")
        return obs, critic

    policy.train()
    obs, critic = reset()
    steps = int(trainer.config["num_steps_per_env"])
    frozen = list(policy.actor.parameters()) + [policy.std] + list(policy.encoder.parameters())
    original_params = [p.detach().clone() for p in frozen]
    critic_before = [p.detach().clone() for p in policy.critic.parameters()]
    ref = obs.detach().clone()
    with torch.no_grad():
        baseline = policy.act_inference(ref).clone()
    for p in frozen:
        p.grad = None
        p.requires_grad_(False)
    alg.critic_only = True
    try:
        for block in range(blocks):
            failures = 0
            with torch.inference_mode():
                for _ in range(steps):
                    act = alg.act(obs, obs, critic)
                    obs, critic, reward, done, info = env.step(act)
                    if info["simulation_invalid"].any():
                        raise RuntimeError("Invalid physics during critic warmup")
                    failures += int(done.sum())
                    alg.process_env_step(reward, done, info, obs)
                alg.compute_returns(critic)
            value_loss, _, _, _ = alg.update()
            log(
                phase="critic",
                block=block + 1,
                resets=failures,
                value_loss=value_loss,
                kl=alg.last_policy_stats["final_full_policy_kl"],
            )
            if alg.last_policy_stats["final_full_policy_kl"] > 1e-7:
                raise RuntimeError("Unstable critic warmup")
    finally:
        alg.critic_only = False
        for p in frozen:
            p.requires_grad_(True)
    with torch.no_grad():
        checks = dict(
            actor_std_encoder_identical=all(torch.equal(p, b) for p, b in zip(frozen, original_params)),
            inference_identical=torch.equal(baseline, policy.act_inference(ref)),
            critic_changed=any(not torch.equal(p, b) for p, b in zip(policy.critic.parameters(), critic_before)),
            rollout_empty=alg.storage.step == 0,
        )
    if not all(checks.values()):
        raise RuntimeError(str(checks))
    reset()
    if env.curriculum.checkpoint_metadata() != original:
        raise RuntimeError("Curriculum state drifted during warmup reset")
    (trainer.log_dir / "critic_warmup_invariant.json").write_text(json.dumps(checks, indent=2))
    log(phase="verified", **checks)
