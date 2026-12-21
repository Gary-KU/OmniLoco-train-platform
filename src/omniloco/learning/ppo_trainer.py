"""共用训练循环：收集 rollout → 估计回报 → PPO 更新 → 指标与检查点。"""

from copy import deepcopy
from pathlib import Path
import json
import time

import torch

from .policy import make_policy
from omniloco.learning.helpers import viewer_is_closed
from omniloco.learning.checkpoints import validate_model_fingerprint

from rsl_rl.algorithms import PPO


class RolloutStatistics:
    """Accumulate diagnostics on the training device; transfer once per rollout.

    These tensors never enter PPO losses or environment state. Float64 retains
    the previous Python accumulator precision, including weighted episode means.
    """

    def __init__(self, device, dt):
        self.values = torch.zeros(6, device=device, dtype=torch.float64)
        self.dt = dt

    def update(self, rewards, dones, infos):
        count = dones.count_nonzero()
        self.values[0].add_(rewards.mean())
        self.values[1].add_(count)
        episode = infos.get("episode", {})
        if "length" in episode and "reward" in episode:
            self.values[2].add_(count)
            # Match helpers.scalar: tensor diagnostics are float32 max-reduced.
            for index, key, factor in ((3, "length", self.dt), (4, "reward", 1.0)):
                value = episode[key]
                if isinstance(value, torch.Tensor):
                    value = value.detach().float().amax().to(torch.float64)
                else:
                    value = torch.as_tensor(value, device=self.values.device, dtype=torch.float64)
                self.values[index].add_(value * factor * count)
        timeout = infos.get("time_outs")
        if timeout is not None:
            self.values[5].add_(timeout.sum())

    def result(self):
        reward, resets, completed, duration, returns, timeouts = self.values.cpu().tolist()
        return reward, int(resets), int(completed), duration, returns, int(timeouts)


class PPOTrainer:
    """执行 PPO 训练循环，维护优化器、日志和检查点。"""

    def __init__(
        self,
        env,
        log_dir,
        config,
        environment_config=None,
        checkpoint_metadata=None,
        metrics_collector=None,
    ):
        """Train a five-value vector environment with caller-owned configuration.

        An optional metrics collector implements reset(), update(obs, rewards,
        dones, infos), and compute(num_steps). Environments can supply it through
        create_training_metrics(); checkpoint/console hooks are optional.
        """
        self.env = env
        self.device = env.device
        self.config = deepcopy(config)
        self.environment_config = environment_config or {}
        self.log_dir = Path(log_dir) if log_dir is not None else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_metadata = checkpoint_metadata
        factory = getattr(env, "create_training_metrics", None)
        self.metrics_collector = metrics_collector
        if self.metrics_collector is None and factory is not None:
            self.metrics_collector = factory()
        self.iteration = 0
        self.total_steps = 0
        self.total_time = 0.0
        critic_size = getattr(env, "num_privileged_obs", None) or env.num_obs
        if self.config["policy"].get("policy_class") == "spatial_sequence_v1":
            self.config["policy"]["num_critic_obs"] = critic_size
        self.policy = make_policy(
            env.num_obs, env.num_actions, self.device, self.config["policy"],
            num_critic_obs=critic_size,
        )
        self.algorithm = PPO(
            self.policy, device=self.device, **self.config["algorithm"]
        )
        # The environment supplies the complete feed-forward observation vector.
        self.algorithm.init_storage(
            env.num_envs,
            self.config["num_steps_per_env"],
            [env.num_obs],
            [critic_size],
            [env.num_obs],
            [env.num_actions],
        )
        self.writer = None

    def load(self, checkpoint, load_optimizer=True):
        """先校验模型身份，再恢复网络和训练状态；优化器恢复可单独关闭。"""
        state = torch.load(str(checkpoint), map_location=self.device)
        validate_model_fingerprint(state, getattr(self.env, "asset_fingerprint", None))
        self.policy.load_state_dict(state["model_state_dict"], strict=True)
        if load_optimizer and "optimizer_state_dict" in state:
            self.algorithm.optimizer.load_state_dict(state["optimizer_state_dict"])
            self.algorithm.learning_rate = min(
                self.algorithm.optimizer.param_groups[0]["lr"],
                self.algorithm.max_learning_rate,
            )
            self.algorithm.set_learning_rate(self.algorithm.learning_rate)
            if self.algorithm.max_actor_kl is not None and self.algorithm.critic_learning_rate is None:
                # A rejected Actor step can leave the critic at its previous rate.
                self.algorithm.optimizer.param_groups[1]["lr"] = state["optimizer_state_dict"]["param_groups"][1]["lr"]
            if self.algorithm.extra_optimizer is not None:
                if "encoder_optimizer_state_dict" not in state:
                    raise ValueError("Sequence resume requires its encoder optimizer state")
                self.algorithm.extra_optimizer.load_state_dict(state["encoder_optimizer_state_dict"])
        self.iteration = int(state.get("iter", 0))
        self.total_steps = int(state.get("total_steps", 0))
        # Warm-start tools record provenance beside the four training settings.
        # Keep those extra fields even when the caller uses nested task configs.
        for name, value in state.get("training_config", {}).items():
            if name not in self.config:
                self.config[name] = deepcopy(value)
        restore = getattr(
            getattr(self, "metrics_collector", None), "restore_checkpoint", None
        )
        if restore is not None:
            restore(state)
        print("Resumed checkpoint at completed iteration {}".format(self.iteration))
        return state.get("infos")

    def save(self, checkpoint, infos=None):
        """先写临时文件再替换，避免中断留下半个检查点。"""
        checkpoint = Path(checkpoint)
        temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        state = {
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.algorithm.optimizer.state_dict(),
            "iter": self.iteration,
            "total_steps": self.total_steps,
            "training_config": self.config,
            "environment_config": self.environment_config,
            "infos": infos,
            "asset_fingerprint": getattr(self.env, "asset_fingerprint", None),
        }
        if self.algorithm.extra_optimizer is not None:
            state["encoder_optimizer_state_dict"] = self.algorithm.extra_optimizer.state_dict()
        task_metadata = getattr(
            getattr(self, "metrics_collector", None), "checkpoint_metadata", None
        )
        if task_metadata is not None:
            state.update(task_metadata())
        metadata = getattr(self, "checkpoint_metadata", None)
        if metadata is not None:
            state.update(metadata())
        torch.save(state, str(temporary))
        temporary.replace(checkpoint)

    def learn(self, num_iterations, init_at_random_ep_len=False, reset_env=True):
        """num_iterations 是本次新增迭代数；一轮先采样固定步数，再更新网络。"""
        if self.log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.log_dir), flush_secs=10)
            config = {
                "training": self.config,
                "environment": self.environment_config,
            }
            task_metadata = getattr(
                self.metrics_collector, "configuration_metadata", None
            )
            if task_metadata is not None:
                config.update(task_metadata())
            if self.checkpoint_metadata is not None:
                config.update(self.checkpoint_metadata())
            (self.log_dir / "config.json").write_text(
                json.dumps(config, indent=2) + "\n"
            )
        observations, critic_observations = self.env.reset() if reset_env else self.env.get_observations()
        if critic_observations is None:
            critic_observations = observations
        if init_at_random_ep_len:
            self.env.episode_length_buf.copy_(
                torch.randint_like(
                    self.env.episode_length_buf, high=int(self.env.max_episode_length)
                )
            )
        self.policy.train()
        iteration_metrics = []
        uses_cuda = str(self.device).startswith("cuda")
        if uses_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            for _ in range(num_iterations):
                started = time.perf_counter()
                statistics = RolloutStatistics(self.device, getattr(self.env, "dt", 1.0))
                if self.metrics_collector is not None:
                    self.metrics_collector.reset()
                # 采样阶段不反向传播；PPO 保存本轮轨迹，统一在后面更新。
                with torch.inference_mode():
                    protection = getattr(self.algorithm, 'teacher_protection', None)
                    for tick in range(self.config["num_steps_per_env"]):
                        if protection is not None:
                            protection.labels[tick].copy_(protection.classify(
                                self.env.scenario_coverage, self.env.targets))
                        if viewer_is_closed(self.env):
                            if self.log_dir is not None:
                                self.save(
                                    self.log_dir / "model_{}.pt".format(self.iteration)
                                )
                                print(
                                    "Viewer closed; saved the latest completed policy update."
                                )
                            return
                        # PPO clones observations before env.step mutates its buffers.
                        actions = self.algorithm.act(
                            observations, observations, critic_observations
                        )
                        observations, critic_observations, rewards, dones, infos = self.env.step(actions)
                        if critic_observations is None:
                            critic_observations = observations
                        if self.metrics_collector is not None:
                            self.metrics_collector.update(
                                observations, rewards, dones, infos
                            )
                        # Preserve immediate failure detection with one host read,
                        # rather than one synchronization per checked tensor.
                        if not (
                            torch.isfinite(observations).all()
                            & torch.isfinite(critic_observations).all()
                            & torch.isfinite(rewards).all()
                        ):
                            raise RuntimeError(
                                "Non-finite observation/reward during PPO rollout"
                            )
                        self.algorithm.process_env_step(
                            rewards, dones, infos, observations
                        )
                        statistics.update(rewards, dones, infos)
                    self.algorithm.compute_returns(critic_observations)
                # 采样结束后统一反向传播；这一段才更新策略和价值网络。
                if protection is not None:
                    protection.prepare(self.algorithm.storage.observations)
                value_loss, policy_loss, kl, extra_loss = self.algorithm.update()
                if not torch.stack([
                    torch.isfinite(parameter).all()
                    for parameter in self.policy.parameters()
                ]).all():
                    raise RuntimeError("Non-finite policy parameter after PPO update")
                (reward_sum, resets, completed_episodes, completed_duration,
                 completed_return, timeouts) = statistics.result()
                self.iteration += 1
                self.total_steps += self.env.num_envs * self.config["num_steps_per_env"]
                elapsed = time.perf_counter() - started
                self.total_time += elapsed
                mean_reward = reward_sum / self.config["num_steps_per_env"]
                metrics = {
                    "Train/mean_step_reward": mean_reward,
                    "Train/resets_per_rollout": resets,
                    "Episode/timeouts": timeouts,
                    "Loss/value": value_loss,
                    "Loss/surrogate": policy_loss,
                    "Loss/velocity_estimator": extra_loss,
                    "Policy/kl": kl,
                    "Policy/learning_rate": self.algorithm.learning_rate,
                    "Perf/environment_steps_per_second": self.env.num_envs
                    * self.config["num_steps_per_env"]
                    / max(elapsed, 1.0e-9),
                }
                if protection is not None:
                    metrics.update({'Teacher/' + k: v for k, v in protection.summary().items()})
                for name, value in getattr(self.algorithm, "last_gradient_stats", {}).items():
                    metrics["Gradient/" + name] = value
                for name, value in (getattr(self.algorithm, 'last_policy_stats', None) or {}).items():
                    metrics['Policy/' + name] = value
                guard_stats = getattr(self.algorithm, "last_update_guard_stats", None)
                if guard_stats is not None:
                    # Keep default metrics unchanged and TensorBoard values scalar.
                    for name, value in guard_stats.items():
                        if isinstance(value, (int, float)):
                            metrics["ActorGuard/" + name] = int(value) if isinstance(value, bool) else value
                    reason = guard_stats.get("rejection_reason")
                    metrics["ActorGuard/rejected_max_actor_kl"] = int(reason == "max_actor_kl")
                    metrics["ActorGuard/rejected_invalid_distribution"] = int(
                        reason == "nonfinite_or_invalid_distribution")
                if self.metrics_collector is not None:
                    metrics.update(
                        self.metrics_collector.compute(self.config["num_steps_per_env"])
                    )
                if completed_episodes:
                    metrics["Episode/mean_completed_duration_s"] = (
                        completed_duration / completed_episodes
                    )
                    metrics["Episode/mean_completed_return"] = (
                        completed_return / completed_episodes
                    )
                lengths = getattr(self.env, "episode_length_buf", None)
                if lengths is not None and hasattr(self.env, "dt"):
                    metrics["Episode/mean_current_duration_s"] = (
                        lengths.float().mean().item() * self.env.dt
                    )
                if self.writer is not None:
                    for name, value in metrics.items():
                        self.writer.add_scalar(name, value, self.iteration)
                iteration_metrics.append(
                    dict(iteration=self.iteration, wall_seconds=elapsed, **metrics)
                )
                if self.log_dir is not None:
                    (self.log_dir / "progress.json").write_text(
                        json.dumps(iteration_metrics[-1], indent=2) + "\n"
                    )
                    with (self.log_dir / 'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(iteration_metrics[-1]) + '\n')
                console_summary = getattr(
                    self.metrics_collector, "console_summary", None
                )
                task_summary = console_summary() if console_summary is not None else ""
                print(
                    "iteration={} reward={:.4f} value_loss={:.4f} "
                    "policy_loss={:.4f} {}resets={} episode_s={:.3f} time={:.2f}s".format(
                        self.iteration,
                        mean_reward,
                        value_loss,
                        policy_loss,
                        task_summary,
                        resets,
                        completed_duration / max(completed_episodes, 1),
                        elapsed,
                    ),
                    flush=True,
                )
                assessment = getattr(self.env, "assess_curriculum", None)
                if assessment is not None:
                    # An assessment can take a full episode. Protect the completed
                    # update before testing, then refresh metadata after testing.
                    if (
                        self.log_dir is not None
                        and self.iteration % self.config["save_interval"] == 0
                    ):
                        self.save(self.log_dir / "model_{}.pt".format(self.iteration))
                    assessment_metrics = assessment(self.policy, self.iteration)
                    if assessment_metrics is not None:
                        # Assessment resets the simulation; no test transition enters PPO.
                        observations, critic_observations = self.env.get_observations()
                        if critic_observations is None:
                            critic_observations = observations
                        iteration_metrics[-1].update(assessment_metrics)
                        if self.log_dir is not None:
                            (self.log_dir / "progress.json").write_text(
                                json.dumps(iteration_metrics[-1], indent=2) + "\n"
                            )
                        if self.writer is not None:
                            for name, value in assessment_metrics.items():
                                self.writer.add_scalar(name, value, self.iteration)
                        if self.log_dir is not None:
                            with (self.log_dir / "curriculum_evaluations.jsonl").open(
                                "a"
                            ) as stream:
                                stream.write(
                                    json.dumps(
                                        dict(
                                            iteration=self.iteration,
                                            **assessment_metrics
                                        )
                                    )
                                    + "\n"
                                )
                        print(
                            "Curriculum assessment: " + json.dumps(assessment_metrics),
                            flush=True,
                        )
                if (
                    self.log_dir is not None
                    and self.iteration % self.config["save_interval"] == 0
                ):
                    self.save(self.log_dir / "model_{}.pt".format(self.iteration))
            if self.log_dir is not None:
                self.save(self.log_dir / "model_{}.pt".format(self.iteration))
        finally:
            summary = {
                "completed_iterations": self.iteration,
                "total_environment_steps": self.total_steps,
                "iterations": iteration_metrics,
            }
            if uses_cuda:
                peak_bytes = torch.cuda.max_memory_allocated(self.device)
                summary["pytorch_cuda_peak_allocated_bytes"] = peak_bytes
                summary["memory_scope"] = (
                    "PyTorch allocator only; excludes PhysX, rendering and other GPU allocations"
                )
                print(
                    "PyTorch CUDA allocation peak: {:.2f} MiB (excludes PhysX/rendering)".format(
                        peak_bytes / 1024**2
                    ),
                    flush=True,
                )
            if self.log_dir is not None:
                (self.log_dir / "training_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )
            if self.writer is not None:
                self.writer.close()
                self.writer = None
