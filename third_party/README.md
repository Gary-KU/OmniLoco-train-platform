# Vendored Components & Upstream Sources

The `rsl_rl/` directory retains the feed-forward `ActorCritic`, PPO algorithm,
and rollout storage adapted from Wheel-Legged-Gym (fork v2.0.1; upstream authors
ETH Zurich, Nikita Rudin, and NVIDIA). Original copyright headers and the
[BSD-3-Clause license](rsl_rl/LICENSE) are preserved intact.

Task and physics conventions in `src/omniloco/backends/isaacgym/` were originally
adapted from [Wheel-Legged-Gym commit c354431](https://github.com/clearlab-sustech/Wheel-Legged-Gym/tree/c354431e5633eb98d9663fa3fbe444201d2de383)
([LEGGED_GYM_LICENSE](LEGGED_GYM_LICENSE)).

Project-owned integration points:
- [src/omniloco/learning/ppo_trainer.py](../src/omniloco/learning/ppo_trainer.py): shared rollout collection, PPO update, logging, and atomic checkpoint saving.
- [src/omniloco/learning/policy.py](../src/omniloco/learning/policy.py): constructs `ActorCritic` from caller-owned JSON configuration.
- [src/omniloco/core/constants.py](../src/omniloco/core/constants.py): shared robot units, joint ordering, and action scales.
- [assets/wheelleg/](../assets/wheelleg/): CAD URDF, collision/visual meshes, and closed-loop anchor metadata.

Further third-party notices and asset provenance are listed in [NOTICE.md](../NOTICE.md).
