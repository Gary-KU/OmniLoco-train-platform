"""Lazy backend construction; importing this module loads neither simulator."""


def _action_interface(config):
    if config.get("execution"):
        return config["execution"].get("action_interface", "position_velocity_v1")
    if config.get("rainforce"):
        return config["rainforce"].get("action_interface")
    return None


def make_environment(
    backend, config, num_envs, seed, device="cpu", episode_seconds=16, robot=None
):
    if _action_interface(config) != "position_velocity_v1":
        raise ValueError("Unified balance training requires position_velocity_v1")
    if any(name in config for name in ("bench_fixture", "bench_initial_joints")):
        raise ValueError(
            "Supported-body diagnostic fixtures are forbidden in balance training"
        )
    if backend == "mujoco":
        if device != "cpu":
            raise ValueError("This MuJoCo backend uses CPU physics")
        from wheelleg.backends.mujoco.environment import MujocoWheelLeg

        return MujocoWheelLeg(
            config,
            num_envs,
            seed,
            training="stand",
            episode_seconds=episode_seconds,
            robot=robot,
        )
    if backend == "isaacgym":
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance

        return IsaacGymBalance(
            config, num_envs, seed, device, episode_seconds, robot=robot
        )
    raise ValueError("Unknown backend: " + backend)
