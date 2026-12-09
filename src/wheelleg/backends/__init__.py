"""Lazy backend construction; importing this module loads neither simulator."""

SUPPORTED_ACTION_INTERFACES = ("position_velocity_v1", "classical_lqr_v1", "classical_lmpc_v1")


def _action_interface(config):
    if config.get("execution"):
        return config["execution"].get("action_interface", "position_velocity_v1")
    if config.get("rainforce"):
        return config["rainforce"].get("action_interface")
    return None


def make_environment(
    backend,
    config,
    num_envs,
    seed,
    device="cpu",
    episode_seconds=16,
    robot=None,
    terrain="flat",
    wave_height=0.005,
    wave_length=0.4,
    ramp_height=0.03,
    training="stand",
    require_rl_contract=False,
):
    iface = _action_interface(config)
    if require_rl_contract:
        if iface != "position_velocity_v1":
            raise ValueError("Unified balance training requires position_velocity_v1")
    elif iface not in SUPPORTED_ACTION_INTERFACES:
        raise ValueError(
            f"Unsupported action_interface '{iface}'; expected one of {SUPPORTED_ACTION_INTERFACES}"
        )
    if any(name in config for name in ("bench_fixture", "bench_initial_joints")):
        raise ValueError(
            "Supported-body diagnostic fixtures are forbidden in balance simulation"
        )
    if backend != "mujoco" and config.get("friction_randomization") not in (None, {}):
        raise ValueError("Per-episode friction randomization requires the MuJoCo backend")
    if backend == "mujoco":
        if device != "cpu":
            raise ValueError("This MuJoCo backend uses CPU physics")
        from wheelleg.backends.mujoco.environment import MujocoWheelLeg

        return MujocoWheelLeg(
            config,
            num_envs,
            seed,
            training=training,
            episode_seconds=episode_seconds,
            terrain=terrain,
            wave_height=wave_height,
            wave_length=wave_length,
            ramp_height=ramp_height,
            robot=robot,
        )
    if backend == "isaacgym":
        from wheelleg.backends.isaacgym.environment import IsaacGymBalance

        return IsaacGymBalance(
            config, num_envs, seed, device, episode_seconds, robot=robot
        )
    raise ValueError("Unknown backend: " + backend)
