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
    device="cuda:0",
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
    if backend == 'isaacgym' and config.get('sensors', {}).get('schema') == 'mylegwheel_spatial_sequence_v1':
        if not training or terrain != 'flat' or not str(device).startswith('cuda'):
            raise ValueError('Isaac spatial is flat GPU training only. Use Warp for acceptance.')
        from wheelleg.backends.isaacgym.spatial import IsaacSpatialTraining
        return IsaacSpatialTraining(config, num_envs, seed, episode_seconds, device,
                                    training=training, robot=robot)
    if backend not in ("mujoco", "mujoco_warp") and config.get("friction_randomization") not in (None, {}):
        raise ValueError("Per-episode friction randomization requires the MuJoCo backend")
    if backend in ("mujoco", "mujoco_warp"):
        if not str(device).startswith("cuda"):
            raise ValueError("MuJoCo now uses MuJoCo Warp on CUDA; the CPU simulation backend was removed")
        execution = config.get("execution")
        if ((execution is not None and execution.get("type", "direct_pd") != "rainforce")
                or (execution is None and config.get("rainforce") is None)):
            raise NotImplementedError("MuJoCo Warp currently requires the Rainforce execution chain")
        from wheelleg.backends.mujoco.warp_environment import MujocoWarpWheelLeg

        return MujocoWarpWheelLeg(
            config,
            num_envs,
            seed,
            device=device,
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
