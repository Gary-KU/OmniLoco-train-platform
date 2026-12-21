"""Training-only rehearsal of straight low-speed skills on student observations."""
from copy import deepcopy
from pathlib import Path
import hashlib
import math

import torch


class TeacherProtection:
    """Keep separate, bounded sensor examples for standing, driving and braking.

    The PPO rollout is never replaced or relabelled. The frozen teacher supplies
    deterministic action means for a separate supervised actor loss only.
    """
    phases = ('standing', 'driving', 'braking')

    def __init__(self, teacher, weight, steps, worlds):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('Teacher weight must be positive and finite')
        self.teacher = teacher.eval().requires_grad_(False)
        self.weight = weight
        self.scale = teacher.std.detach().clone()
        if not torch.isfinite(self.scale).all() or not (self.scale > 0).all():
            raise ValueError('Invalid teacher action standard deviations')
        self.labels = torch.zeros(steps, worlds, device=self.scale.device, dtype=torch.long)
        self.bank = {}
        self.metrics = {}

    @staticmethod
    def classify(coverage, targets):
        # Use the original scene even when the slew starts at zero or the
        # target was cleared for braking. High-speed stops stay out as well.
        scene = coverage.grid[coverage.scene]
        speed = scene[:, 0].abs()
        straight = (scene[:, 1] == 0) & (targets[:, 2] == 0)
        eligible = straight & (speed <= .25) & (targets[:, 0].abs() <= .25)
        phase = torch.where(coverage.phase == 1, 3, torch.where(targets[:, 0] == 0, 1, 2))
        return torch.where(eligible, phase, 0)

    @torch.no_grad()
    def prepare(self, observations):
        flat = observations.flatten(0, 1)
        self.metrics = {}
        for index, name in enumerate(self.phases, 1):
            ids = torch.where(self.labels.flatten() == index)[0]
            self.metrics[name + '_samples'] = ids.numel()
            if ids.numel():
                # Uniform deterministic thinning avoids changing PPO's RNG.
                ids = ids[::max(1, math.ceil(ids.numel() / 512))]
                obs = flat.index_select(0, ids)
                target = self.teacher.act_inference(obs)
                if name in self.bank:
                    old_obs, old_target = self.bank[name]
                    obs = torch.cat((old_obs, obs))
                    target = torch.cat((old_target, target))
                self.bank[name] = (obs[-1024:].clone(), target[-1024:].clone())
            self.metrics[name + '_bank'] = len(self.bank[name][0]) if name in self.bank else 0
        self.cursor = 0
        self.losses = []

    def loss(self, student):
        if not self.bank:
            return self.scale.new_zeros(())
        ids = torch.arange(128, device=self.scale.device) + self.cursor
        self.cursor += 128
        batches = [(x[ids % len(x)], y[ids % len(x)]) for x, y in self.bank.values()]
        x, reference = (torch.cat(items) for items in zip(*batches))
        # Preserve the sequence policy's independent velocity estimator update.
        with torch.no_grad():
            latent = student.encode(x)
        mu = student.actor(student.actor_input(x, latent))
        mse = ((mu - reference) / self.scale).square().mean()
        self.losses.append(mse.detach())
        return self.weight * mse

    def summary(self):
        return dict(self.metrics, normalized_mse=torch.stack(self.losses).mean().item()
                    if self.losses else 0., weight=self.weight)


def validate_wheel_profile_transfer(saved, requested):
    """Only allocator, slew and wheel guard may change. Keep sensor/action units identical."""
    allowed = {"allocation", "wheel_slew_nm_s", "wheel_guard_rad_s"}
    if not isinstance(saved, dict) or not isinstance(requested, dict):
        raise ValueError("RainForce profile required")
    if any(saved.get(k) != requested.get(k) for k in (saved.keys() | requested.keys()) - allowed):
        raise ValueError("Unrelated actuator change in wheel profile transfer")
    keys = ("wheel_slew_nm_s", "wheel_guard_rad_s")
    # A guarded simulation can explicitly disable just the slew limiter.
    unrestricted = all(k in requested and requested[k] is None for k in keys)
    for key in keys:
        if unrestricted or (key == "wheel_slew_nm_s" and key in requested and requested[key] is None):
            continue
        value = requested.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid wheel profile or missing explicit limit")
    if requested.get("allocation") not in ("common_first", "differential_first"):
        raise ValueError("Invalid wheel allocation")


def policy_only_control(saved):
    """Keep the position/velocity servo contract and remove wheel outer loops."""
    if any(saved.get(key) for key in ("startup_balance", "moving_pitch_priority",
            "stationary_pitch_kp_nm_rad", "stationary_heading_kp_nm_rad")):
        raise ValueError("Unexpected additional wheel controller")
    return dict(saved, policy_only_wheels=True, encoder_hold=False,
                sensor_pitch_rate_kd=0., sensor_pitch_guard_kp=0.)


def attach_teacher(trainer, path, weight, contract, expected_hash=None, *, allow_wheel_profile=False):
    env = trainer.env
    coverage = getattr(env, 'scenario_coverage', None)
    if coverage is None or coverage.randomize_forward or not trainer.policy.is_sequence:
        raise ValueError('Teacher protection needs discrete scenarios and a spatial sequence policy')
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_hash and digest != expected_hash:
        raise ValueError('Teacher checkpoint checksum changed')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (not env.asset_fingerprint or state['asset_fingerprint'] != env.asset_fingerprint
            or state['policy_action_contract'] != contract
            or state['training_config']['policy'] != trainer.config['policy']):
        raise ValueError('Teacher robot, action contract or architecture mismatch')
    requested = trainer.environment_config
    policy_only = allow_wheel_profile and requested.get('control', {}).get('policy_only_wheels') is True
    if policy_only:
        # Frozen teacher receives the same uncorrected observations as the student.
        expected = policy_only_control(state['environment_config']['control'])
        if requested['control'].get('wheel_startup_ramp') is False:
            expected['wheel_startup_ramp'] = False
        if (requested['control'] != expected
                or requested.get('parking_pitch_trim') is not None
                or requested.get('drive_velocity_reference') is not None):
            raise ValueError('Invalid policy-only control transfer')
    for key in ('sensors', 'release_signal_observation', 'control', 'rainforce', 'parking_pitch_trim'):
        if policy_only and key in ('control', 'parking_pitch_trim'):
            continue
        if key == 'rainforce' and allow_wheel_profile:
            validate_wheel_profile_transfer(state['environment_config'][key], trainer.environment_config[key])
            continue
        if state['environment_config'].get(key) != trainer.environment_config.get(key):
            raise ValueError('Teacher input or control mismatch: ' + key)
    teacher = deepcopy(trainer.policy)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    trainer.algorithm.teacher_protection = TeacherProtection(
        teacher, weight, trainer.config['num_steps_per_env'], env.num_envs)
    return dict(path=str(path), sha256=digest, iteration=int(state['iter']), weight=weight,
                max_speed_m_s=.25, straight_only=True, replay='on_policy_phase_fifo_v1')
