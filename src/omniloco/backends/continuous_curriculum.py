"""Training-only command sampling, reset poses and horizontal perturbations."""
import math
import numpy as np
import torch

from omniloco.core.model.initial_pose import make_initial_pose


def reset_poses(robot, metadata, cfg):
    """Solve the whole linkage and recompute collision clearance for each pose."""
    for h in cfg['reset_lengths_m']:
        pose = make_initial_pose(robot.urdf_path, metadata, h, balance_initial_com=True)
        x, y, z, w = pose['root_quaternion_xyzw']
        if cfg.get('absolute_reset_pitch', False):
            x,y,z,w = 0.,0.,0.,1.
        for deg in cfg['reset_pitch_deg']:
            a = math.radians(deg) / 2
            c, s = math.cos(a), math.sin(a)
            quat = [c*x-s*z, c*y+s*w, c*z+s*x, c*w-s*y]
            # Apply roll around the pitched local X axis, keeping Euler pitch fixed.
            qx,qy,qz,qw = quat
            for roll in cfg.get('reset_roll_deg', [0.]):
                r = math.radians(roll) / 2
                cr,sr = math.cos(r),math.sin(r)
                q = [qx*cr+qw*sr, qy*cr+qz*sr, qz*cr-qy*sr, qw*cr-qx*sr]
                meta = dict(metadata, default_root_pose=dict(quat_xyzw=q))
                yield make_initial_pose(robot.urdf_path, meta, h)


class ContinuousCurriculum:
    """Evaluate complete command intervals, independent of PPO rollout boundaries."""
    def __init__(self, cfg, n, dt, device, rng):
        self.cfg, self.rng, self.dt = cfg, rng, dt
        self.limits = cfg['speed_limits']
        self.level = 0
        self.low, self.high = [round(t / dt) for t in cfg['duration_range_s']]
        self.window = round(1. / dt)
        self.push_ticks = round(cfg['push_interval_s'] / dt)
        if not (self.window <= self.low <= self.high and self.push_ticks > 0
                and self.limits and all(math.isfinite(x) and x > 0 for x in self.limits)
                and all(a < b for a,b in zip(self.limits,self.limits[1:]))
                and 0 < cfg['pass_fraction'] <= 1 and cfg['min_segments_per_direction'] > 0):
            raise ValueError('Invalid command curriculum')
        if not 0 <= cfg.get('min_speed_m_s', 0.) < self.limits[0]:
            raise ValueError('Minimum command magnitude must be below the initial limit')
        self.duration = torch.zeros(n, dtype=torch.long, device=device)
        self.stage = torch.zeros_like(self.duration)
        self.mse = torch.zeros(n, device=device)
        self.counts = torch.zeros(4, device=device, dtype=torch.long)
        self.totals = torch.zeros(11, device=device, dtype=torch.long)
        self.outcomes = torch.zeros(6, device=device, dtype=torch.long)
        self.after_release = torch.zeros(n, device=device, dtype=torch.bool)

    def floor_motion_reward(self, reward, target, commands, age, failure):
        """Clamp eligible moving/braking rewards at zero while tracking floor diagnostics."""
        vx = target[:, 0]
        moving = target[:, :3].abs().amax(1) > 0
        braking = ~moving & (commands[:, :3].abs().amax(1) > 1e-5)
        valid = ~failure & torch.isfinite(reward)
        drive = moving & valid
        speed = vx.abs()
        masks = {
            'motion': drive, 'forward': drive & (vx > 0), 'reverse': drive & (vx < 0),
            'first_200ms': drive & (age < round(.2 / self.dt)),
            'braking': braking & valid,
            'neutral_raw': ~moving & ~braking & valid,
        }
        lower = -1.
        for upper in self.limits:
            masks[f'upto_{upper:g}'] = drive & (speed > lower) & (speed <= upper)
            lower = upper
        if not hasattr(self, 'floor_counts'):
            self.floor_names = tuple(masks)
            self.floor_counts = torch.zeros((len(masks), 2), dtype=torch.long, device=reward.device)
        eligible = torch.stack(tuple(masks.values()))
        self.floor_counts[:, 0] += eligible.sum(1)
        self.floor_counts[:, 1] += (eligible & (reward <= 0)).sum(1)
        return torch.where(drive | (braking & valid), reward.clamp_min(0.), reward)

    def prepare_reset_bank(self, env):
        rows = []
        for pose in reset_poses(env.robot, env.metadata, self.cfg):
            q = env.initial_qpos.cpu().numpy().copy()
            q[:3] = pose['root_position']
            x,y,z,w = pose['root_quaternion_xyzw']
            q[3:7] = [w,x,y,z]
            for name, value in pose['joint_positions'].items():
                q[env.model.joint(name).qposadr[0]] = value
            rows.append(q)
        self.bank = env.initial_qpos.new_tensor(np.stack(rows))
        pitches=self.cfg['reset_pitch_deg']
        rolls=self.cfg.get('reset_roll_deg',[0.])
        weights=self.cfg.get('reset_pitch_weights')
        self.bank_weights=None
        if weights is not None:
            self.bank_weights=self.pitch_weights(weights)
        self.bank_pitch=self.bank.new_tensor(pitches).repeat_interleave(len(rolls)).repeat(len(self.cfg['reset_lengths_m']))
        self.bank_length=self.bank.new_tensor(self.cfg['reset_lengths_m']).repeat_interleave(len(pitches)*len(rolls))
        self.birth_length=torch.zeros_like(self.mse)
        if self.cfg.get('recovery_seconds'):
            self.release_steps=torch.full_like(self.duration,env.motion_start_steps)
            self.recovery_steps=torch.zeros_like(self.duration)

    def pitch_weights(self, weights):
        w=np.asarray(weights,dtype=float)
        if (w.shape!=(len(self.cfg['reset_pitch_deg']),) or not np.isfinite(w).all()
                or w.min()<0 or w.sum()<=0):
            raise ValueError('Invalid reset pitch weights')
        return self.bank.new_tensor(w/w.sum()).repeat_interleave(
            len(self.cfg.get('reset_roll_deg',[0.]))).repeat(len(self.cfg['reset_lengths_m']))

    def reset_state(self, env, ids):
        if self.bank_weights is None:
            rows = torch.randint(len(self.bank), (len(ids),), device=env.device, generator=self.rng)
        elif len(ids):
            rows = torch.multinomial(self.bank_weights,len(ids),replacement=True,generator=self.rng)
        else:
            rows = ids.long()
        self.birth_length[ids]=self.bank_length[rows]
        if hasattr(self,'recovery_steps'):
            high=self.bank_pitch[rows].abs()>6.
            self.recovery_steps[ids]=high.long()*round(self.cfg['recovery_seconds']/self.dt)
            self.release_steps[ids]=self.recovery_steps[ids].clamp_min(env.motion_start_steps)
        q = self.bank[rows]
        v = env.initial_qvel.expand(len(ids), -1).clone()
        speed = self.cfg['reset_speed_m_s'] * env._uniform(len(ids), -1., 1.)
        w,x,y,z = q[:,3:7].unbind(1)
        heading = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z)), 1)
        v[:,:2] = speed[:,None] * torch.nn.functional.normalize(heading, dim=1)
        v[:,env.physics.vi_tensor[4:]] = speed[:,None] * env._wheel_signs / env.robot.wheel_radius_m
        return q,v

    def sample(self, env, ids):
        self.duration[ids] = torch.randint(self.low, self.high+1, (len(ids),),
                                           device=env.device, generator=self.rng)
        self.stage[ids] = self.level
        self.mse[ids] = 0.
        self.after_release[ids] = False
        return self.limits[self.level]

    def push(self, env):
        # Horizontal impulse represented by a velocity jump, no change to observations.
        age = env.episode_length_buf
        due = (age > 0) & (age.remainder(self.push_ticks) == 0)
        angle = env._uniform(len(age), 0., 2*math.pi)
        delta = torch.stack((angle.cos(), angle.sin()), 1) * self.cfg['push_delta_v_m_s']
        if self.cfg.get('strong_push_fraction', 0.):
            strong=env._uniform(len(age),0.,1.)<self.cfg['strong_push_fraction']
            delta[strong] *= self.cfg['strong_push_m_s']/self.cfg['push_delta_v_m_s']
        env.physics.qvel[:,:2].add_(delta * due[:,None])
        self.totals[5] += due.sum()

    def advance(self, env, commands, speed, failure, timeout):
        # episode_length_buf already includes this tick. The first ramp happens
        # after the waiting tick and is consumed on the following policy step.
        elapsed = env.episode_length_buf
        age = env.command_age_steps
        release = getattr(self, 'release_steps', env.motion_start_steps)
        active = elapsed > release
        ids = self.record(age, env.targets, commands, speed, failure, timeout, active)
        age.add_(active.long())
        if env.motion_start_steps or hasattr(self, "release_steps"):
            ready = (elapsed == release) & ~failure & ~timeout
            env.targets[ready] = env.pending_targets[ready]
        if len(ids):
            previous_vx = env.targets[ids, 0].clone()
            previous = env.targets[ids,:3].abs().amax(1) > 0
            try:
                env.targets[ids] = env._sample_targets(ids, previous_vx=previous_vx)
            except TypeError:
                env.targets[ids] = env._sample_targets(ids)
            released = env.targets[ids,:3].abs().amax(1) == 0
            self.after_release[ids] = previous & released
            self.totals[4] += (previous & released).sum()
            age[ids] = 0

    def record(self, age, target, commands, speed, failure, timeout, active=None):
        if active is None:
            active = torch.ones_like(failure)
        vx = target[:,0]
        moving = target[:,:3].abs().amax(1) > 0
        last_second = active & (age >= self.duration - self.window)
        self.mse += torch.where(last_second, (speed-vx).square(), 0.) / self.window
        complete = active & (age+1 >= self.duration)
        ended = complete | (active & failure)
        # Count early falls against promotion. Ignore timeouts cutting a segment short.
        eligible = ended & (self.stage == self.level) & (vx.abs() >= .5*self.limits[self.level])
        passed = complete & ~failure & (self.mse <= (.2*vx).square())
        pos, neg = eligible & (vx > 0), eligible & (vx < 0)
        self.counts += torch.stack([mask.sum() for mask in (pos,neg,pos & passed,neg & passed)])
        actual = commands[:,:3].abs().amax(1) > 1e-5
        self.totals[:4] += torch.stack([(active & mask).sum() for mask in
            (moving & actual, ~moving & actual, ~moving & ~actual, complete & ~failure)])
        self.totals[6:] += torch.stack([(active & mask).sum() for mask in
            (commands[:,0] > 1e-5, commands[:,0] < -1e-5, commands[:,2].abs() > 1e-5,
             (commands[:,3]-.09).abs() > 1e-5, ~moving & ~actual & (speed.abs() < .02))])
        finished = complete & ~failure
        self.outcomes += torch.stack([mask.sum() for mask in (
            finished & moving, finished & ~moving, active & moving & failure,
            active & ~moving & failure, finished & self.after_release,
            active & self.after_release & ~actual & (speed.abs() < .02))])
        return (finished & ~timeout).nonzero().flatten()

    def checkpoint_metadata(self):
        return {'continuous_stage': self.level, 'continuous_totals': self.totals.tolist(),
                'continuous_counts': self.counts.tolist(), 'continuous_outcomes': self.outcomes.tolist()}

    def restore_checkpoint(self, state):
        if 'continuous_stage' in state:
            self.level = int(state['continuous_stage'])
            if 'continuous_outcomes' in state:
                self.outcomes.copy_(self.outcomes.new_tensor(state['continuous_outcomes']))
            self.totals.copy_(self.totals.new_tensor(state['continuous_totals']))
            self.counts.copy_(self.counts.new_tensor(state['continuous_counts']))

    def reset(self):
        pass  # Keep partial segments across PPO updates.

    def update(self, observations, rewards, dones, infos):
        pass  # Recorded before auto-reset.

    def compute(self, num_steps):
        p,n,okp,okn = self.counts.tolist()
        threshold = self.cfg['pass_fraction']
        if min(p,n) >= self.cfg['min_segments_per_direction'] and self.level+1 < len(self.limits):
            if min(okp/p,okn/n) >= threshold:
                self.level += 1
            self.counts.zero_()
        values = self.totals.tolist()
        report = dict(limit_m_s=self.limits[self.level], positive=p, negative=n,
                      positive_pass=okp, negative_pass=okn, drive_steps=values[0],
                      braking_steps=values[1], zero_steps=values[2], segments=values[3],
                      releases=values[4], pushes=values[5], forward_steps=values[6],
                      reverse_steps=values[7], yaw_steps=values[8], height_steps=values[9],
                      slow_at_zero_steps=values[10])
        report.update(zip(('motion_completed','zero_completed','motion_failures','zero_failures',
                           'release_completed','slow_after_release_steps'),self.outcomes.tolist()))
        return {'Curriculum/'+k:v for k,v in report.items()}
