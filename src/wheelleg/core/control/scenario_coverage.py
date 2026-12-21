"""Balanced, auditable training scenarios; no truth enters command selection."""
import itertools
import math

import torch


class ScenarioCoverage:
    """Cumulative exposure and survival counts, not a control qualification score.

    Reset allocations round-robin over the full discrete grid. Within an
    episode IMU bias stays fixed; each moving segment is followed by a stop.
    Stationary scenarios spend 5s settling then 80s holding. Premature resets
    never count as completed segments. Continuous physical randomization is
    retained separately and is not claimed to be exhaustively covered.
    """
    def __init__(self, n, device, dt, config, *, command_rng=None):
        self.dt, self.config = dt, dict(config)
        axes = [config[k] for k in ('forward_speeds', 'yaw_rates', 'leg_lengths', 'pitch_bias_degrees')]
        if any(not a or len(set(a)) != len(a) or not all(math.isfinite(x) for x in a) for a in axes):
            raise ValueError('Scenario axes must contain unique finite values')
        if 0. not in axes[0] or 0. not in axes[1] or any(x <= 0 for x in axes[2]):
            raise ValueError('Scenario grid needs stationary commands and positive lengths')
        self.randomize_forward = config.get('randomize_forward_within_grid', False)
        if type(self.randomize_forward) is not bool:
            raise ValueError('randomize_forward_within_grid must be a boolean')
        fixed_forward = config.get('fixed_forward_speeds', [])
        random_axes = sorted(set(axes[0]) - set(fixed_forward))
        bound = max(axes[0])
        if fixed_forward and (
            not self.randomize_forward or len(set(fixed_forward)) != len(fixed_forward)
            or not set(fixed_forward).issubset(axes[0])
            or any(not 0 < abs(speed) < bound or -speed not in fixed_forward for speed in fixed_forward)
        ):
            raise ValueError('Fixed forward speeds must be paired interior targets on a random forward grid')
        if self.randomize_forward and random_axes != [-bound, 0., bound]:
            raise ValueError('Random forward speeds require symmetric endpoint and zero scenarios')
        self.random_forward_bound = bound
        self.command_rng = command_rng
        self.grid = torch.tensor(list(itertools.product(*axes)), device=device, dtype=torch.float32)
        self.size = len(self.grid)
        self.stride = self.size // 3 + 1
        while math.gcd(self.stride, self.size) != 1:
            self.stride += 1
        self.bias_count = len(axes[3])
        # Reserve every other fresh episode for a pair of reference cases.
        # The remaining slots still traverse the original grid exactly once
        # per cycle, even on even-sized grids. Both paths use the same counters.
        self.straight_pair = None
        pair = config.get('straight_reset_pair')
        if pair is not None:
            if not isinstance(pair, dict) or set(pair) != {'speed', 'height'} or self.randomize_forward:
                raise ValueError('Straight reset pair needs fixed speed magnitudes and height')
            # A repeated speed in the cycle weights both signs equally. The
            # other half of resets continues through the entire original grid.
            speeds = pair['speed'] if isinstance(pair['speed'], list) else [pair['speed']]
            if not speeds or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                                 for x in [*speeds, pair['height']]):
                raise ValueError('Straight reset speeds and height must be positive and finite')
            cases = list(itertools.product(*axes))
            targets = [(sign * speed, 0., pair['height'], 0.) for speed in speeds for sign in (1, -1)]
            if any(case not in cases for case in targets):
                raise ValueError('Straight reset pair must already exist in the zero-bias grid')
            self.straight_pair = torch.tensor([cases.index(case) for case in targets],
                                              dtype=torch.long, device=device)
        self.next_allocation = 0
        self.scene = torch.zeros(n, device=device, dtype=torch.long)
        self.phase = torch.zeros_like(self.scene)  # 0: commanded segment; 1: forced stop
        self.age = torch.zeros_like(self.scene)
        self.target = torch.zeros(n, 4, device=device)
        self.counters = torch.zeros(self.size, 8, device=device, dtype=torch.long)
        self.names = ('selected', 'command_steps', 'stop_steps', 'tracking_steps',
                      'segment_completed', 'stop_completed', 'long_hold_completed', 'failures')
        self.drive_ticks = self._ticks(config['motion_seconds'])
        self.stop_ticks = self._ticks(config['stop_seconds'])
        self.hold_ticks = self._ticks(config['stationary_seconds'])
        self.minimum_steps = self._ticks(config['minimum_exposure_seconds'])
        self.minimum_tracking_steps = self._ticks(config['minimum_tracking_seconds'])
        self.minimum_completed = int(config['minimum_completed_segments'])
        if self.minimum_completed < 1 or config['stationary_seconds'] < 85:
            raise ValueError('Require positive segment quota and at least 5+80s stationary exposure')

    def _ticks(self, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Scenario durations must be finite and positive')
        ticks = round(seconds / self.dt)
        if ticks < 1 or not math.isclose(ticks * self.dt, seconds, abs_tol=1e-9):
            raise ValueError('Scenario duration must align with policy ticks')
        return ticks

    def _add(self, column, ids):
        self.counters[:, column].scatter_add_(0, ids, torch.ones_like(ids))

    def _add_masked(self, column, mask):
        # Fixed-size indices avoid boolean-index/nonzero output-size reads on
        # CUDA. Integer atomic additions retain exact cumulative counts.
        self.counters[:, column].scatter_add_(0, self.scene, mask.long())

    def _set_target(self, ids):
        values = self.grid[self.scene[ids]]
        forward = values[:, 0]
        if self.randomize_forward:
            fraction = 1. - torch.rand(forward.shape, device=forward.device, generator=self.command_rng)
            forward = torch.where(forward.abs() == self.random_forward_bound, forward * fraction, forward)
        self.target[ids] = 0.
        self.target[ids, 0] = forward
        self.target[ids, 2] = values[:, 1]
        self.target[ids, 3] = values[:, 2]
        self._add(0, self.scene[ids])

    def reset_worlds(self, ids):
        serial = torch.arange(len(ids), device=self.scene.device) + self.next_allocation
        if self.straight_pair is None:
            self.scene[ids] = (serial * self.stride) % self.size
        else:
            slot = serial // 2
            self.scene[ids] = torch.where(serial % 2 == 0, self.straight_pair[slot % self.straight_pair.numel()],
                                          (slot * self.stride) % self.size)
        self.next_allocation += len(ids)
        self.phase[ids], self.age[ids] = 0, 0
        self._set_target(ids)

    def pitch_bias(self, ids):
        return self.grid[self.scene[ids], 3] * (math.pi / 180.)

    def stationary(self):
        return (self.grid[self.scene, :2].abs().amax(-1) == 0)

    def record(self, command, velocity, leg_error, failed, done, *, released=None):
        """Truth used only for diagnostic tracking counts, never commands/Actor."""
        stopped = self.phase == 1
        moving = ~stopped
        if released is not None:
            moving = moving & released
            stopped = stopped & released
        self._add_masked(1, moving)
        self._add_masked(2, stopped)
        settled = (command[:, 0] - self.target[:, 0]).abs() < 1e-5
        settled &= (command[:, 2] - self.target[:, 2]).abs() < 1e-5
        settled &= (command[:, 3] - self.target[:, 3]).abs() < 1e-5
        tolerance = torch.maximum(self.target[:, 0].abs() * .2, command.new_tensor(.01))
        tracked = ((velocity[:, 3] - self.target[:, 0]).abs() <= tolerance)
        tracked &= (velocity[:, 2] - self.target[:, 2]).abs() <= .05
        tracked &= leg_error <= .005 ** 2
        self._add_masked(3, settled & tracked & ~failed & moving)
        stationary = self.stationary()
        end = self.age + 1 >= torch.where(self.phase == 1, self.stop_ticks,
                torch.where(stationary, self.hold_ticks, self.drive_ticks))
        self._add_masked(4, end & ~done & moving)
        self._add_masked(5, end & ~done & stopped)
        self._add_masked(6, end & ~done & moving & stationary)
        self._add_masked(7, failed)

    def advance(self, done):
        self.age[~done] += 1
        stationary = self.stationary()
        end = ~done & (self.age >= torch.where(self.phase == 1, self.stop_ticks,
                torch.where(stationary, self.hold_ticks, self.drive_ticks)))
        stop = end & (self.phase == 0) & ~stationary
        new = end & ~stop
        self.phase[stop] = 1
        self.target[stop, :3] = 0.
        # Cartesian bias is the fastest axis; preserve it throughout an episode.
        self.scene[new] = (self.scene[new] + self.bias_count) % self.size
        self.phase[new] = 0
        self._set_target(new.nonzero().flatten())
        self.age[end] = 0
        return end.nonzero().flatten()

    def reset(self):
        pass  # PPO rollout boundaries must not erase cumulative coverage.

    def update(self, observations, rewards, dones, infos):
        pass  # Recorded before auto-reset by the environment.

    def compute(self, num_steps):
        rows = self.counters.cpu().tolist()
        grid = self.grid.cpu().tolist()
        qualified = []
        metrics = {}
        for i, (row, case) in enumerate(zip(rows, grid)):
            for name, value in zip(self.names, row):
                metrics[f'Coverage/case_{i:03d}/{name}'] = value
            stationary = case[0] == 0 and case[1] == 0
            enough = row[1] >= self.minimum_steps and row[4] >= self.minimum_completed
            enough &= row[3] >= self.minimum_tracking_steps
            enough &= row[6] >= self.minimum_completed if stationary else row[5] >= self.minimum_completed
            qualified.append(enough)
        metrics['Coverage/scenarios'] = self.size
        metrics['Coverage/qualified_scenarios'] = sum(qualified)
        metrics['Coverage/min_command_steps'] = min(r[1] for r in rows)
        metrics['Coverage/min_tracking_steps'] = min(r[3] for r in rows)
        return metrics

    def configuration_metadata(self):
        return {'scenario_grid_columns': ['vx_m_s', 'yaw_rad_s', 'leg_length_m', 'pitch_bias_deg'],
                'scenario_grid': self.grid.cpu().tolist(), 'coverage_requirements': self.config,
                'qualification_scope': 'exposure and survived segments; independent control evaluation still required'}

    def checkpoint_metadata(self):
        return {'scenario_coverage_audit': dict(self.configuration_metadata(),
                counter_columns=list(self.names), counters=self.counters.cpu().tolist(),
                next_allocation=self.next_allocation,
                physical_episode_state_saved=False)}

    def restore_checkpoint(self, state):
        """Keep cumulative evidence on resume; physical episodes start afresh."""
        audit = state.get('scenario_coverage_audit')
        if audit is None:
            return
        grid = torch.as_tensor(audit['scenario_grid'], device=self.grid.device, dtype=self.grid.dtype)
        if (not torch.equal(grid, self.grid) or audit['coverage_requirements'] != self.config
                or audit['counter_columns'] != list(self.names)):
            raise ValueError('Cannot restore coverage counters for a different scenario grid or quota')
        counts = torch.as_tensor(audit['counters'], device=self.counters.device)
        if counts.dtype != torch.long or counts.shape != self.counters.shape or bool((counts < 0).any()):
            raise ValueError('Invalid cumulative coverage counters')
        cursor = audit.get('next_allocation', 0)  # Older checkpoints omit the cursor.
        if type(cursor) is not int or cursor < 0:
            raise ValueError('Invalid coverage allocation cursor')
        self.counters.copy_(counts)
        self.next_allocation = cursor
