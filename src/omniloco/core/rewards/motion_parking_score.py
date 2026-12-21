"""Truth-only evaluation of tracking, release stopping and long parking.

This module never supplies simulator truth to a policy or controller. Failure
is latched at the first terminal sample, even if a vector simulator auto-resets.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MotionParkingProtocol:
    settle_s: float = 7.
    drive_s: float = 10.
    stopping_s: float = 5.
    hold_s: float = 80.
    tracking_window_s: float = 1.
    terminal_speed_window_s: float = .5
    displacement_limit_m: float = .05
    speed_limit_m_s: float = .02
    tracking_absolute_tolerance_m_s: float = .01
    tracking_relative_tolerance: float = .2

    @property
    def release_s(self):
        return self.settle_s + self.drive_s

    @property
    def stop_end_s(self):
        return self.release_s + self.stopping_s

    @property
    def duration_s(self):
        return self.stop_end_s + self.hold_s

    def as_dict(self):
        return {**asdict(self), 'release_s': self.release_s,
                'stop_end_s': self.stop_end_s, 'duration_s': self.duration_s,
                'long_hold_anchor': 'position at external command release (same as stopping window)',
                'long_hold_increment_diagnostic_anchor': 'position at end of five-second stopping window',
                'stop_anchor': 'position at external command release',
                'terminal_speed': 'world-frame horizontal speed; every sample must be strictly below limit'}


def score_motion_parking(times, positions_xy, world_velocities_xy, body_forward_speed,
                         failures, target_speeds, *, protocol=None):
    """Score [time, world, ...] traces, including initial sample at time zero.

    ``failures`` marks physical/simulation failure or an unexpected timeout at
    each pre-reset sample. Subsequent reset samples cannot erase that failure.
    Tracking is measured on (release-1s, release]; stop displacement on
    [release, release+5s]; terminal speed on (release+4.5s, release+5s].
    """
    p = protocol or MotionParkingProtocol()
    times = np.asarray(times, dtype=float)
    xy, velocity = np.asarray(positions_xy, dtype=float), np.asarray(world_velocities_xy, dtype=float)
    forward, failed = np.asarray(body_forward_speed, dtype=float), np.asarray(failures, dtype=bool)
    targets = np.asarray(target_speeds, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or targets.ndim != 1
            or xy.shape != (len(times), len(targets), 2) or velocity.shape != xy.shape
            or forward.shape != (len(times), len(targets)) or failed.shape != forward.shape):
        raise ValueError('Expected increasing finite times, target[N], xy/velocity[T,N,2], speed/failure[T,N]')
    epsilon = 1e-7
    interval = float(np.diff(times).max())

    def anchor(time):
        matches = np.flatnonzero(np.abs(times - time) <= epsilon)
        return int(matches[0]) if len(matches) else None

    release, stop_end = anchor(p.release_s), anchor(p.stop_end_s)
    tracking = (times > p.release_s - p.tracking_window_s + epsilon) & (times <= p.release_s + epsilon)
    stop = (times >= p.release_s - epsilon) & (times <= p.stop_end_s + epsilon)
    terminal = (times > p.stop_end_s - p.terminal_speed_window_s + epsilon) & (times <= p.stop_end_s + epsilon)
    holding = (times >= p.stop_end_s - epsilon) & (times <= p.duration_s + epsilon)
    complete = bool(times[-1] >= p.duration_s - epsilon)
    results = []
    for i, target in enumerate(targets):
        finite = np.isfinite(xy[:, i]).all(-1) & np.isfinite(velocity[:, i]).all(-1) & np.isfinite(forward[:, i])
        first = np.flatnonzero(failed[:, i] | ~finite)
        first_index = int(first[0]) if len(first) else None
        survived = first_index is None
        failure_time = None if first_index is None else float(times[first_index])
        tracking_survived = failure_time is None or failure_time > p.release_s + epsilon
        stop_survived = failure_time is None or failure_time > p.stop_end_s + epsilon
        tolerance = max(p.tracking_absolute_tolerance_m_s, p.tracking_relative_tolerance * abs(target))
        tracking_complete = release is not None and bool(tracking.any())
        stop_complete = stop_end is not None and release is not None

        def finite_number(value):
            value = float(value)
            return value if np.isfinite(value) else None

        error = forward[tracking, i] - target
        rmse = finite_number(np.sqrt(np.mean(error**2))) if tracking_complete else None
        mean_error = finite_number(abs(np.mean(error))) if tracking_complete else None
        signed_mean_error = finite_number(np.mean(error)) if tracking_complete else None
        mean_speed = finite_number(np.mean(forward[tracking, i])) if tracking_complete else None
        stop_distance = (np.linalg.norm(xy[stop, i] - xy[release, i], axis=-1)
                         if release is not None else np.array([]))
        stop_peak = finite_number(stop_distance.max()) if stop_complete else None
        terminal_speed = np.linalg.norm(velocity[terminal, i], axis=-1)
        terminal_peak = finite_number(terminal_speed.max()) if stop_complete and len(terminal_speed) else None
        hold_distance = (np.linalg.norm(xy[holding, i] - xy[stop_end, i], axis=-1)
                         if stop_end is not None else np.array([]))
        hold_increment_peak = finite_number(hold_distance.max()) if complete and stop_end is not None else None
        release_hold_peak = (finite_number(np.linalg.norm(xy[holding, i] - xy[release, i], axis=-1).max())
                             if complete and release is not None and holding.any() else None)
        hold_terminal = ((times > p.duration_s - p.terminal_speed_window_s + epsilon)
                         & (times <= p.duration_s + epsilon))
        hold_terminal_speed = np.linalg.norm(velocity[hold_terminal, i], axis=-1)
        hold_terminal_peak = (finite_number(hold_terminal_speed.max())
                              if complete and len(hold_terminal_speed) else None)
        tracking_pass = bool(tracking_survived and rmse is not None and mean_error is not None
                             and rmse <= tolerance and mean_error <= tolerance)
        stop_pass = bool(stop_survived and stop_peak is not None and stop_peak <= p.displacement_limit_m)
        terminal_pass = bool(stop_survived and terminal_peak is not None and terminal_peak < p.speed_limit_m_s)
        hold_pass = bool(survived and release_hold_peak is not None
                         and release_hold_peak <= p.displacement_limit_m)
        hold_terminal_pass = bool(survived and hold_terminal_peak is not None
                                  and hold_terminal_peak < p.speed_limit_m_s)
        results.append(dict(
            target_speed_m_s=float(target), first_failure_s=failure_time,
            completed_protocol=complete and survived, tracking_tolerance_m_s=float(tolerance),
            tracking_rmse_m_s=rmse, tracking_abs_mean_error_m_s=mean_error,
            tracking_mean_error_m_s=signed_mean_error, tracking_mean_forward_speed_m_s=mean_speed,
            stop_5s_max_displacement_m=stop_peak, stop_last_half_second_max_speed_m_s=terminal_peak,
            hold_80s_max_displacement_m=release_hold_peak,
            hold_80s_max_displacement_from_release_m=release_hold_peak,
            hold_80s_increment_from_stop_end_m=hold_increment_peak,
            hold_last_half_second_max_speed_m_s=hold_terminal_peak,
            hold_terminal_speed_pass=hold_terminal_pass,
            tracking_pass=tracking_pass, stop_displacement_pass=stop_pass, terminal_speed_pass=terminal_pass,
            long_hold_pass=hold_pass,
            passed=bool(complete and survived and tracking_pass and stop_pass and terminal_pass
                        and hold_pass and hold_terminal_pass),
            trace_max_sample_gap_s=interval,
        ))
    return results
