"""100 Hz operator command trims. SI units. No simulation or ML dependencies."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class LockConfig:
    kp: float = 2.
    ki: float = .8
    kd: float = .12
    kpx: float = 1.6
    kix: float = .6
    yaw_limit: float = .55
    imax: float = .45
    vx_limit: float = .08
    pos_imax: float = .2
    gyro_lpf_s: float = .03
    speed_lpf_s: float = .06
    pitch_lpf_s: float = 1.5
    pitch_pause_deg: float = 12.
    pitch_delta_deg: float = 4.
    pitch_rate_pause_rad_s: float = .8
    roll_pause_deg: float = 8.
    integral_decay_s: float = .3
    yield_threshold_deg: float = 12.
    impact_roll_deg: float = 3.5
    impact_gyro_rad_s: float = .45
    follow_tau_s: float = .05
    relock_s: float = .15
    relock_rate: float = .15
    moving_relock_rate: float = .50
    moving_relock_s: float = .30
    relock_speed: float = .05
    static_vx_threshold: float = .02
    steering_threshold: float = .02
    zero_vx: float = 1e-6
    wheel_radius_m: float = .0325
    wheel_signs: tuple = (-1, 1)
    max_dt: float = .05
    preview_accel: float = .60
    preview_stop_decel: float = .75
    preview_vx_tau_s: float = .12
    preview_linear_stop_with_yaw: bool = True


CFG = LockConfig()


def clamp(value, limit):
    return max(-limit, min(limit, value))


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def integrate(error, previous, dt, kp, ki, damping, limit, imax):
    trial = clamp(previous + error * dt, imax)
    output = kp * error + ki * trial + damping
    if abs(output) > limit and error * output > 0:
        trial = previous
    return -clamp(kp * error + ki * trial + damping, limit), trial


class DriveLocks:
    def __init__(self, radius=CFG.wheel_radius_m, signs=CFG.wheel_signs, kp=CFG.kp, ki=CFG.ki, kd=CFG.kd, kpx=CFG.kpx, kix=CFG.kix):
        self.radius, self.signs = radius, signs
        self.kp, self.ki, self.kd = kp, ki, kd
        self.kpx, self.kix = kpx, kix
        self.reset()

    def reset(self):
        self.yaw = self.rate = self.ref = self.iy = self.still = 0.
        self.distance = self.speed = self.anchor = self.ix = self.rest = 0.
        self.moving_wait = 0.
        self.heading = self.parking = False
        self.previous = None
        self.pitch_lpf = None
        self.disturbed = False
        self.yielding = False

    def update(self, vx, turn, gyro, left, right, dt, heading=True, parking=True, roll=0., pitch=0., pitch_rate=0.):
        """Wheel angles must be continuous, signed motor radians. Positive gyro turns left."""
        if not all(map(math.isfinite,(vx,turn,gyro,left,right,dt,roll,pitch,pitch_rate))) or not 0 < dt <= CFG.max_dt:
            self.reset()
            return 0., 0.
        if self.pitch_lpf is None:
            self.pitch_lpf = pitch
        self.pitch_lpf += -math.expm1(-dt / CFG.pitch_lpf_s) * (pitch - self.pitch_lpf)
        large_tilt = (abs(roll) > math.radians(CFG.roll_pause_deg)
                      or abs(pitch) > math.radians(CFG.pitch_pause_deg))
        self.disturbed = disturbed = (
            large_tilt
            or abs(pitch_rate) > CFG.pitch_rate_pause_rad_s
            or abs(pitch - self.pitch_lpf) > math.radians(CFG.pitch_delta_deg))
        yaw_idt = pos_idt = 0. if disturbed else dt
        self.yaw = wrap(self.yaw + gyro * dt)
        self.rate += (1 - math.exp(-dt/CFG.gyro_lpf_s)) * (gyro-self.rate)
        angles = (left, right)
        if self.previous is not None:
            dx = .5*self.radius*sum(s*(a-b) for s,a,b in zip(self.signs,angles,self.previous))
            self.distance += dx
            self.speed += (1-math.exp(-dt/CFG.speed_lpf_s))*(dx/dt-self.speed)
        self.previous = angles
        steering = abs(turn) >= CFG.steering_threshold
        if steering or not heading:
            self.heading = self.yielding = False
            self.still = self.iy = 0.
        if not self.heading:
            self.ref = self.yaw
            ready = not disturbed and heading and not steering
            self.still = self.still + dt if ready and abs(self.rate)<CFG.relock_rate else 0.
            # Straight travel may have a persistent yaw bias above the static gate.
            rolling = ready and abs(vx)>=CFG.static_vx_threshold and abs(self.rate)<CFG.moving_relock_rate
            self.moving_wait = self.moving_wait + dt if rolling else 0.
            self.heading = self.still >= CFG.relock_s-1e-9 or self.moving_wait >= CFG.moving_relock_s-1e-9
        if self.heading:
            moving = abs(vx) >= CFG.static_vx_threshold
            error = wrap(self.yaw - self.ref)
            # Pitch rebound is not evidence of a new heading. Bleed the
            # integral without changing the reference on straight braking.
            if disturbed:
                self.iy *= math.exp(-dt/CFG.integral_decay_s)
            impact = abs(roll) > math.radians(CFG.impact_roll_deg) or abs(gyro) > CFG.impact_gyro_rad_s
            self.yielding = moving and abs(error) > math.radians(CFG.yield_threshold_deg) and impact
            if self.yielding:
                self.ref = wrap(self.ref + (1 - math.exp(-dt/CFG.follow_tau_s))*error)
                error = 0.
                yaw_idt = 0.
            turn, self.iy = integrate(error, self.iy, yaw_idt, self.kp, self.ki,
                                      self.kd*self.rate, CFG.yaw_limit, CFG.imax)
        if large_tilt or not parking or abs(vx)>CFG.zero_vx or steering:
            self.parking = False
            self.rest = self.ix = 0.
        if not self.parking:
            self.anchor = self.distance
            ready = not disturbed and parking and abs(vx)<CFG.zero_vx and not steering and abs(self.speed)<CFG.relock_speed and abs(self.rate)<CFG.relock_rate
            self.rest = self.rest + dt if ready else 0.
            self.parking = self.rest >= CFG.relock_s-1e-9
        if self.parking:
            vx, self.ix = integrate(self.distance-self.anchor,self.ix,pos_idt,self.kpx,self.kix,0.,CFG.vx_limit,CFG.pos_imax)
        return vx, turn
