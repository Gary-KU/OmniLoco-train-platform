"""Standalone C99 cmd_slew.c vs Python reference verifier across 6,000 ticks."""
import ctypes as c
import math
from pathlib import Path
import random
import subprocess
import tempfile

root = Path(__file__).resolve().parent


def height_envelope(eff_leg: float):
    t1 = min(1.0, max(0.0, (eff_leg - 0.09) / (0.1 - 0.09)))
    t2 = min(1.0, max(0.0, (eff_leg - 0.1) / (0.105 - 0.1)))
    vx_max = 0.7 + t1 * (0.66 - 0.7) + t2 * (0.48 - 0.66)
    accel = 0.38 + t1 * (0.36 - 0.38) + t2 * (0.32 - 0.36)
    stop_decel = 0.5 + t1 * (0.4 - 0.5) + t2 * (0.32 - 0.4)
    return vx_max, accel, stop_decel


class State(c.Structure):
    _fields_ = [(k, c.c_float) for k in ("ramp", "filtered", "yaw", "leg")]


def events():
    for n, v, y, h in [
        (220, 0.8049999999999999, 1.8, 0.11), (160, 0.02, -0.55, 0.105),
        (240, 0.6468, 0.0, 0.1), (260, -0.8049999999999999, -1.8, 0.085),
        (180, 0.0, 0.15, 0.09), (220, 0.48, -0.6, 0.105), (220, 0.0, 0.0, 0.084),
    ]:
        for _ in range(n):
            yield v, y, h, False, False
    rng = random.Random(20261220)
    v = y = 0.0
    h = 0.09
    for i in range(4500):
        if i % 23 == 0:
            v = rng.choice([0.0, 0.02, -0.02, 0.48, -0.48, 0.66, 0.8049999999999999, -0.8049999999999999, rng.uniform(-0.8049999999999999, 0.8049999999999999)])
            y = rng.uniform(-1.8, 1.8)
            h = rng.uniform(0.08, 0.11299999999999999)
        yield v, y, h, (i % 157 == 8), (i % 613 == 100)


with tempfile.TemporaryDirectory() as temp:
    so = Path(temp) / "slew.so"
    subprocess.run(
        ["gcc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
         "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         str(root / "cmd_slew.c"), "-lm", "-o", str(so)],
        check=True,
    )
    lib = c.CDLL(str(so))
    lib.wl_cmd_step.argtypes = [c.POINTER(State), c.c_float, c.c_float, c.c_float, c.c_bool, c.POINTER(c.c_float)]
    lib.wl_cmd_step.restype = c.c_bool
    lib.wl_cmd_reset.argtypes = [c.POINTER(State)]

    s = State()
    lib.wl_cmd_reset(c.byref(s))
    out = (c.c_float * 3)()
    ramp, filt, yaw_s, leg_s = 0.0, 0.0, 0.0, 0.09
    dt = 0.01
    alpha = -math.expm1(-dt / 0.2)
    worst = [0.0, 0.0, 0.0, 0.0]

    for i, (v, y, h, stop, reset) in enumerate(events(), 1):
        if reset:
            lib.wl_cmd_reset(c.byref(s))
            ramp, filt, yaw_s, leg_s = 0.0, 0.0, 0.0, 0.09
        v, y, h = [c.c_float(x).value for x in (v, y, h)]
        if not lib.wl_cmd_step(c.byref(s), v, y, h, stop, out):
            raise RuntimeError(i)
        leg_cur = min(0.105, max(0.085, leg_s))
        leg_tgt = min(0.105, max(0.085, h))
        next_leg = min(0.105, max(0.085, leg_cur + min(0.01 * dt, max(-0.01 * dt, leg_tgt - leg_cur))))
        eff_leg = max(leg_cur, next_leg, leg_tgt)
        vx_max, accel, stop_decel = height_envelope(eff_leg)
        vx_c = min(vx_max, max(-vx_max, v))
        cap = max(0.0, 1.8 - max(abs(vx_c), abs(filt)))
        yaw_c = min(cap, max(-cap, y))
        if stop:
            ramp = filt = 0.0
        else:
            dv = vx_c - ramp
            braking = (abs(vx_c) < abs(ramp) - 1e-6) or (vx_c * ramp < 0.0)
            lim = (stop_decel if braking else accel) * dt
            ramp += dv * min(1.0, lim / max(abs(dv), 1e-12))
            filt += alpha * (ramp - filt)
        yaw_s += min(3.5 * dt, max(-3.5 * dt, yaw_c - yaw_s))
        leg_s = next_leg

        got = [out[0], out[1], out[2], s.ramp]
        exp = [filt, yaw_s, leg_s, ramp]
        diffs = [abs(a - b) for a, b in zip(got, exp)]
        if max(diffs) >= 5e-6:
            raise ValueError((i, diffs))
        worst = [max(w, d) for w, d in zip(worst, diffs)]
    print("ticks", i, "max_abs_error", max(worst), "vx yaw leg ramp", worst)
