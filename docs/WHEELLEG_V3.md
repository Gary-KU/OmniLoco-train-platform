# WheelLeg V3 — 1 kHz Sim2Real Locomotion, Dead-Beat Cruise & STM32H723 C99 Deployment

`wheelleg_v3` is the real-robot-aligned 100 Hz policy + 1 kHz inner-loop release for the 1.454 kg five-bar wheel-legged robot (STM32H723 + 6× CAN-FD FOC actuators).

> **Safety Notice**: Pre-trained weights and exported C99 bundles are simulation-verified (`simulation_only: true`, `hardware_verified: false`). Before ground operation, run `wl_selftest`, verify motor directions, and test tilt/overspeed faults on a current-limited bench stand (see `exports/wheelleg_v3/h7_c99/SAFETY.md`).

---

## 1. Key Engineering Improvements

1. **Zero-Rocking Dead-Beat Cruise (`11×` disturbance reduction)**:
   - Standard RL balance policies with low pitch stiffness exhibit a lightly damped (~1.38 Hz, $\zeta \approx 0.08$) forward pitch-velocity rocking mode after curbs, steps, or floor seams.
   - `omniloco.workflows.v3.distill` distills a smooth speed-gated Lorentzian pitch-stiffness residual directly into the pure Actor MLP weights (Encoder frozen, unchanged C99 ABI):
     $$\Delta a_w = k_p \cdot \frac{v_{\text{cmd}}^4}{v_{\text{cmd}}^4 + v_0^4} \cdot \frac{\theta - \theta_0(v_{\text{cmd}})}{1 + \left(\frac{\theta - \theta_0(v_{\text{cmd}})}{s}\right)^2}$$
   - The 4th-order Butterworth speed gate (`v0 = 0.14 m/s`) keeps zero DC bias during standing and $\pm 12\text{ mm}$ CoM parking (`DriveLocks` retains full authority), while the Lorentzian rolloff (`s = 0.16 rad`) avoids wheel overspeed during $\pm 15^\circ$ cold-start recovery.
2. **Exact Left/Right Mirror Symmetry (`< 0.07 mm / < 0.03°`)**:
   - Two-sided differentiable mirror-consistency loss on both Encoder (`3D` body velocity latent `[+vx, -vy, +vz]`) and Actor (`6D` raw action `[-rf, -rh, -lf, -lh, +rw, +lw]`) in `src/omniloco/learning/mirror_symmetry.py`, verified against five-bar forward kinematics in `tests/test_wheelleg_v3_contracts.py`.
3. **Height-Adaptive Speed & Braking Safety Envelope (`HeightAdaptiveSlew` / `cmd_slew.c`)**:
   - Limits normal leg extension to `[0.085, 0.105] m` (reserving `>= 5 mm` downward compliance margin) with piecewise-linear envelope:
     - `L <= 0.090 m`: `|vx_max| = 0.70 m/s`, `accel = 0.38 m/s²`, `stop_decel = 0.50 m/s²`
     - `L = 0.100 m`: `|vx_max| = 0.66 m/s`, `accel = 0.36 m/s²`, `stop_decel = 0.40 m/s²`
     - `L = 0.105 m`: `|vx_max| = 0.48 m/s`, `accel = 0.32 m/s²`, `stop_decel = 0.32 m/s²`
   - Followed by a `tau = 0.20 s` first-order low-pass filter; verified to `< 1.5e-6` parity between C99 `cmd_slew.c` and PyTorch `HeightAdaptiveSlew` across 6,000 ticks.
4. **Hardware-Aligned 1 kHz Sensor & Actuator Pipeline**:
   - 1 kHz BMI088 gyroscope 85 Hz anti-aliasing LPF (`tau = 0.001872 s`), 150 Hz hip PLL (`tau = 0.0015 s`), 25 Hz wheel observation LPF (`tau = 0.0063662 s`), 1.5 ms FOC current loop + 1–2 ms CAN-FD transport delay, and updated 1.454 kg (272 g battery) CAD inertia & CoM.

---

## 2. Benchmark Summary (`exports/wheelleg_v3/policy.pt`)

| Benchmark | Metric | Requirement | `wheelleg_v3` Result |
| --- | --- | --- | --- |
| **B1: Mirror Symmetry** | Open-loop / Closed-loop L-R delta | `< 1.0 mm / < 0.5°` | **`0.014 mm / 0.013°`** (OL), **`0.066 mm / 0.024°`** (CL) |
| **B2: Steady Cruise Ripple** | `0.30 / 0.50 / 0.65 m/s` (`L=90,100 mm`) | `< 0.08 m/s` & `< 2.0°` | Clean **`0.0003 m/s / 0.11°`**, Noisy **`0.0074 m/s / 0.83°`** |
| **B2B: Anti-Rocking Damping** | Mid-cruise impulse (`+0.15 m/s, +1.2 rad/s`) | `< 2.0°` & `< 0.8 s` | **`1.21°`**, **`0.0148 m/s`**, **`0.56 s`** settle (`11×` lower) |
| **B2B: Up 10 mm → Down 20 mm** | Post-step pitch & velocity ringing | `< 2.5°` | **`0.82° / 2.05°`**, **`0.011–0.018 m/s`** |
| **B3: High-Leg `0.105 m` Braking** | 12 trials (`±10 mm` CoM, `1.35–1.65 kg`, `μ=0.5–0.9`) | `12/12`, `< 16°`, `< 30 rad/s` | **`12/12` PASS** (`maxP = 9.38°`, `maxW = 17.89 rad/s`) |
| **116-Case Terrain Suite (1.45 kg)** | Flat, curves, ±15° cold start, 5/10 mm up, 20/30/40 mm down | Zero heat derate | **`102/116`** (`flat 16/16, u5 12/12, u10 12/12, d20 12/12, d30 12/12, c15 8/8, heat 0`) |
| **80 s Parking (`0 / ±12 mm` CoM)** | Survival & zero heat derate | 12/12 alive | `12/12` alive, `8/12` full lock (`0 mm` drift `< 0.7 cm`), `heat 0` |

---

## 3. STM32H723 1 kHz Hardware Inner-Loop Contract

- **Network (100 Hz, FP32, heap-free C99)**:
  - Encoder: `125 -> 128 -> 64 -> 3` (ELU), 5-frame history (`oldest..latest`), 25 dims/frame.
  - Actor: `28 -> 128 -> 64 -> 32 -> 6` (ELU), `38,825` params (`155.3 KB`), `38,400` MACs/step.
  - Cortex-M7 worst-case call-chain stack (`-fstack-usage`): **`2,440 B`** (recommend FreeRTOS task stack `>= 4096 B`).
- **Locked 1 kHz Inner Loop (`dt = 0.001 s`)**:
  - **Hips (4×)**: `Kp = 1.6 Nm/rad`, `Kd = 0.015`, `Kd_diff = 0.015`, `F_support = 6.35 N/leg`, `hip_action_scale = 0.35 rad`, `Kt = 0.23 Nm/A`, `|Iq| <= 2.3 A`, `200 A/s` current slew, `tau_damping = 0.0015 s`.
  - **Wheels (2×)**: `wheel_scale = 10.0 rad/s`, `yaw_ff = 3.42`, `Kv = 0.010 ~ 0.0108 Nm/(rad/s)`, `tau_cap = 0.140 Nm` (`common_first`), `Kt = 0.07643 Nm/A`, `R = 0.0325 m`, `wl_soft_limit(30 -> 36 rad/s)` on 150 Hz PLL wheel rate, `40 rad/s` overspeed guard.

---

## 4. Quick Commands

```bash
# 1. Interactive 3D native MuJoCo keyboard preview (W/S/A/D, Q/E leg height, 1-4 gears, R reset)
./manage.sh drive --mass-kg 1.45 --up-mm 10 --down-mm 20 --edge-angle 0

# 2. Run WheelLeg V3 real-robot acceptance benchmarks on GPU
./manage.sh eval-v3 --checkpoint exports/wheelleg_v3/policy.pt --report logs/eval_v3.json

# 3. Train / fine-tune WheelLeg V3 (declarative recipe: configs/experiments/wheelleg_v3.json)
./manage.sh train-v3 --checkpoint exports/wheelleg_v3/policy.pt --iterations 150

# 4. Distill dead-beat pitch stiffness into pure Actor MLP weights
./manage.sh distill-v3 --checkpoint <base_model.pt> --output logs/wheelleg_v3/model_deadbeat.pt

# 5. Export & verify STM32H723 FP32 C99 bundle (1,281-sample host C + ARM Cortex-M7 -Werror)
./manage.sh export-v3 --checkpoint exports/wheelleg_v3/policy.pt

# 6. Build & run standalone C99 tests inside the exported bundle
cd exports/wheelleg_v3/h7_c99 && ./build.sh && python3 test_slew.py
```
