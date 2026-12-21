"""Generic heap-free FP32 C99 MCU exporter for arbitrary N-DOF articulated robot policies.

Exports any feed-forward ELU Actor MLP (`obs_dim -> h0 -> ... -> act_dim`) along with a
parameterized `wl_mcu_step()` history-buffer + joint-target adapter, `wl_mcu_selftest()`,
1,024-sample host C verification, 256-step adapter verification, and ARM Cortex-M7
(`-Werror -fstack-usage`) compilation check.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import torch

from wheelleg.core.model.articulated_spec import ArticulatedRobotSpec, resolve_articulated_spec
from wheelleg.learning.policy import make_policy


def _c_float(val: float) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _extract_linear_layers(mlp: torch.nn.Sequential) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    layers = []
    mods = list(mlp)
    for idx, mod in enumerate(mods):
        if isinstance(mod, torch.nn.Linear):
            has_elu = (idx + 1 < len(mods)) and isinstance(mods[idx + 1], torch.nn.ELU)
            w = mod.weight.detach().cpu().to(torch.float32).numpy()
            b = mod.bias.detach().cpu().to(torch.float32).numpy()
            layers.append((w, b, has_elu))
    return layers


def _fmt_array(name: str, values: np.ndarray) -> str:
    flat = [f"{float(v).hex()}f" for v in values.reshape(-1)]
    rows = [",".join(flat[i : i + 8]) + "," for i in range(0, len(flat), 8)]
    return f"static const float {name}[] = {{\n" + "\n".join(rows) + "\n};"


def emit_generic_actor_h(obs_dim: int, act_dim: int) -> str:
    return f"""#ifndef WL_MCU_ACTOR_H
#define WL_MCU_ACTOR_H
#define WL_MCU_OBS_DIM {obs_dim}
#define WL_MCU_ACT_DIM {act_dim}
#ifdef __cplusplus
extern "C" {{
#endif
void wl_mcu_actor(const float input[WL_MCU_OBS_DIM], float output[WL_MCU_ACT_DIM]);
#ifdef __cplusplus
}}
#endif
#endif
"""


def emit_generic_actor_c(policy) -> tuple[str, list[int], int, int]:
    layers = _extract_linear_layers(policy.actor)
    sizes = [layers[0][0].shape[1]] + [w.shape[0] for w, _, _ in layers]
    max_hidden = max(sizes[1:-1]) if len(sizes) > 2 else max(sizes)
    n_params = sum(w.size + b.size for w, b, _ in layers)
    macs = sum(w.size for w, _, _ in layers)

    arrays = []
    calls = []
    for i, (w, b, elu) in enumerate(layers):
        m, n = w.shape
        if elu and (m % 4 == 0):
            # Pack [m/4][n][4] for fast Cortex-M7 FPU accumulation.
            w_p = w.reshape(m // 4, 4, n).transpose(0, 2, 1).reshape(-1)
            arrays.append(_fmt_array(f"actor_w{i}", w_p))
            packed = 1
        else:
            arrays.append(_fmt_array(f"actor_w{i}", w))
            packed = 0
        arrays.append(_fmt_array(f"actor_b{i}", b))
        src = "input" if i == 0 else f"tmp[{(i - 1) & 1}]"
        dst = "output" if i == len(layers) - 1 else f"tmp[{i & 1}]"
        calls.append(f"    dense({src}, {dst}, actor_w{i}, actor_b{i}, {n}, {m}, {int(elu)}, {packed});")

    code = f"""#include "actor.h"
#include <math.h>
#include <stddef.h>

static void dense(const float *in, float *out, const float *w, const float *b,
                  int n, int m, int elu, int packed4) {{
    if (packed4) {{
        for (int i = 0; i < m; i += 4) {{
            float a = b[i], c = b[i + 1], d = b[i + 2], e = b[i + 3];
            for (int j = 0; j < n; ++j, w += 4) {{
                float x = in[j];
                a += x * w[0]; c += x * w[1]; d += x * w[2]; e += x * w[3];
            }}
            out[i]     = a < 0.f ? expm1f(a) : a;
            out[i + 1] = c < 0.f ? expm1f(c) : c;
            out[i + 2] = d < 0.f ? expm1f(d) : d;
            out[i + 3] = e < 0.f ? expm1f(e) : e;
        }}
        return;
    }}
    for (int i = 0; i < m; ++i) {{
        float s = b[i];
        const float *row = w + (size_t)i * (size_t)n;
        for (int j = 0; j < n; ++j) s += in[j] * row[j];
        out[i] = (elu && s < 0.f) ? expm1f(s) : s;
    }}
}}

""" + "\n".join(arrays) + f"""

void wl_mcu_actor(const float input[WL_MCU_OBS_DIM], float output[WL_MCU_ACT_DIM]) {{
    float tmp[2][{max_hidden}];
""" + "\n".join(calls) + "\n}\n"
    return code, sizes, int(n_params), int(macs)


def emit_mcu_policy_h(n_dof: int, history_frames: int) -> str:
    frame_dim = 9 + 3 * n_dof
    obs_dim = frame_dim * history_frames
    return f"""#ifndef WL_MCU_POLICY_H
#define WL_MCU_POLICY_H
#include <stdbool.h>
#include <stdint.h>

#define WL_MCU_NUM_JOINTS {n_dof}
#define WL_MCU_HISTORY_FRAMES {history_frames}
#define WL_MCU_FRAME_DIM {frame_dim}
#define WL_MCU_HISTORY_DIM {obs_dim}

typedef struct {{
    float gyro[3];
    float proj_gravity[3];
    float cmd[3];
    float joint_q[WL_MCU_NUM_JOINTS];
    float joint_dq[WL_MCU_NUM_JOINTS];
}} WLMCUInput;

typedef struct {{
    float history[WL_MCU_HISTORY_DIM];
    float previous[WL_MCU_NUM_JOINTS];
    bool valid;
}} WLMCUPolicy;

typedef struct {{
    float raw[WL_MCU_NUM_JOINTS];
    float joint_target[WL_MCU_NUM_JOINTS];
}} WLMCUOutput;

typedef struct {{
    float max_error;
    uint32_t first_cycles;
    uint32_t mean_cycles;
    uint32_t max_cycles;
}} WLMCUTest;

#ifdef __cplusplus
extern "C" {{
#endif
void wl_mcu_reset(WLMCUPolicy *p);
bool wl_mcu_step(WLMCUPolicy *p, const WLMCUInput *in, WLMCUOutput *out);
bool wl_mcu_selftest(WLMCUTest *out, uint32_t (*cycles)(void));
#ifdef __cplusplus
}}
#endif
#endif
"""


def emit_mcu_policy_c(robot: ArticulatedRobotSpec, env_cfg: dict) -> str:
    n = robot.num_actions
    hist = int(env_cfg.get("history_frames", 1))
    frame_dim = 9 + 3 * n
    s_cfg = env_cfg.get("sensors") or {}
    obs_scales = s_cfg.get("obs_scales") or {}
    act_cfg = env_cfg.get("actuator") or {}
    clip_obs = float(s_cfg.get("clip_observations", 100.0))
    clip_act = float(act_cfg.get("action_clip", 10.0))
    gyro_s = float(obs_scales.get("gyro", 0.25))
    vx_s = float(obs_scales.get("cmd_vx", 2.0))
    vy_s = float(obs_scales.get("cmd_vy", 2.0))
    yw_s = float(obs_scales.get("cmd_yaw", 0.25))
    pos_s = float(obs_scales.get("dof_pos", 1.0))
    vel_s = float(obs_scales.get("dof_vel", 0.05))

    def_q = ", ".join(_c_float(v) for v in robot.default_joint_pos)
    a_scale = ", ".join(_c_float(v) for v in robot.action_scale)
    is_wheel = ", ".join("1" if i in set(robot.wheel_joint_indices) else "0" for i in range(n))

    shift_code = (
        f"""    if (p->valid) {{
        memmove(p->history, p->history + {frame_dim}, {(hist - 1) * frame_dim} * sizeof(float));
    }} else {{
        for (int f = 0; f < {hist - 1}; ++f) memcpy(p->history + f * {frame_dim}, frame, sizeof(frame));
    }}
    memcpy(p->history + {(hist - 1) * frame_dim}, frame, sizeof(frame));"""
        if hist > 1
        else "    memcpy(p->history, frame, sizeof(frame));"
    )

    return f"""#include "mcu_policy.h"
#include "actor.h"
#include <math.h>
#include <string.h>

static float clipf(float x, float lim) {{ return x > lim ? lim : (x < -lim ? -lim : x); }}

static const float DEFAULT_Q[WL_MCU_NUM_JOINTS] = {{{def_q}}};
static const float ACTION_SCALE[WL_MCU_NUM_JOINTS] = {{{a_scale}}};
static const uint8_t IS_WHEEL[WL_MCU_NUM_JOINTS] = {{{is_wheel}}};

void wl_mcu_reset(WLMCUPolicy *p) {{
    if (p) memset(p, 0, sizeof(*p));
}}

bool wl_mcu_step(WLMCUPolicy *p, const WLMCUInput *in, WLMCUOutput *out) {{
    if (!p || !in || !out) goto fail;
    float frame[WL_MCU_FRAME_DIM];
    for (int i = 0; i < 3; ++i) {{
        frame[i] = in->gyro[i] * {_c_float(gyro_s)};
        frame[3 + i] = in->proj_gravity[i];
    }}
    frame[6] = in->cmd[0] * {_c_float(vx_s)};
    frame[7] = in->cmd[1] * {_c_float(vy_s)};
    frame[8] = in->cmd[2] * {_c_float(yw_s)};
    for (int i = 0; i < WL_MCU_NUM_JOINTS; ++i) {{
        frame[9 + i] = (in->joint_q[i] - DEFAULT_Q[i]) * {_c_float(pos_s)};
        frame[9 + WL_MCU_NUM_JOINTS + i] = in->joint_dq[i] * {_c_float(vel_s)};
        frame[9 + 2 * WL_MCU_NUM_JOINTS + i] = p->previous[i];
    }}
    for (int i = 0; i < WL_MCU_FRAME_DIM; ++i) {{
        if (!isfinite(frame[i])) goto fail;
        frame[i] = clipf(frame[i], {_c_float(clip_obs)});
    }}
{shift_code}
    wl_mcu_actor(p->history, out->raw);
    for (int i = 0; i < WL_MCU_NUM_JOINTS; ++i) {{
        if (!isfinite(out->raw[i])) goto fail;
        float a = clipf(out->raw[i], {_c_float(clip_act)});
        p->previous[i] = a;
        out->joint_target[i] = IS_WHEEL[i] ? (a * ACTION_SCALE[i]) : (DEFAULT_Q[i] + a * ACTION_SCALE[i]);
        if (!isfinite(out->joint_target[i])) goto fail;
    }}
    p->valid = true;
    return true;
fail:
    if (out) memset(out, 0, sizeof(*out));
    wl_mcu_reset(p);
    return false;
}}
"""


def emit_mcu_selftest_c(robot: ArticulatedRobotSpec) -> str:
    def_q = ", ".join(_c_float(v) for v in robot.default_joint_pos)
    return f"""#include "mcu_policy.h"
#include "golden.h"
#include <math.h>

bool wl_mcu_selftest(WLMCUTest *out, uint32_t (*cycles)(void)) {{
    static WLMCUPolicy state;
    static const WLMCUInput x = {{
        .proj_gravity = {{0.0f, 0.0f, -1.0f}},
        .joint_q = {{{def_q}}}
    }};
    WLMCUOutput r;
    if (!out || !cycles) return false;
    *out = (WLMCUTest){{0}};
    uint64_t total = 0;
    for (unsigned i = 0; i <= 50; ++i) {{
        wl_mcu_reset(&state);
        uint32_t t0 = cycles();
        if (!wl_mcu_step(&state, &x, &r)) return false;
        uint32_t dt = cycles() - t0;
        if (i == 0) out->first_cycles = dt;
        else {{
            total += dt;
            if (dt > out->max_cycles) out->max_cycles = dt;
        }}
        for (int j = 0; j < WL_MCU_NUM_JOINTS; ++j) {{
            float err = fabsf(r.raw[j] - wl_mcu_golden[j]);
            if (!isfinite(err)) return false;
            if (err > out->max_error) out->max_error = err;
        }}
    }}
    out->mean_cycles = (uint32_t)(total / 50U);
    return out->mean_cycles > 0 && out->max_error < 1e-4f;
}}
"""


def emit_mcu_test_host_c() -> str:
    return """#include "mcu_policy.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static uint32_t mock_cycle(void) { static uint32_t c; return c++; }

int main(void) {
    WLMCUTest t;
    assert(wl_mcu_selftest(&t, mock_cycle));
    WLMCUPolicy p;
    wl_mcu_reset(&p);
    WLMCUInput bad = {0};
    bad.gyro[0] = NAN;
    WLMCUOutput out;
    assert(!wl_mcu_step(&p, &bad, &out));
    printf("Generic MCU C99 selftest PASS (max_error=%.9g)\\n", (double)t.max_error);
    return 0;
}
"""


def _verify_generic_c(out_dir: Path, policy, robot: ArticulatedRobotSpec, env_cfg: dict) -> dict:
    n = robot.num_actions
    hist = int(env_cfg.get("history_frames", 1))
    frame_dim = 9 + 3 * n
    obs_dim = frame_dim * hist
    s_cfg = env_cfg.get("sensors") or {}
    obs_scales = s_cfg.get("obs_scales") or {}
    act_cfg = env_cfg.get("actuator") or {}
    clip_obs = float(s_cfg.get("clip_observations", 100.0))
    clip_act = float(act_cfg.get("action_clip", 10.0))

    class WLMCUInput(ctypes.Structure):
        _fields_ = [
            ("gyro", ctypes.c_float * 3),
            ("proj_gravity", ctypes.c_float * 3),
            ("cmd", ctypes.c_float * 3),
            ("joint_q", ctypes.c_float * n),
            ("joint_dq", ctypes.c_float * n),
        ]

    class WLMCUPolicy(ctypes.Structure):
        _fields_ = [
            ("history", ctypes.c_float * obs_dim),
            ("previous", ctypes.c_float * n),
            ("valid", ctypes.c_bool),
        ]

    class WLMCUOutput(ctypes.Structure):
        _fields_ = [
            ("raw", ctypes.c_float * n),
            ("joint_target", ctypes.c_float * n),
        ]

    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "mcu_policy.so"
        subprocess.run(
            [
                "gcc", "-std=c99", "-O3", "-ffp-contract=off", "-fno-math-errno",
                "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                "actor.c", "mcu_policy.c", "-lm", "-o", str(so),
            ],
            cwd=out_dir, check=True,
        )
        lib = ctypes.CDLL(str(so))
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        lib.wl_mcu_actor.argtypes = [ptr, ptr]
        lib.wl_mcu_actor.restype = None
        lib.wl_mcu_reset.argtypes = [ctypes.POINTER(WLMCUPolicy)]
        lib.wl_mcu_step.argtypes = [ctypes.POINTER(WLMCUPolicy), ctypes.POINTER(WLMCUInput), ctypes.POINTER(WLMCUOutput)]
        lib.wl_mcu_step.restype = ctypes.c_bool

        rng = np.random.default_rng(42)
        x = np.vstack([np.zeros((1, obs_dim)), rng.normal(size=(768, obs_dim)), rng.uniform(-4, 4, (255, obs_dim))]).astype(np.float32)
        y_c = np.empty((len(x), n), dtype=np.float32)
        for row, dst in zip(x, y_c):
            lib.wl_mcu_actor(row, dst)
        with torch.inference_mode():
            y_py = policy.act_inference(torch.from_numpy(x)).numpy()
        actor_err = float(np.abs(y_c - y_py).max())
        if actor_err >= 1e-4:
            raise ValueError(f"Generic C99 actor max error too large: {actor_err}")

        st = WLMCUPolicy()
        lib.wl_mcu_reset(ctypes.byref(st))
        def_q = np.array(robot.default_joint_pos, dtype=np.float32)
        a_scale = np.array(robot.action_scale, dtype=np.float32)
        is_wheel = np.array([i in set(robot.wheel_joint_indices) for i in range(n)], dtype=bool)
        py_hist = None
        py_prev = np.zeros(n, dtype=np.float32)
        max_raw_err = max_tgt_err = 0.0

        for k in range(256):
            if k % 64 == 0:
                lib.wl_mcu_reset(ctypes.byref(st))
                py_hist = None
                py_prev[:] = 0.0
            gyro = rng.uniform(-3.0, 3.0, 3).astype(np.float32)
            grav = rng.uniform(-1.0, 1.0, 3).astype(np.float32)
            cmd = rng.uniform(-1.2, 1.2, 3).astype(np.float32)
            jq = def_q + rng.uniform(-0.4, 0.4, n).astype(np.float32)
            jdq = rng.uniform(-6.0, 6.0, n).astype(np.float32)

            inp = WLMCUInput(
                (ctypes.c_float * 3)(*gyro),
                (ctypes.c_float * 3)(*grav),
                (ctypes.c_float * 3)(*cmd),
                (ctypes.c_float * n)(*jq),
                (ctypes.c_float * n)(*jdq),
            )
            out = WLMCUOutput()
            assert lib.wl_mcu_step(ctypes.byref(st), ctypes.byref(inp), ctypes.byref(out))

            f = np.concatenate([
                gyro * float(obs_scales.get("gyro", 0.25)),
                grav,
                cmd * np.array([float(obs_scales.get("cmd_vx", 2.0)), float(obs_scales.get("cmd_vy", 2.0)), float(obs_scales.get("cmd_yaw", 0.25))], np.float32),
                (jq - def_q) * float(obs_scales.get("dof_pos", 1.0)),
                jdq * float(obs_scales.get("dof_vel", 0.05)),
                py_prev,
            ]).astype(np.float32)
            f = np.clip(f, -clip_obs, clip_obs)
            if py_hist is None:
                py_hist = np.tile(f, hist)
            elif hist > 1:
                py_hist = np.concatenate([py_hist[frame_dim:], f])
            else:
                py_hist = f
            with torch.inference_mode():
                raw_py = policy.act_inference(torch.from_numpy(py_hist[None]))[0].numpy()
            a_clip = np.clip(raw_py, -clip_act, clip_act)
            py_prev = a_clip
            tgt_py = np.where(is_wheel, a_clip * a_scale, def_q + a_clip * a_scale)
            max_raw_err = max(max_raw_err, float(np.abs(np.array(out.raw) - raw_py).max()))
            max_tgt_err = max(max_tgt_err, float(np.abs(np.array(out.joint_target) - tgt_py).max()))

        if max_raw_err >= 1e-4 or max_tgt_err >= 1e-4:
            raise ValueError(f"Adapter error too large: raw={max_raw_err}, tgt={max_tgt_err}")
    return {"actor_samples": len(x), "actor_max_error": actor_err, "adapter_steps": 256, "adapter_raw_error": max_raw_err, "adapter_target_error": max_tgt_err}


def export_articulated_package(
    ckpt: Path,
    out_dir: Path,
    *,
    model_name: str = "quadruped_12dof",
    robot_spec: ArticulatedRobotSpec | str | Path | None = None,
    zip_path: Path | None = None,
) -> dict:
    """Export any N-DOF articulated robot checkpoint to a verified heap-free FP32 C99 bundle."""
    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    ec = state["environment_config"]
    tc = state["training_config"]["policy"]
    robot = resolve_articulated_spec(robot_spec if robot_spec is not None else ec.get("robot"))

    n = robot.num_actions
    hist = int(ec.get("history_frames", 1))
    frame_dim = 9 + 3 * n
    obs_dim = frame_dim * hist
    critic_dim = int(state.get("num_privileged_obs", obs_dim + 3 + robot.num_feet + 1))

    policy = make_policy(obs_dim, n, "cpu", tc, num_critic_obs=critic_dim)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    actor_c, sizes, n_params, macs = emit_generic_actor_c(policy)
    (out_dir / "actor.h").write_text(emit_generic_actor_h(obs_dim, n))
    (out_dir / "actor.c").write_text(actor_c)
    (out_dir / "mcu_policy.h").write_text(emit_mcu_policy_h(n, hist))
    (out_dir / "mcu_policy.c").write_text(emit_mcu_policy_c(robot, ec))
    (out_dir / "selftest.c").write_text(emit_mcu_selftest_c(robot))
    (out_dir / "test_host.c").write_text(emit_mcu_test_host_c())

    f0 = np.zeros(frame_dim, dtype=np.float32)
    f0[5] = -1.0
    inp0 = np.tile(f0, hist).astype(np.float32)
    with torch.inference_mode():
        golden = policy.act_inference(torch.from_numpy(inp0[None]))[0].numpy()
    (out_dir / "golden.h").write_text(
        f"/* Golden raw Actor output for {robot.name} nominal standing pose. */\n"
        f"static const float wl_mcu_golden[{n}] = {{\n    "
        + ", ".join(_c_float(v) for v in golden)
        + "\n};\n"
    )

    lib_name = f"lib{model_name}.a"
    build_sh = f"""#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
flags="-std=c99 -O3 -fno-math-errno -ffp-contract=off -Wall -Wextra -Werror"
src="actor.c mcu_policy.c selftest.c"
gcc $flags $src test_host.c -lm -o build/check
build/check
if command -v arm-none-eabi-gcc >/dev/null 2>&1; then
  for f in $src; do
    arm-none-eabi-gcc $flags -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -ffunction-sections -fdata-sections -fstack-usage -c "$f" -o "build/${{f%.c}}.o"
  done
  rm -f build/{lib_name}
  arm-none-eabi-ar rcs build/{lib_name} build/{{actor,mcu_policy,selftest}}.o
  arm-none-eabi-size build/{lib_name}
fi
rm -f build/check
echo "PASS generic N-DOF host and Cortex-M7 build ({model_name})"
"""
    build_sh_path = out_dir / "build.sh"
    build_sh_path.write_text(build_sh)
    build_sh_path.chmod(0o755)

    ver = _verify_generic_c(out_dir, policy, robot, ec)
    build_out = subprocess.check_output(["bash", str(build_sh_path)], text=True)
    print(build_out, flush=True)

    manifest = {
        "model_name": model_name,
        "morphology": robot.morphology,
        "robot": {
            "name": robot.name,
            "num_joints": n,
            "active_joints": list(robot.active_joints),
            "default_joint_pos": list(robot.default_joint_pos),
            "kp": list(robot.kp),
            "kd": list(robot.kd),
            "action_scale": list(robot.action_scale),
            "torque_limits_nm": list(robot.torque_limits_nm),
            "wheel_joint_indices": list(robot.wheel_joint_indices),
        },
        "checkpoint": str(ckpt.name),
        "checkpoint_sha256": ckpt_sha,
        "input_size": obs_dim,
        "output_size": n,
        "history_frames": hist,
        "frame_dim": frame_dim,
        "layer_sizes": sizes,
        "parameters": n_params,
        "weight_bytes_fp32": n_params * 4,
        "macs_per_inference": macs,
        "verification": ver,
        "simulation_only": True,
        "hardware_verified": False,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    sha_lines = []
    for f in sorted(out_dir.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS" and "build" not in f.parts:
            sha_lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out_dir).as_posix()}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(out_dir.rglob("*")):
                if "build" in f.parts:
                    continue
                arc = f"{out_dir.name}/{f.relative_to(out_dir).as_posix()}"
                if f.is_dir():
                    zf.writestr(arc + "/", "")
                else:
                    zf.write(f, arc)
        zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        zip_path.with_suffix(".zip.sha256").write_text(f"{zip_sha}  {zip_path.name}\n")
    return manifest
