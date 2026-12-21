"""ctypes bridge to the exact C LMPC solver from Gary-KU/mylegwheel-lmpc.

Compiles `lmpc.c`, `lmpc_control.c`, and `lmpc_tables.c` into a cached shared library
so MuJoCo evaluates the bit-for-bit identical ADMM QP solver, tables, slew constraints,
and LQR fallback state machine that run on the STM32H723.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess

DEFAULT_LMPC_REPO = Path(os.environ.get("MYLEGWHEEL_LMPC_DIR", str(Path.home() / "mylegwheel-lmpc")))
CACHE_SO_PATH = Path(__file__).resolve().parent / "_libmylegwheel_lmpc.so"


class LmpcDebug(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("table_index", ctypes.c_uint32),
        ("cycles", ctypes.c_uint32),
        ("max_cycles", ctypes.c_uint32),
        ("solves", ctypes.c_uint32),
        ("failures", ctypes.c_uint32),
        ("primal_residual", ctypes.c_float),
        ("dual_residual", ctypes.c_float),
        ("output_nm", ctypes.c_float * 2),
        ("rho_mode", ctypes.c_uint32),
        ("budget_cycles", ctypes.c_uint32),
        ("polished", ctypes.c_uint32),
        ("rho_used", ctypes.c_float),
        ("input_length_m", ctypes.c_float),
        ("input_state", ctypes.c_float * 6),
        ("input_reference", ctypes.c_float * 6),
        ("input_limits_nm", ctypes.c_float * 2),
        ("polish_reject_reason", ctypes.c_uint32),
        ("polish_refinements", ctypes.c_uint32),
        ("input_wheel_bias_nm", ctypes.c_float),
        ("input_wheel_window_nm", ctypes.c_float * 2),
    ]


class LmpcControlDebug(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("fallback_events", ctypes.c_uint32),
        ("solver_rejections", ctypes.c_uint32),
        ("probe_attempts", ctypes.c_uint32),
        ("consecutive_good", ctypes.c_uint32),
        ("skipped_probes", ctypes.c_uint32),
        ("recoveries", ctypes.c_uint32),
        ("last_solver_status", ctypes.c_uint32),
        ("blend", ctypes.c_float),
        ("selected_nm", ctypes.c_float * 2),
        ("previous_nm", ctypes.c_float * 2),
    ]


def ensure_lmpc_shared_library(repo_dir: Path | str = DEFAULT_LMPC_REPO) -> Path:
    """Compile and cache `_libmylegwheel_lmpc.so` from the C sources if needed."""
    repo = Path(repo_dir)
    sources = [
        repo / "Control/LMPC/Src/lmpc.c",
        repo / "Control/LMPC/Src/lmpc_control.c",
        repo / "Control/LMPC/Src/lmpc_tables.c",
    ]
    includes = [
        repo / "Control/LMPC/Inc",
        repo / "Control/WheelLeg/Inc",
    ]
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(
                f"LMPC C source not found: {src}. Clone Gary-KU/mylegwheel-lmpc to {repo}."
            )

    newest_src = max(s.stat().st_mtime for s in sources)
    if CACHE_SO_PATH.exists() and CACHE_SO_PATH.stat().st_mtime >= newest_src:
        return CACHE_SO_PATH

    cmd = [
        "gcc",
        "-shared",
        "-fPIC",
        "-O3",
        "-std=c99",
        "-Wall",
        "-Wextra",
        *[f"-I{inc}" for inc in includes],
        *[str(s) for s in sources],
        "-lm",
        "-o",
        str(CACHE_SO_PATH),
    ]
    subprocess.run(cmd, check=True)
    return CACHE_SO_PATH


class LmpcCSolver:
    """Single-instance wrapper around the C LMPC solver (static workspace)."""

    def __init__(self, repo_dir: Path | str = DEFAULT_LMPC_REPO):
        so_path = ensure_lmpc_shared_library(repo_dir)
        self.lib = ctypes.CDLL(str(so_path))

        self.lib.LmpcControl_Reset.argtypes = []
        self.lib.LmpcControl_Reset.restype = None

        self.lib.LmpcControl_Applied.argtypes = [ctypes.POINTER(ctypes.c_float)]
        self.lib.LmpcControl_Applied.restype = None

        self.lib.LmpcControl_SetParkingDamping.argtypes = [ctypes.c_float]
        self.lib.LmpcControl_SetParkingDamping.restype = ctypes.c_int

        self.lib.LmpcControl_UpdateWithWheelWindow.argtypes = [
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self.lib.LmpcControl_UpdateWithWheelWindow.restype = ctypes.c_int

        self.g_lmpc = LmpcDebug.in_dll(self.lib, "g_lmpc")
        self.g_lmpc_control = LmpcControlDebug.in_dll(self.lib, "g_lmpc_control")
        self.lmpc_limit = (ctypes.c_float * 2).in_dll(self.lib, "lmpc_limit")
        self.lmpc_step = (ctypes.c_float * 2).in_dll(self.lib, "lmpc_step")

    def reset(self) -> None:
        self.lib.LmpcControl_Reset()

    def set_parking_damping(self, torque_nm: float) -> bool:
        return bool(self.lib.LmpcControl_SetParkingDamping(ctypes.c_float(torque_nm)))

    def applied(self, u_wheel_nm: float, u_tp_nm: float) -> None:
        arr = (ctypes.c_float * 2)(float(u_wheel_nm), float(u_tp_nm))
        self.lib.LmpcControl_Applied(arr)

    def update(
        self,
        length_m: float,
        state: list[float],
        reference: list[float],
        limits_nm: tuple[float, float],
        startup_blend: float = 1.0,
        period_ms: int = 5,
        wheel_bias_nm: float = 0.0,
        wheel_window_nm: tuple[float, float] | None = None,
    ) -> tuple[bool, float, float]:
        x_arr = (ctypes.c_float * 6)(*[float(v) for v in state])
        r_arr = (ctypes.c_float * 6)(*[float(v) for v in reference])
        lim_arr = (ctypes.c_float * 2)(float(limits_nm[0]), float(limits_nm[1]))
        win_arr = (
            (ctypes.c_float * 2)(float(wheel_window_nm[0]), float(wheel_window_nm[1]))
            if wheel_window_nm is not None
            else None
        )
        out_arr = (ctypes.c_float * 2)(0.0, 0.0)
        ok = self.lib.LmpcControl_UpdateWithWheelWindow(
            ctypes.c_float(length_m),
            x_arr,
            r_arr,
            lim_arr,
            ctypes.c_float(startup_blend),
            ctypes.c_uint32(period_ms),
            ctypes.c_float(wheel_bias_nm),
            win_arr,
            out_arr,
            None,
            ctypes.c_uint32(0),
        )
        return bool(ok), float(out_arr[0]), float(out_arr[1])

    def diagnostics(self) -> dict[str, float | int]:
        return {
            "lmpc_status": int(self.g_lmpc.status),
            "lmpc_iterations": int(self.g_lmpc.iterations),
            "lmpc_table_index": int(self.g_lmpc.table_index),
            "lmpc_solves": int(self.g_lmpc.solves),
            "lmpc_failures": int(self.g_lmpc.failures),
            "lmpc_primal_res": float(self.g_lmpc.primal_residual),
            "lmpc_dual_res": float(self.g_lmpc.dual_residual),
            "lmpc_mode": int(self.g_lmpc_control.mode),
            "lmpc_fallbacks": int(self.g_lmpc_control.fallback_events),
            "lmpc_rejections": int(self.g_lmpc_control.solver_rejections),
            "lmpc_recoveries": int(self.g_lmpc_control.recoveries),
        }
