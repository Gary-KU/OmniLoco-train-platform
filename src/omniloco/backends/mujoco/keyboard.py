"""Hold-to-drive keyboard and GLFW viewer for MuJoCo.

Polling GLFW retains release/focus information, so releasing keys stops the
request. Sensor/controller code stays in environment.py.
"""

import copy
import math
import time
import numpy as np
import glfw
import mujoco


# Strictly visual-only robot finish presets: (rgba, (specular, shininess, reflectance, emission)).
_VISUAL_FINISHES = (
    ("base_link", (0.22, 0.25, 0.30, 1.0), (0.48, 0.55, 0.05, 0.0)),
    ("Link1", (0.62, 0.66, 0.72, 1.0), (0.62, 0.68, 0.08, 0.0)),
    ("Link2", (0.14, 0.40, 0.68, 1.0), (0.48, 0.54, 0.05, 0.0)),
    ("lun", (0.14, 0.15, 0.17, 1.0), (0.16, 0.20, 0.01, 0.0)),
)


def apply_preview_visuals(model):
    """Return a visual-only styled copy of ``model`` plus per-geom finish params.

    Never modifies physics, collision masks, XML assets, or the caller's model.
    """
    styled = copy.deepcopy(model)
    bodies_with_visual = {
        int(styled.geom_bodyid[i])
        for i in range(styled.ngeom)
        if styled.geom_bodyid[i] > 0 and styled.geom_group[i] == 1
    }
    finishes = {}
    for i in range(styled.ngeom):
        body = int(styled.geom_bodyid[i])
        name = mujoco.mj_id2name(styled, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        is_collider = styled.geom_contype[i] != 0 or styled.geom_conaffinity[i] != 0
        # Hide duplicate robot collision hulls so they stop Z-fighting with visual meshes.
        if body in bodies_with_visual and styled.geom_group[i] == 0 and is_collider:
            styled.geom_group[i] = 3
            continue
        if body > 0 and styled.geom_group[i] == 1:
            for token, rgba, finish in _VISUAL_FINISHES:
                if token in name:
                    styled.geom_matid[i] = -1
                    styled.geom_rgba[i] = rgba
                    finishes[i] = finish
                    break
        elif body == 0 and name.startswith("vis_"):
            if "tick" in name:
                styled.geom_rgba[i] = (0.34, 0.40, 0.48, 0.42)
            else:
                styled.geom_rgba[i] = (0.20, 0.48, 0.78, 0.58)

    # Studio lighting & tighter shadow frustum tailored to a ~0.22 m wheel-leg robot.
    styled.vis.headlight.ambient[:] = (0.20, 0.22, 0.26)
    styled.vis.headlight.diffuse[:] = (0.20, 0.22, 0.25)
    styled.vis.headlight.specular[:] = (0.03, 0.03, 0.03)
    styled.vis.global_.fovy = 38.0
    styled.vis.quality.shadowsize = max(int(styled.vis.quality.shadowsize), 4096)
    styled.vis.quality.offsamples = max(int(styled.vis.quality.offsamples), 8)
    styled.vis.map.znear = 0.01
    styled.vis.map.zfar = 40.0
    styled.vis.map.fogstart = 0.45
    styled.vis.map.fogend = 1.6
    styled.vis.rgba.haze[:] = (0.78, 0.84, 0.90, 1.0)
    if styled.stat.extent > 0:
        styled.vis.map.shadowclip = min(float(styled.vis.map.shadowclip), 1.0 / float(styled.stat.extent))

    for i in range(styled.nmat):
        name = mujoco.mj_id2name(styled, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if name == "grid_mat":
            # Multiply bright checker texture down so it does not blow out to pure white.
            styled.mat_rgba[i] = (0.58, 0.62, 0.67, 1.0)
            styled.mat_reflectance[i] = 0.12
            styled.mat_specular[i] = 0.14
            styled.mat_shininess[i] = 0.22

    for i in range(styled.nlight):
        name = mujoco.mj_id2name(styled, mujoco.mjtObj.mjOBJ_LIGHT, i) or ""
        if name == "key_light":
            styled.light_diffuse[i] = (0.76, 0.74, 0.70)
            styled.light_specular[i] = (0.36, 0.36, 0.34)
            styled.light_ambient[i] = (0.04, 0.04, 0.05)
            styled.light_castshadow[i] = 1
        elif name == "fill_light":
            styled.light_diffuse[i] = (0.22, 0.28, 0.36)
            styled.light_specular[i] = (0.06, 0.08, 0.12)
    return styled, finishes


def apply_scene_finishes(scene, finishes):
    """Apply specular/shininess/reflectance/emission overrides to updated scene geoms."""
    if not finishes:
        return
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    for k in range(scene.ngeom):
        g = scene.geoms[k]
        if g.objtype == geom_type:
            finish = finishes.get(int(g.objid))
            if finish is not None:
                g.specular, g.shininess, g.reflectance, g.emission = finish


class KeyboardCommands:
    def __init__(
        self,
        speed=1.0,
        turn_speed=1.0,
        leg_range=(0.08, 0.10),
        leg_rate=0.01,
        initial_height=None,
    ):
        self.speed = speed
        self.turn_speed = turn_speed
        self.leg_range = leg_range
        self.leg_rate = leg_rate
        self.initial_height = (
            leg_range[0] if initial_height is None else float(initial_height)
        )
        if not leg_range[0] <= self.initial_height <= leg_range[1]:
            raise ValueError("initial_height must be within leg_range")
        self.height = self.initial_height
        self.reset_down = False

    def update(self, pressed, dt, focused=True):
        """Pure command mapping; R is edge-triggered, velocity keys require hold."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        keys = set(pressed) if focused else set()
        reset = "R" in keys and not self.reset_down
        self.reset_down = "R" in keys
        if reset:
            self.height = self.initial_height
        if reset or "SPACE" in keys:
            return [0.0, 0.0, 0.0, self.height], reset
        vx = self.speed * (int("UP" in keys) - int("DOWN" in keys))
        yaw = self.turn_speed * (int("LEFT" in keys) - int("RIGHT" in keys))
        self.height = float(
            np.clip(
                self.height
                + self.leg_rate * dt * (int("E" in keys) - int("Q" in keys)),
                *self.leg_range
            )
        )
        return [vx, 0.0, yaw, self.height], False


class KeyboardViewer:
    """Small main-thread viewer: release events are available via GLFW polling."""

    KEYS = {
        "UP": glfw.KEY_UP,
        "DOWN": glfw.KEY_DOWN,
        "LEFT": glfw.KEY_LEFT,
        "RIGHT": glfw.KEY_RIGHT,
        "Q": glfw.KEY_Q,
        "E": glfw.KEY_E,
        "SPACE": glfw.KEY_SPACE,
        "R": glfw.KEY_R,
    }

    def __init__(self, model, data, fps=120.0):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed; check DISPLAY")
        title = "WheelLeg MuJoCo | arrows: drive | Q/E: leg | SPACE: stop | R: reset"
        self.window = None
        for samples in (8, 4, 0):
            glfw.default_window_hints()
            glfw.window_hint(glfw.SAMPLES, samples)
            self.window = glfw.create_window(1280, 720, title, None, None)
            if self.window:
                break
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Cannot open MuJoCo window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.model, self._finishes = apply_preview_visuals(model)
        self.data = data
        self.fps = float(fps)
        self.frame_interval = 0.0 if self.fps <= 0.0 else 1.0 / self.fps
        self.scene = mujoco.MjvScene(self.model, maxgeom=10000)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        self.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
        self.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 1
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 0.65
        self.camera.azimuth = 135
        self.camera.elevation = -17
        self._base_id = self.model.body("base_link").id
        self._key_light_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light"
        )
        self._lookat_initialized = False
        self.last_render = 0.0
        self.last_cursor = (0.0, 0.0)
        self._fps_ema = self.fps if self.fps > 0.0 else 120.0
        glfw.set_scroll_callback(self.window, self._scroll)
        glfw.set_cursor_pos_callback(self.window, self._mouse)

    def _scroll(self, window, x, y):
        self.camera.distance = max(
            0.15, min(5.0, self.camera.distance * math.exp(-0.1 * y))
        )

    def _mouse(self, window, x, y):
        oldx, oldy = self.last_cursor
        self.last_cursor = (x, y)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= 0.3 * (x - oldx)
            self.camera.elevation = max(
                -89, min(0, self.camera.elevation - 0.3 * (y - oldy))
            )

    def keys(self):
        glfw.poll_events()
        focus = bool(glfw.get_window_attrib(self.window, glfw.FOCUSED))
        return {
            name
            for name, key in self.KEYS.items()
            if glfw.get_key(self.window, key) == glfw.PRESS
        }, focus

    def is_running(self):
        return not glfw.window_should_close(self.window)

    def sync(self, command=None, *, hud=""):
        now = time.perf_counter()
        dt_frame = now - self.last_render
        if self.frame_interval > 0.0 and dt_frame < self.frame_interval:
            return False
        if self.last_render > 0.0 and dt_frame > 1e-6:
            self._fps_ema = 0.9 * self._fps_ema + 0.1 * (1.0 / dt_frame)
        dt_cam = 0.0 if self.last_render <= 0.0 else min(max(dt_frame, 1e-4), 0.1)
        self.last_render = now
        target_pos = self.data.xpos[self._base_id]
        jumped = np.linalg.norm(target_pos - self.camera.lookat) > 0.5
        if not self._lookat_initialized or dt_cam <= 0.0 or jumped:
            self.camera.lookat[:] = target_pos
            self._lookat_initialized = True
        else:
            alpha_xy = -math.expm1(-dt_cam / 0.06)
            alpha_z = -math.expm1(-dt_cam / 0.12)
            self.camera.lookat[0] += alpha_xy * (target_pos[0] - self.camera.lookat[0])
            self.camera.lookat[1] += alpha_xy * (target_pos[1] - self.camera.lookat[1])
            self.camera.lookat[2] += alpha_z * (target_pos[2] - self.camera.lookat[2])
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.option,
            None,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        if self._key_light_id >= 0:
            for k in range(self.scene.nlight):
                if self.scene.lights[k].id == self._key_light_id:
                    self.scene.lights[k].pos[:] = (
                        target_pos[0] + 1.0,
                        target_pos[1] - 1.5,
                        target_pos[2] + 3.0,
                    )
                    break
        apply_scene_finishes(self.scene, self._finishes)
        w, h = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjr_render(viewport, self.scene, self.context)
        text = f"Hold arrows: drive/turn | Q/E: leg | Space: stop | R: reset | {self._fps_ema:.0f} FPS"
        if command is not None:
            text += "\nvx %.2f m/s  yaw %.2f rad/s  leg %.1f cm" % (
                command[0],
                command[2],
                command[3] * 100,
            )
        if hud:
            text += "\n" + hud
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            viewport,
            text,
            "",
            self.context,
        )
        glfw.swap_buffers(self.window)
        return True

    def close(self):
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()
