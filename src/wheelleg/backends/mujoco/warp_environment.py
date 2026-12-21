"""Native MuJoCo Warp plant hooks for the shared spatial task."""
import torch

from wheelleg.backends.spatial_task import SpatialTask, integer_ticks
from wheelleg.backends.mujoco.model_randomization import HostModelRandomizer
from wheelleg.core.control.commands import height_adaptive_envelope


class MujocoWarpWheelLeg(SpatialTask):
    def _prepare_terrain(self):
        from . import mixed_terrain
        self.mix = mixed_terrain
        self.mix.prepare(self)

    def _place_terrain(self, ids):
        if hasattr(self, "ledge") and self.mix is not None:
            self.mix.place(self, ids)

    def _draw_coupled_targets(self, ids, sampled, *, previous_vx=None):
        if getattr(self, "training", False) and hasattr(self, "ledge"):
            from .coupled import draw
            out_s = draw(self, ids, sampled, previous_vx is None, previous_vx=previous_vx)
            if getattr(self, "v3_slew", None) is not None:
                eff_l = torch.maximum(self.commands[ids, 3], out_s[:, 3])
                vmax, _, _ = height_adaptive_envelope(eff_l, self.v3_slew.envelope)
                out_s[:, 0] = torch.clamp(out_s[:, 0], -vmax, vmax)
                cap = (self.v3_slew.yaw_cap_max - out_s[:, 0].abs()).clamp_min(0.0)
                out_s[:, 2] = torch.clamp(out_s[:, 2], -cap, cap)
            return out_s
        return None
    def _make_physics(self, config, num_envs, device, terrain):
        from wheelleg.backends.mujoco.warp_physics import WarpPhysics
        self.physics = WarpPhysics(self.robot, config, num_envs, device=device, terrain=terrain)
        self.model, self.models, self.base = self.physics.host_model, self.physics.models, self.physics.base
        self.qi, self.vi = self.physics.qi, self.physics.vi

    def _initial_state(self):
        initial = self.model.qpos0.copy()
        initial[:3] = self.initial_pose['root_position']
        quat = self.initial_pose['root_quaternion_xyzw']
        initial[3:7] = [quat[3], quat[0], quat[1], quat[2]]
        for name, value in self.initial_pose['joint_positions'].items():
            initial[self.model.joint(name).qposadr[0]] = value
        self.initial_qpos = torch.as_tensor(initial, device=self.device, dtype=self.physics.qpos.dtype)
        self.initial_qvel = torch.zeros(self.model.nv, device=self.device, dtype=self.physics.qvel.dtype)

    def _loop_sites(self):
        pairs = [(self.model.site(c['name'] + '_0_' + str(i)).id,
                  self.model.site(c['name'] + '_1_' + str(i)).id)
                 for c in self.metadata['constraints'] for i in (0, 1)]
        self.loop_site_a = torch.tensor([p[0] for p in pairs], device=self.device, dtype=torch.long)
        self.loop_site_b = torch.tensor([p[1] for p in pairs], device=self.device, dtype=torch.long)

    def _loop_gap(self):
        return torch.linalg.vector_norm(self.physics.site_xpos[:, self.loop_site_a]
            - self.physics.site_xpos[:, self.loop_site_b], dim=-1).amax(-1)

    def _capture_execution_graph(self):
        self.execution.enable_graph_safe()
        self._graph_can_groups = self.execution.can_groups
        if self._graph_enabled:
            # Recording does not launch the graph or consume a control tick.
            with self.physics._stream_scope():
                self._execution_graph = torch.cuda.CUDAGraph()
                self.physics.recording_execution_graph = True
                try:
                    with torch.cuda.graph(self._execution_graph, stream=self.physics.torch_stream):
                        # Warp must register this externally owned capture for
                        # its conditional solver nodes and allocation lifetimes.
                        with self.physics.wp.ScopedCapture(stream=self.physics.warp_stream,
                                external=True, capture_mode=self.physics.wp.CaptureMode.GLOBAL):
                            self._integrate()
                finally:
                    self.physics.recording_execution_graph = False
        self.physics.metadata['execution_graph'] = self._execution_graph is not None

    def sampled_friction(self):
        """Reset-time model parameters for reproducible GPU evaluation reports."""
        return self.model_randomizer.sampled_friction(self.models)

    def _configure_model_randomization(self):
        self.model_randomizer = HostModelRandomizer(self.model, self.robot, self.vi,
            self.base, self.config, self.seed)
        self.friction_ranges = self.model_randomizer.friction
        self.domain_rand = self.model_randomizer.domain
        self.friction_contact_geoms = self.model_randomizer.contact_geoms
        self._domain_critic = torch.as_tensor(self.model_randomizer.privileged_features(self.models),
            device=self.device)

    def _randomize_models(self, ids):
        if not self.friction_ranges and not self.domain_rand:
            return
        recompute = self.model_randomizer.randomize(self.models, ids.detach().cpu().tolist())
        self.physics.sync_models(ids, recompute_constants=recompute)
        self._domain_critic.copy_(torch.as_tensor(self.model_randomizer.privileged_features(self.models),
            device=self.device))
