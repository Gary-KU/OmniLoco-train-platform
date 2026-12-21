"""PhysX training for the shared spatial sensor, execution and reward task."""
from isaacgym import gymapi, gymtorch
import numpy as np
import torch

from omniloco.backends.isaacgym.robot import WheelLegRobot
from omniloco.backends.spatial_task import SpatialTask
from omniloco.backends.randomization import validate_model_randomization
from omniloco.core.constants import TERMINATION_LOOP_ERROR
from omniloco.core.model.constraints import quat_rotate_inverse
from omniloco.core.model.geometry import asset_fingerprint


class PhysXPlant(WheelLegRobot):
    """Tree URDF with compliant closure. PhysX properties are set before prepare_sim."""
    initial_pose_options = dict(balance_initial_com=True)

    def __init__(self, config, n, seed, device):
        self.domain = config.get('domain_randomization') or {}
        self.friction = config.get('friction_randomization') or {}
        validate_model_randomization(config)
        if set(self.friction) - {'wheel_ground_friction'}:
            raise ValueError('Unsupported PhysX joint friction randomization')
        self.rng = np.random.default_rng(seed + 1009)
        self.features = []
        sim = config['sim']
        super().__init__(num_envs=n, sim_device=device, seed=seed, physics_dt=sim['dt'],
            control_dt=sim['dt'] * config['control']['decimation'],
            physics_solver=sim['physics_solver'], physics_threads=sim['physics_threads'],
            initial_leg_length=config['env']['initial_leg_length'], spacing=config['env']['spacing'],
            allow_approximate_loop=True)
        self.qi_tensor = self.action_indices
        self.plant_metadata = dict(backend='isaacgym', physics_dt=self.physics_dt,
            closure='compliant_urdf', randomization='fixed_per_world_at_creation',
            nworld=n, solver=self.physics_solver)
        self.peak_gap = torch.zeros(n, device=device)

    def _configure_spatial_plant(self, i, env, actor):
        dr = self.domain if i or self.domain.get('randomize_env0') else {}
        offsets = [self.rng.uniform(*dr.get('base_com_'+k+'_range_m', (0.,0.))) for k in 'xyz']
        mass = self.rng.uniform(*dr.get('base_mass_scale_range', (1.,1.)))
        inertia = self.rng.uniform(*dr.get('base_inertia_scale_range', (1.,1.)))
        props = self.gym.get_actor_rigid_body_properties(env, actor)
        base = props[0]
        base.mass *= mass
        base.invMass = 1. / base.mass
        for key,delta in zip('xyz',offsets):
            setattr(base.com,key,getattr(base.com,key)+delta)
            for mat,scale in ((base.inertia,mass*inertia),(base.invInertia,1./(mass*inertia))):
                row = getattr(mat,key)
                row.x *= scale
                row.y *= scale
                row.z *= scale
        self.gym.set_actor_rigid_body_properties(env,actor,props,False)
        friction = self.rng.uniform(*self.friction.get('wheel_ground_friction',(1.,1.)))
        shapes = self.gym.get_actor_rigid_shape_properties(env,actor)
        ranges = self.gym.get_actor_rigid_body_shape_indices(env,actor)
        for name in ('L_lun','R_lun'):
            span = ranges[self.body_names.index(name)]
            for shape in shapes[span.start:span.start+span.count]:
                shape.friction = friction
        self.gym.set_actor_rigid_shape_properties(env,actor,shapes)
        self.features.append([mass,*offsets,inertia,friction,0.,0.])

    @property
    def qpos(self):
        return torch.cat((self.root_states[:,:7],self.dof_state[:,:,0]),1)

    @property
    def qvel(self):
        return torch.cat((self.root_states[:,7:],self.dof_state[:,:,1]),1)

    @property
    def xpos(self):
        return self.root_states[:,None,:3]

    @property
    def xquat(self):
        return self.root_states[:,None,3:7].roll(1,dims=-1)

    def joints(self):
        state = self.dof_state[:,self.action_indices]
        return state[:,:,0],state[:,:,1]

    def root_velocities(self):
        q = self.root_states[:,3:7]
        angular,linear = self.root_states[:,10:13],self.root_states[:,7:10]
        return torch.cat((angular,linear),1),torch.cat((
            quat_rotate_inverse(q,angular),quat_rotate_inverse(q,linear)),1)

    def physical(self):
        x,y,z,w = self.root_states[:,3:7].unbind(-1)
        pitch = torch.asin((2*(w*y-z*x)).clamp(-1.,1.))
        roll = torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
        return torch.stack((pitch,roll),1),self.root_velocities()[1]

    def reset(self, ids=None, initial_qpos=None, initial_qvel=None):
        if ids is None:
            return super().reset()
        self._reset_idx(ids)
        self.peak_gap[ids] = 0.

    def forward(self):
        # State tensors refresh after each simulate, reset writes them directly.
        pass

    def step(self, torque):
        if getattr(self, 'recording', False):
            self._record_forces(torque)
            return
        self._write_forces(torque)
        self.simulate()
        self.measure_gap()

    def _write_forces(self, torque):
        self.torques[:,self.action_indices] = torque
        self.forces,self.moments = self.closure.compute(self.rb_states)

    def simulate(self):
        forces,moments = self.forces,self.moments
        self.gym.apply_rigid_body_force_tensors(self.sim,gymtorch.unwrap_tensor(forces),
            gymtorch.unwrap_tensor(moments),gymapi.ENV_SPACE)
        self.gym.set_dof_actuation_force_tensor(self.sim,gymtorch.unwrap_tensor(self.torques))
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim,True)
        self._refresh()

    def measure_gap(self):
        torch.maximum(self.peak_gap,self.closure.errors(self.rb_states).amax(-1),out=self.peak_gap)

    def _record_forces(self, torque):
        self._write_forces(torque)
        self._end_graph()
        self.blocks.append((self.graph,self.forces,self.moments))
        self._begin_graph()
        self.measure_gap()

    def _begin_graph(self):
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()

    def _end_graph(self):
        self.graph.capture_end()

    def record(self, integrate):
        # Gym owns its internal streams. Capture only PyTorch work between
        # simulate calls and replay on the SDK-facing stream in original order.
        self.blocks = []
        self.recording = True
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            self._begin_graph()
            integrate()
            self._end_graph()
        self.recording = False
        self.plant_metadata['torch_graph_blocks'] = len(self.blocks)

    def replay(self):
        for graph,self.forces,self.moments in self.blocks:
            graph.replay()
            self.simulate()
        self.graph.replay()

    def closure_failure(self):
        return ~torch.isfinite(self.peak_gap) | (self.peak_gap > TERMINATION_LOOP_ERROR)


class IsaacSpatialTraining(SpatialTask):
    """Share task logic, with no MuJoCo dependency in the Gym interpreter."""
    def _make_physics(self, config, num_envs, device, terrain):
        if asset_fingerprint(self.robot) != asset_fingerprint() or config.get('high_speed_rolling_start_fraction'):
            raise ValueError('PhysX spatial adapter requires the standard robot and settled starts')
        self.physics = PhysXPlant(config,num_envs,self.seed,device)
        self.physics.metadata = self.physics.plant_metadata
        self.base = 0
        self.asset_fingerprint = self.physics.asset_fingerprint

    def _initial_state(self):
        self.initial_qpos = self.physics.default_dof_pos
        self.initial_qvel = torch.zeros_like(self.initial_qpos)

    def _loop_sites(self):
        # The closure constraints are allocated by WheelLegRobot.
        pass

    def _loop_gap(self):
        return self.physics.peak_gap.clone()  # Keep terminal diagnostics after reset_ids.

    def _configure_model_randomization(self):
        self._domain_critic = torch.tensor(self.physics.features,device=self.device,dtype=torch.float32)

    def _randomize_models(self, ids):
        # PhysX GPU mass/inertia are fixed per world, not resampled after prepare_sim.
        pass

    def _capture_execution_graph(self):
        self._graph_enabled = False
        super()._capture_execution_graph()

    def _integrate(self):
        self.physics.peak_gap.zero_()
        self._warmup = getattr(self, '_warmup', 0) + 1
        if self._warmup <= 3:
            return super()._integrate()
        if not hasattr(self.physics, 'blocks'):
            self.physics.record(super()._integrate)
        self.physics.replay()
