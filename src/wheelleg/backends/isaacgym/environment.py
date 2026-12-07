"""Isaac Gym adapter: same132 inputs and deployment execution as MuJoCo.

The imported CAD physics and compliant loop closure remain unchanged. PhysX
closure is approximate and must be checked separately from MuJoCo native loops.
"""
from copy import deepcopy
from isaacgym import gymapi, gymtorch
import torch
from wheelleg.backends.isaacgym.sensor_task import SensorWheelLegged
from wheelleg.backends.isaacgym.robot import WheelLegRobot
from wheelleg.backends.isaacgym.config_sensors import WheelLeggedDriveCfg
from wheelleg.learning.helpers import update_class_from_dict
from wheelleg.core.control.base_execution import make_execution
from wheelleg.core.control.encoder_hold import EncoderHold
from wheelleg.core.model.robot_spec import resolve_robot_spec
from wheelleg.core.observations.odometry import EncoderPositionSampler
from wheelleg.core.observations.sensors import build_sensor_frame
from wheelleg.core.rewards.standing import standing_reward


class IsaacGymBalance(SensorWheelLegged):
    def __init__(self, config, num_envs, seed, device, episode_seconds, robot=None):
        self.common_config = deepcopy(config)
        self.robot = resolve_robot_spec(robot or config.get("robot"))
        self.initial_pose_options = dict(balance_initial_com=True)
        cfg = WheelLeggedDriveCfg()
        legacy_config = {k:v for k,v in config.items() if hasattr(cfg,k)}
        # The shared execution adapter, not the legacy robot cfg, owns this option.
        legacy_config['control'] = {k:v for k,v in config['control'].items() if k not in (
            'stationary_heading_kp_nm_rad','stationary_heading_trim_cap_nm',
            'stationary_pitch_kp_nm_rad','stationary_pitch_target_rad','stationary_position_to_pitch_rad_m',
            'hip_handover_transition_s','stationary_pitch_ramp_s','stationary_pitch_lead_s')}
        update_class_from_dict(cfg, legacy_config)
        cfg.env.num_envs = num_envs
        cfg.env.episode_length_s = episode_seconds
        cfg.env.balance_initial_com = True
        cfg.seed = seed
        super().__init__(cfg, sim_device=device, headless=True)
        self.environment_config = deepcopy(config)

    def _allocate_buffers(self):
        super()._allocate_buffers()
        n, device = self.num_envs, self.device
        c, s = self.common_config['control'], self.common_config['sensors']
        self.execution = make_execution(
            self.common_config, n, self.physics_dt, device=device, robot=self.robot
        )
        if self.execution is None:
            raise ValueError("IsaacGymBalance requires a configured execution chain")
        self.hold = EncoderHold(n, device, .09, c['encoder_hold_position_kp'], c['encoder_hold_heading_kp'],
            c['encoder_hold_speed_limit'], c['encoder_hold_yaw_limit'], c['encoder_hold_height_slope'],
            c['encoder_hold_turn_reference_scale'], c['encoder_hold_gyro_heading'], self.dt)
        self.wheel_sensor = EncoderPositionSampler(n, device, s['delay_steps'], s['wheel_angle_noise_std'], s['wheel_angle_bias_std'], self.cfg.seed)
        self.start_xy = torch.zeros(n,2,device=device)

    def _reset_idx(self, ids):
        super()._reset_idx(ids)
        self.commands[ids, :3] = 0
        self.command_targets[ids, :3] = 0
        self.start_xy[ids] = self.root_states[ids,:2]

    def _observations(self, advance_history=True):
        previous_obs=self.obs_buf.clone()
        previous_slice=self.slice_obs.clone()
        ids = self.sensor_reset_pending.nonzero(as_tuple=False).flatten()
        q, v = self.dof_state[:,self.action_indices,0], self.dof_state[:,self.action_indices,1]
        if len(ids):
            truth = self._sensor_truth()
            self.sensor_sampler.reset(ids,truth)
            self.wheel_sensor.reset(ids,q[:,4:])
            self.execution.reset(ids,q,v,truth)
            self.hold.reset(ids)
            self.sensor_reset_pending[ids] = False
        if advance_history:
            self.sensor_sampler.advance(self.execution.feedback_sensors)
            self.wheel_sensor.advance(self.execution.feedback_q[:,4:])
        observed = torch.ones(self.num_envs,dtype=torch.bool,device=self.device) if advance_history else torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        observed[ids] = True
        self.hold.update(self.sensor_sampler.queue[:,-1], self.wheel_sensor.queue[:,-1],self.commands,self.command_targets,observed)
        ref=self.commands.clone()
        f,y=self.hold.corrections(self.commands,self.command_targets)
        ref[:,0]+=f;ref[:,2]+=y
        self.slice_obs=build_sensor_frame(self.sensor_sampler.sample,ref,self.actions)
        self.obs_buf=torch.cat((self.history.reshape(self.num_envs,-1),self.slice_obs),-1)
        if advance_history:
            self.history[:,:-1]=self.history[:,1:].clone()
            self.history[:,-1]=self.slice_obs
        else:
            # A partial reset must not recompute survivors' command/reference
            # frame or advance their history/estimator state.
            survivors=torch.ones(self.num_envs,dtype=torch.bool,device=self.device)
            survivors[ids]=False
            self.obs_buf[survivors]=previous_obs[survivors]
            self.slice_obs[survivors]=previous_slice[survivors]
        return self.obs_buf

    def _prepare_control(self):
        self.torques.zero_()
        control = self.common_config['control']
        heading_error = self.hold.heading_error_rad() if control.get('stationary_heading_kp_nm_rad') else None
        position_error = self.hold.position_error_m() if control.get('stationary_position_to_pitch_rad_m') else None
        self.execution.prepare(self.actions,self.sensor_sampler.sample,self.execution.feedback_q,
            self.execution.feedback_v,control,self.hip_overload_steps>=self.hip_peak_steps,
            self.command_targets,self.commands,heading_error_rad=heading_error,position_error_m=position_error)
        return torch.zeros_like(self.actions), None

    def _kinematics(self):
        super()._kinematics()
        if hasattr(self, 'execution'):
            self.geometry_valid &= self.execution.guard_mask == 0

    def _simulate_control(self, effort, targets):
        peak=torch.zeros_like(self.actions)
        saturation=torch.zeros_like(self.actions)
        overloaded=torch.zeros_like(self.actions[:,:4])
        error=torch.zeros_like(self.last_step_loop_error)
        self.speed_peak=torch.zeros_like(self.actions)
        for _ in range(self.decimation):
            active=self.execution.apply_substep(self.hip_overload_steps>=self.hip_peak_steps)
            active, over=self._limit_actuator_torques(active)
            self.torques[:,self.action_indices]=active
            peak=torch.maximum(peak,active.abs())
            saturation+=(active.abs()>=self.effective_torque_limits-1e-5).float()
            overloaded+=over.float()
            forces,moments=self.closure.compute(self.rb_states)
            self.gym.apply_rigid_body_force_tensors(self.sim,gymtorch.unwrap_tensor(forces),gymtorch.unwrap_tensor(moments),gymapi.ENV_SPACE)
            self.gym.set_dof_actuation_force_tensor(self.sim,gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim);self.gym.fetch_results(self.sim,True)
            self._refresh()
            self.speed_peak=torch.maximum(self.speed_peak,self.dof_state[:,self.action_indices,1].abs())
            if bool(self.execution.feedback_due().any()):
                self._kinematics()
                self.execution.capture_feedback(self.dof_state[:,self.action_indices,0],self.dof_state[:,self.action_indices,1],self._sensor_truth())
            else:
                self.execution.capture_feedback()
            error=torch.maximum(error,self.closure.errors(self.rb_states))
        self.last_step_loop_error.copy_(error)
        return error,peak,saturation/self.decimation,overloaded/self.decimation

    def _rewards(self, terminated):
        # The base termination mechanism consumes geometry_valid; add the
        # original wheel-speed guard without weakening any existing criterion.
        failed = terminated | (self.execution.guard_mask != 0)
        leg_error=(self._sensor_truth()[:,5:7]-self.commands[:,3:4]).square().mean(-1)
        self.reward_terms={}
        return standing_reward(torch.stack((self.pitch,self.roll),-1),self.lin_vel,self.ang_vel,
            self.root_states[:,:2]-self.start_xy,leg_error,failed)

    def _extra_step_info(self):
        info=super()._extra_step_info()
        info['rainforce']={k:v.clone() for k,v in self.execution.last.items()}
        info['rainforce']['ideal_iq_feedback_a']=self.execution.applied_iq.clone()
        info['rainforce']['simulated_iq_feedback_a']=self.execution.applied_iq.clone()
        info['balance']={
            'position':self.root_states[:,:2].clone(),
            'angles':torch.stack((self.pitch,self.roll),-1).clone(),
            'linear':self.lin_vel.clone(),'angular':self.ang_vel.clone(),'yaw':self.yaw.clone(),
            'legs':self._sensor_truth()[:,5:7].clone(),
            'loop_error':self.last_step_loop_error.max(-1).values.clone(),
            'speed_peak':self.speed_peak.clone(),
            'torque_peak':self.torques[:,self.action_indices].abs().clone(),
        }
        info['physical_failures'] = self.execution.guard_mask != 0
        return info

    def step(self, actions):
        obs,privileged,reward,done,info=WheelLegRobot.step(self,actions)
        info['physical_failures']=torch.stack(list(info['termination_reasons'].values())).any(0)
        return obs,privileged,reward,done,info

    def reset(self):
        WheelLegRobot.reset(self)
        return self.obs_buf,None

    def get_observations(self):
        return self.obs_buf,None
