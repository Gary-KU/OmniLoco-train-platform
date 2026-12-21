"""Single-world preview only. Native MuJoCo contacts, CUDA control and sensor graphs."""
import numpy as np
import torch
import mujoco


def approaching_wall(wall, wheels, quat, requested, speed, ramp):
    """Preview-only stopping envelope for the known 30–40 mm vertical face."""
    nx,ny,offset=wall
    w,x,y,z=quat
    toward=nx*(1-2*(y*y+z*z))+ny*2*(x*y+w*z)
    if toward*requested<=0:
        return False
    v=max(0.,toward*speed,toward*ramp)
    # Wheel radius, stand-off, response margin and 2.5 m/s² command stop.
    limit=.067+.22*v+v*v/5.
    return any(-.02<=offset-nx*px-ny*py<=limit and abs(nx*py-ny*px)<1.035
               for px,py in wheels)


class StallGuard:
    """Pitch-based detection is forward only. Reverse clears the forward latch.
    An explicit wall contact via block() can latch either travel direction.
    """
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.elapsed = 0.
        self.latched = False
        self.direction = 1.

    def block(self, requested):
        self.latched = True
        self.direction = 1. if requested>0 else -1.

    def update(self, target, speed, pitch, dt):
        if not self.enabled or target[0]*self.direction <= 0:
            self.reset()
        elif not self.latched and speed < .25*target[0] and pitch < -.06:
            self.elapsed += dt
            self.latched |= self.elapsed >= .4-1e-8
        else:
            self.elapsed = 0.
        # Leave the usual command slew and stop deceleration in charge.
        if self.latched:
            target[0] = target[2] = 0.
        return target


class SingleWorld:
    """One native physics tick per 0.1 ms, no skipped feedback or motor updates."""
    def __init__(self, e):
        assert not e.training and e.num_envs==1 and e.spatial
        assert (e.substeps,e.feedback_substeps,e.substeps_per_exec)==(100,10,20)
        if (not e.c.get('policy_only_wheels') or e.parking_pitch_trim or e.drive_velocity_reference
                or e.release_signal_observation or e._segment_heading is not None or e._segment_position is not None):
            raise ValueError('Unsupported outer loop in native preview. Use --preview warp.')
        self.e=e
        self.m=e.models[0]
        self.d=mujoco.MjData(self.m)
        self.fields=['qpos','qvel','xpos','xquat','cvel','subtree_com','site_xpos']
        size=sum(getattr(self.d,n).size for n in self.fields)
        self.cpu=torch.empty(size,dtype=torch.float32,pin_memory=True)
        self.state=self.cpu.to(e.device)
        self.parts=[]
        i=0
        for name in self.fields:
            src=getattr(self.d,name)
            self.parts.append((self.cpu.numpy()[i:i+src.size].reshape(src.shape),src))
            i+=src.size
        self.tau=torch.empty((10,6),device=e.device)
        self.host_tau=torch.empty((10,6),pin_memory=True)
        self.rates=np.empty((101,6),np.float32)
        self.graphs=[]
        self.history=torch.empty((100,6),device=e.device)
        self.velocity=torch.empty((101,6),device=e.device)
        with e.physics._stream_scope():
            for k in range(11):
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=e.physics.torch_stream):
                    self.block(k)
                self.graphs.append(graph)
        e._execution_graph=self
        e.physics.metadata.update(backend='native_preview_cuda_control',cpu_step_fallback=True)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m,self.d)
        self.d.qpos[:]=self.e.physics.qpos[0].cpu().numpy()
        self.d.qvel[:]=self.e.physics.qvel[0].cpu().numpy()
        mujoco.mj_forward(self.m,self.d)

    def block(self,k):
        e=self.e
        if k:
            i=0
            for name in self.fields:
                dst=getattr(e.physics,name)
                dst.copy_(self.state[i:i+dst.numel()].view_as(dst))
                i+=dst.numel()
            q,v=e.joints()
            e.execution.capture_feedback(q,v,e.truth())
            e.sensor.advance(e.execution.feedback_sensors,e._sensor_noise[k-1])
            e.spatial_sensor.advance(e._spatial_auxiliary(),e._spatial_noise[k-1])
        if k==10:
            e.last_speed_peak.copy_(self.velocity[:-1].abs().amax(0,keepdim=True))
            e.last_torque_peak.copy_(self.history.abs().amax(0,keepdim=True))
            e.last_regen_j.copy_((-self.history*self.velocity[:-1]).clamp_min(0).sum(0,keepdim=True)*e.physics_dt)
            e._wheel_samples[0].copy_(self.velocity[1:,4:]*e._wheel_signs)
            return
        if k%2==0:
            e.execution.prepare(e.actions,e.sensor.sample,e.execution.feedback_q,e.execution.feedback_v,
                e.c,e.budget>=e.robot.hip_peak_duration_s,e.targets,e.commands,
                heading_error_rad=e._segment_heading,position_error_m=e._segment_position)
        for j in range(10):
            tick=k*10+j
            self.tau[j].copy_(e.execution.apply_substep(e.budget>=e.robot.hip_peak_duration_s)[0])
            iq=e.execution.applied_iq
            estimate=iq[:,:4]*e.execution.contract.config.hip_kt_nm_a
            e.budget.add_((estimate.abs()>e.robot.hip_continuous_nm)*e.physics_dt)
            e._current_samples[:,tick].copy_(iq)
            if j<9:e.execution.capture_feedback()
        self.history[k*10:k*10+10].copy_(self.tau)

    def replay(self):
        d,m,vi=self.d,self.m,self.e.vi
        self.rates[0]=d.qvel[vi]
        for k in range(10):
            self.graphs[k].replay()
            self.host_tau.copy_(self.tau)
            for j,tau in enumerate(self.host_tau.numpy()):
                d.qfrc_applied[vi]=tau
                mujoco.mj_step(m,d)
                self.rates[10*k+j+1]=d.qvel[vi]
            mujoco.mj_forward(m,d)
            for dst,src in self.parts:dst[:]=src
            self.state.copy_(self.cpu,non_blocking=True)
        self.velocity.copy_(torch.from_numpy(self.rates))
        self.graphs[-1].replay()

    def drive_step(self,actions):
        """The deployment-only path omits training metrics, rewards and Critic."""
        from omniloco.core.control.commands import slew_commands
        from omniloco.core.observations.spatial import build_spatial_frame
        e=self.e
        if not torch.isfinite(actions).all():
            raise ValueError('Non-finite policy output')
        e.raw_actions.copy_(actions)
        e.actions.copy_(e._clip_actions(actions))
        e._sensor_noise.copy_(e.sensor.sample_noise(e.feedback_samples_per_policy))
        e._spatial_noise.copy_(e.spatial_sensor.sample_noise(e.feedback_samples_per_policy))
        with e.physics._stream_scope():
            self.replay()
        e.wheel_sensor.advance(e.execution.feedback_q[:, 4:])
        cfg=e.config['commands']
        slew = getattr(e, 'preview_slew', slew_commands)
        e.commands.copy_(slew(e.commands,e.targets,e.dt,cfg['linear_acceleration'],
            cfg['yaw_acceleration'],cfg['leg_length_rate'],
            linear_stop_with_yaw=cfg.get('linear_stop_with_yaw', False),
            linear_stop_deceleration=cfg.get('linear_stop_deceleration'),
            reverse_stop_deceleration=cfg.get('reverse_stop_deceleration')))
        frame=build_spatial_frame(e.sensor.sample,e.spatial_sensor.sample,e.commands,e.actions,
            e._nominal_hips,e._wheel_signs,clip_observations=e.clip_observations)
        e.obs=e.spatial_history.advance(frame)
        angles,vel=e.physical()
        finite=torch.isfinite(e.physics.qpos).all(1)&torch.isfinite(e.physics.qvel).all(1)
        finite &= torch.isfinite(angles).all(1)&torch.isfinite(e.obs).all(1)
        tilt=.35 if e.config.get('balance_training') else .7
        reasons=dict(pitch=angles[:,0].abs()>e.config.get('termination_pitch_rad',tilt),
                     roll=angles[:,1].abs()>e.config.get('termination_roll_rad',tilt),
            nonfinite=~finite,execution_guard=e.execution.guard_mask!=0)
        if hasattr(e.physics,'closure_failure'):
            reasons['loop_closure']=e.physics.closure_failure()
        e.episode_length_buf+=1
        timeout=e.episode_length_buf>=e.max_episode_length
        info=dict(termination_reasons=reasons,time_outs=timeout,
            balance=dict(linear=vel[:,3:],angular=vel[:,:3],angles=angles),
            rainforce=dict(forward_wheel_substeps_rad_s=e._wheel_samples,
                           hip_overload_ms=e.execution.contract.hip_overload_ms))
        return timeout | torch.stack(list(reasons.values())).any(0),info
