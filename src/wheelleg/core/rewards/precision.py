"""Training-only velocity/position cost, independent of runtime observations.

Both backends already expose terminal-safe truth in balance diagnostics. The
wrapper changes learning rewards only; actions, physics, resets and scoring gates
are delegated unchanged. Episode returns include the additional cost correctly.
"""
import math
import torch


class PrecisionStandingReward:
    def __init__(self, env, drift_target_m=None, settle_s=7., startup_cost=0.):
        self.env=env
        self.precision_returns=torch.zeros(env.num_envs,device=env.device)
        self.precision_lengths=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
        self.drift_target_m=drift_target_m
        if not math.isfinite(startup_cost) or startup_cost < 0 or (startup_cost and drift_target_m is None):
            raise ValueError("Startup excursion cost requires the scored drift objective")
        self.startup_cost=startup_cost
        if drift_target_m is not None:
            if not math.isfinite(drift_target_m) or drift_target_m <= 0 or not math.isfinite(settle_s) or settle_s < 0:
                raise ValueError("Precision training needs a positive drift target and finite settling time")
            self.settle_steps=math.ceil(settle_s/env.dt-1e-9)
            self.scored_x=torch.zeros_like(self.precision_returns)
            self.scored_yaw=torch.zeros_like(self.precision_returns)
            self.scored_ready=torch.zeros_like(self.precision_returns,dtype=torch.bool)

    def __getattr__(self, name):
        return getattr(self.env,name)

    def reset(self):
        self.precision_returns.zero_();self.precision_lengths.zero_()
        if self.drift_target_m is not None:
            self.scored_ready.zero_()
        return self.env.reset()

    def step(self, actions):
        if self.drift_target_m is None or self.startup_cost:
            reference=getattr(self.env,'stand_start_xy',None)
            if reference is None:reference=self.env.start_xy
            reference=reference.clone()
        obs,privileged,reward,done,info=self.env.step(actions)
        d=info['balance']
        self.precision_lengths+=1
        if self.drift_target_m is None:
            velocity_cost=.5*(d['linear'][:,:2]/.02).square().sum(-1).clamp(max=25.)
            position_cost=.25*((d['position']-reference)/.05).square().sum(-1).clamp(max=25.)
            cost=.1*(velocity_cost+position_cost)
        else:
            # Use the same start-of-scoring reference as acceptance. This is
            # training-only truth, never part of the actor observations.
            x,yaw,vx=d['position'][:,0],d['yaw'],d['linear'][:,0]
            finite=torch.isfinite(x)&torch.isfinite(yaw)&torch.isfinite(vx)
            acquire=(self.precision_lengths>=self.settle_steps)&~self.scored_ready&finite&~done
            self.scored_x[acquire]=x[acquire]
            self.scored_yaw[acquire]=yaw[acquire]
            self.scored_ready|=acquire
            scoring=self.scored_ready&finite
            dx=torch.where(scoring,x-self.scored_x,0.).abs()
            yaw_error=torch.where(scoring,yaw-self.scored_yaw,0.)
            yaw_error=torch.atan2(yaw_error.sin(),yaw_error.cos())
            z=dx/self.drift_target_m
            huber=torch.where(z<=1,.5*z.square(),z-.5).clamp(max=5.)
            scored_vx=torch.where(scoring,vx,0.)
            cost=.18*huber+.03*(scored_vx/.02).square().clamp(max=4.)+.02*(yaw_error/.1).square().clamp(max=4.)
            if self.startup_cost:
                starting=(self.precision_lengths<=self.settle_steps)&finite
                start_dx=torch.where(starting,x-reference[:,0],0.).abs()
                z=start_dx/.04
                cost+=self.startup_cost*torch.where(z<=1.,.5*z.square(),z-.5).clamp(max=5.)
                info['standing_startup_excursion_m']=start_dx
            info['standing_forward_drift_m']=dx
            info['standing_drift_scoring']=scoring
        reward=reward-cost
        self.precision_returns+=reward
        info['standing_precision_cost']=cost
        if bool(done.any()):
            info['episode']=dict(info.get('episode',{}),
                length=self.precision_lengths[done].float().mean(),
                reward=self.precision_returns[done].mean())
            self.precision_returns[done]=0;self.precision_lengths[done]=0
            if self.drift_target_m is not None:
                self.scored_ready[done]=False
        return obs,privileged,reward,done,info

    def close(self):
        self.env.close()


class DriftRolloutMetrics:
    """Live training diagnostics; not an independent acceptance result."""
    def reset(self):
        self.peak=None
        self.samples=None
        self.startup_peak=None

    def update(self, observations, rewards, dones, infos):
        peak=infos['standing_forward_drift_m'].max()
        samples=infos['standing_drift_scoring'].sum()
        self.peak=peak if self.peak is None else torch.maximum(self.peak,peak)
        self.samples=samples if self.samples is None else self.samples+samples
        if 'standing_startup_excursion_m' in infos:
            peak=infos['standing_startup_excursion_m'].max()
            self.startup_peak=peak if self.startup_peak is None else torch.maximum(self.startup_peak,peak)

    def compute(self, num_steps):
        result={'Train/scored_forward_peak_m':float(self.peak),
                'Train/scored_drift_samples':int(self.samples)}
        if self.startup_peak is not None:
            result['Train/startup_forward_peak_m']=float(self.startup_peak)
        return result

    def console_summary(self):
        startup=(f'boot_dx_peak={float(self.startup_peak)*100:.2f}cm '
                 if self.startup_peak is not None and float(self.startup_peak)>0 else '')
        scored=f'dx_peak={float(self.peak)*100:.2f}cm ' if int(self.samples) else 'dx_peak=settling '
        return startup+scored
