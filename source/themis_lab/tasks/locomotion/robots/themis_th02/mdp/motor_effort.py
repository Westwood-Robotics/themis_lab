"""Per-motor peak envelope and soft rated-effort cost, inspired by UFO RPO.

Keep existing drive Kt/PD/inertia. Official ratings are not drive calibration.
Requests are observed before clipping; applied currents are logged separately.
"""
import json
import math
import torch
from . import ACTUATION_DIR
from .stand_effort import StandingEffortAnkle

CONTRACT = json.loads((ACTUATION_DIR/'motor_effort_contract.json').read_text(encoding='utf-8'))


def rated_excess_cost(instant_excess, normalized_rms_square):
    """Brief overload stays possible; sustained overload adds a separate cost."""
    sustained = (normalized_rms_square.clamp_min(0).sqrt()-1.0).clamp_min(0).square()
    return instant_excess.sum(-1) + sustained.sum(-1) + 0.5*sustained.amax(-1)


def sustained_mean_cost(instant_excess, normalized_rms_square):
    """Gentle exploration cost, with the worst sustained motor retained explicitly.

    Normalize across 28 motors instead of copying a summed cost/weight from
    another robot. Short overload contributes little; sustained overload
    remains costly even at zero mechanical power while holding position.
    """
    sustained = (normalized_rms_square.clamp_min(0).sqrt()-1.0).clamp_min(0).square()
    return 0.05*instant_excess.mean(-1) + sustained.mean(-1) + 0.5*sustained.amax(-1)


class RatedEffortAnkle(StandingEffortAnkle):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg,*args,**kwargs)
        limit = CONTRACT['motors']['ANKLE_IN_'+cfg.side]['hard_motor_limit_Nm']
        kt = self.motor_cfg['torque_constant_Nm_per_A']
        self.motor_cfg['current_limit_A'] = min(self.motor_cfg['current_limit_A'],limit/kt)
        self.requested_motor_torque = torch.zeros_like(self.motor_torque)

    def reset(self, env_ids):
        super().reset(env_ids)
        if hasattr(self,'requested_motor_torque'):
            self.requested_motor_torque[env_ids] = 0

    def observe_requested_effort(self, diag, valid):
        self.requested_motor_torque.copy_(torch.where(valid[:,None],diag['requested_motor_torque'],diag['motor_torque']))


class MotorEffortMonitor:
    def __init__(self, env):
        self.groups, self.names = [], []
        self.env = env
        for key,a in env.scene['robot'].actuators.items():
            ankle = isinstance(a,RatedEffortAnkle)
            names = ['ANKLE_'+m+'_'+a.cfg.side for m in ('IN','OUT')] if ankle else list(a.joint_names)
            ratings = [CONTRACT['motors'][n] for n in names]
            shape = (env.num_envs,len(names))
            g = dict(actuator=a,ankle=ankle,names=names,count=0,
                     rated=torch.tensor([r['rated_Nm'] for r in ratings],device=env.device),
                     kt=torch.tensor([r['Kt_Nm_A'] for r in ratings],device=env.device))
            with torch.inference_mode(False):
                for field in ('request_square','applied_square','excess','request_peak','applied_peak'):
                    g[field] = torch.zeros(shape,device=env.device)
            original = a.compute
            def observed(control_action,joint_pos,joint_vel,original=original,g=g):
                result = original(control_action,joint_pos,joint_vel)
                a = g['actuator']
                requested = a.requested_motor_torque if g['ankle'] else a.computed_effort
                applied = a.motor_torque if g['ankle'] else a.applied_effort
                g['request_square'].add_(requested.square())
                g['applied_square'].add_(applied.square())
                g['excess'].add_((requested.abs()/g['rated']-1).clamp_min(0).square())
                g['request_peak'].copy_(torch.maximum(g['request_peak'],requested.abs()))
                g['applied_peak'].copy_(torch.maximum(g['applied_peak'],applied.abs()))
                g['count'] += 1
                return result
            a.compute = observed
            self.names.extend(names)
            self.groups.append(g)
        if len(self.names)!=28 or set(self.names)!=set(CONTRACT['motors']):
            raise RuntimeError('Expected exactly 28 rated motors')
        self.ankle_ids = [self.names.index(f'ANKLE_{motor}_{side}')
                          for side in ('L', 'R') for motor in ('IN', 'OUT')]
        self.rated = torch.cat([g['rated'] for g in self.groups])
        self.kt = torch.cat([g['kt'] for g in self.groups])
        with torch.inference_mode(False):
            self.ema = torch.zeros((env.num_envs,28),device=env.device)
            self.applied_ema = torch.zeros_like(self.ema)
            self.zero_age = torch.zeros(env.num_envs,device=env.device)
        self.steps = 0

    def advance(self):
        request = torch.cat([g['request_square']/max(g['count'],1) for g in self.groups],-1)
        applied = torch.cat([g['applied_square']/max(g['count'],1) for g in self.groups],-1)
        instant = torch.cat([g['excess']/max(g['count'],1) for g in self.groups],-1)
        for g in self.groups:
            for field in ('request_square','applied_square','excess'):
                g[field].zero_()
            g['count'] = 0
        reset = self.env.episode_length_buf <= 1
        self.ema[reset] = 0
        self.applied_ema[reset] = 0
        dt = float(self.env.step_dt)
        alpha = -math.expm1(-dt/CONTRACT['rms_proxy_time_constant_s'])
        self.ema.lerp_(request/self.rated.square(),alpha)
        self.applied_ema.lerp_(applied,alpha)
        cmd = self.env.command_manager.get_command('base_velocity')
        zero = (cmd[:,:2].norm(dim=-1)<.02)&(cmd[:,2].abs()<.04)
        self.zero_age.copy_(torch.where(zero & ~reset,self.zero_age+dt,0))
        self.steps += 1
        # No measured-speed/contact gate: continuing to step cannot turn it off.
        if getattr(self,'cost_mode','sum') == 'sustained_mean':
            return sustained_mean_cost(instant,self.ema)
        return rated_excess_cost(instant,self.ema)

    def summary(self):
        mask = self.zero_age >= 1.0
        req = self.ema*self.rated.square()
        fields = dict(requested_EMA2s_RMS_A=req.mean(0).sqrt()/self.kt,
                      applied_EMA2s_RMS_A=self.applied_ema.mean(0).sqrt()/self.kt,
                      requested_peak_A=torch.cat([g['request_peak'] for g in self.groups],-1).amax(0)/self.kt,
                      applied_peak_A=torch.cat([g['applied_peak'] for g in self.groups],-1).amax(0)/self.kt)
        if bool(mask.any()):
            fields['zero_command_requested_EMA2s_RMS_A']=req[mask].mean(0).sqrt()/self.kt
            fields['zero_command_applied_EMA2s_RMS_A']=self.applied_ema[mask].mean(0).sqrt()/self.kt
        rows={n:{} for n in self.names}
        for key,tensor in fields.items():
            for n,v in zip(self.names,tensor.detach().cpu().tolist()):
                rows[n][key]=v
        return dict(policy_steps=self.steps,zero_command_environments=int(mask.sum()),motors=rows,
                    note='Torque/Kt current estimates. 2 s RMS proxy is not a thermal model; non-ankle implicit PD torque is an estimate.')


def install_motor_effort(env,env_ids,cost_mode='sum'):
    if hasattr(env,'_motor_effort'):
        raise RuntimeError('Motor effort monitor already installed')
    if cost_mode not in ('sum','sustained_mean'):
        raise ValueError(f'Unknown motor effort cost mode: {cost_mode}')
    env._motor_effort=MotorEffortMonitor(env)
    env._motor_effort.cost_mode=cost_mode


def motor_rated_effort(env):
    return env._motor_effort.advance()


def quiet_score(ankle_ms, zero_age, linear, angular, gravity):
    """Bounded bonus for standing still with low requested per-motor RMS."""
    ratio = ankle_ms.clamp_min(0).sqrt()
    # Give the busiest motor extra weight. No incentive to push below 80% rated.
    excess = (ratio - 0.8).clamp_min(0).square()
    load = 0.5 * (excess.mean(-1) + excess.amax(-1))
    speed = (linear[:, :2] / 0.06).square().sum(-1)
    rotation = (angular / 0.3).square().sum(-1)
    tilt = (gravity[:, :2] / 0.12).square().sum(-1)
    return (zero_age - 1.0).clamp(0, 1) * torch.exp(-speed - rotation - tilt) / (1 + load)


def quiet_ankle_bonus(env):
    # Registered after motor_rated_effort. Never advance or reset its buffers here.
    monitor = env._motor_effort
    data = env.scene['robot'].data
    return quiet_score(monitor.ema[:, monitor.ankle_ids], monitor.zero_age,
                       data.root_lin_vel_b, data.root_ang_vel_b, data.projected_gravity_b)


def zero_command_settle(env, roll_deadzone=0.10, pitch_deadzone=0.05, grace_s=0.6):
    """Zero-command settling cost; no new joint limit or walking-time filter.

    The 2999 real trial kept sending raw ankle Roll goals around +/-2 rad while
    the command interface clipped them to +/-0.30. Penalize that request only
    near balance; recovery can still use Roll. Base motion/tilt cost remains
    active during recovery so continued motion cannot turn the entire term off.
    Allow a final braking step before ramping in over the next 0.8 seconds.
    The separate motor effort monitor handles sustained load, including at dq=0.
    """
    monitor = env._motor_effort
    data = env.scene['robot'].data
    action = env.action_manager.get_term('joint_pos')
    if not hasattr(env, '_quiet_roll_ids'):
        env._quiet_roll_ids = [action._joint_names.index('ANKLE_ROLL_'+s) for s in 'LR']
    raw_roll = action.unclipped_targets[:, env._quiet_roll_ids]
    # Smooth L1 keeps badly disturbed samples from dominating a PPO batch.
    def huber(value):
        value = value.abs()
        return torch.where(value <= 1., 0.5*value.square(), value-0.5)

    velocity = huber(data.root_lin_vel_b[:, :2]/0.08).sum(-1)
    yaw = huber(data.root_ang_vel_b[:, 2]/0.30)
    # Gravity's body-X component encodes pitch; leave a small posture deadzone.
    pitch = torch.asin(data.projected_gravity_b[:, 0].clamp(-1., 1.)).abs()
    lean = huber((pitch-pitch_deadzone).clamp_min(0.)/0.10)
    balanced = ((data.projected_gravity_b[:, :2].norm(dim=-1) < 0.12)
                & (data.root_ang_vel_b.norm(dim=-1) < 0.8)
                & (data.root_lin_vel_b[:, :2].norm(dim=-1) < 0.20))
    roll = huber((raw_roll.abs()-roll_deadzone).clamp_min(0.)/0.20).sum(-1)
    age = ((monitor.zero_age-grace_s)/0.8).clamp(0., 1.)
    return age*(velocity+yaw+lean+0.1*roll*balanced)
