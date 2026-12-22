"""Standing effort shaping without adding an actuator torque cap.

The cost uses requested motor torque BEFORE existing motor-current saturation.
Applied RMS remains a separate diagnostic. None of these values predict temperature.
"""
import json
import math
import torch
from .ankle import ParallelAnkleActuator


def effort_cost(requested_mean_square, ema, dt, rated=6.0, fraction=0.8, time_constant=2.0):
    """Normalized excess requested mean-square effort; brief peaks are not hard-clipped."""
    ema.lerp_(requested_mean_square / rated**2, -math.expm1(-dt / time_constant))
    excess = (ema - fraction**2).clamp_min(0.0)
    return excess.mean(-1) + 0.25 * excess.amax(-1)


def worst_motor_cost(normalized_mean_square, fraction=0.8):
    """Prioritize the most loaded motor, without requiring equal left/right torque.

    At equal motor loads its scale matches the original mean + .25 max cost.
    Unlike the two-ankle average, reducing three motors cannot hide a large
    increase in the fourth. This is a reward only, never an actuator limiter.
    """
    excess = (normalized_mean_square - fraction**2).clamp_min(0.0)
    return excess.amax(-1) + 0.25 * excess.mean(-1)


class StandingEffortAnkle(ParallelAnkleActuator):
    """Same controller and limits as the parent; only observes pre/post-limit effort."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        shape = (self._num_envs, 2)
        self.request_square = torch.zeros(shape, device=self._device)
        self.applied_square = torch.zeros_like(self.request_square)
        self.samples = torch.zeros((self._num_envs, 1), device=self._device)
        self.request_ema = torch.zeros_like(self.request_square)
        self.applied_ema = torch.zeros_like(self.request_square)
        self.zero_age = torch.zeros(self._num_envs, device=self._device)
        self.invalid_samples = torch.zeros_like(self.zero_age)

    def reset(self, env_ids):
        super().reset(env_ids)
        if hasattr(self, "request_square"):
            for key in ("request_square", "applied_square", "samples", "request_ema",
                        "applied_ema", "zero_age", "invalid_samples"):
                getattr(self, key)[env_ids] = 0

    def observe_requested_effort(self, diag, valid):
        # No control values are changed. Invalid states retain the original fallback
        # controller's effort and are reported separately, never treated as zero effort.
        request = torch.where(valid[:, None], diag["requested_motor_torque"], diag["motor_torque"])
        self.request_square.add_(request.square())
        self.applied_square.add_(diag["motor_torque"].square())
        self.samples.add_(1)
        self.invalid_samples.add_(~valid)

    def consume(self, zero_command, dt):
        requested = self.request_square / self.samples.clamp_min(1)
        applied = self.applied_square / self.samples.clamp_min(1)
        self.applied_ema.lerp_(applied, -math.expm1(-dt / 2.0))
        self.request_square.zero_()
        self.applied_square.zero_()
        self.samples.zero_()
        self.zero_age.copy_(torch.where(zero_command, self.zero_age + dt, 0.0))
        cost = effort_cost(requested, self.request_ema, dt)
        # Gate by command/time, NOT measured speed: moving deliberately must not
        # turn off the cost. Existing stability rewards still require it to stand.
        return cost * (self.zero_age >= 1.0)


def stand_ankle_requested_effort(env):
    cmd = env.command_manager.get_command("base_velocity")
    zero = (cmd[:, :2].norm(dim=-1) < 0.02) & (cmd[:, 2].abs() < 0.04)
    ankles = [a for a in env.scene["robot"].actuators.values() if isinstance(a, StandingEffortAnkle)]
    if len(ankles) != 2:
        raise RuntimeError("Expected both instrumented ankles")
    return torch.stack([a.consume(zero, float(env.step_dt)) for a in ankles], -1).mean(-1)


def stand_ankle_requested_effort_worst(env):
    """Same samples, EMA and zero-command gate; change only the motor reduction."""
    cmd = env.command_manager.get_command("base_velocity")
    zero = (cmd[:, :2].norm(dim=-1) < 0.02) & (cmd[:, 2].abs() < 0.04)
    ankles = [a for a in env.scene["robot"].actuators.values() if isinstance(a, StandingEffortAnkle)]
    if len(ankles) != 2:
        raise RuntimeError("Expected both instrumented ankles")
    for a in ankles:
        a.consume(zero, float(env.step_dt))
    cost = worst_motor_cost(torch.cat([a.request_ema for a in ankles], -1))
    gate = (ankles[0].zero_age >= 1.0) & (ankles[1].zero_age >= 1.0)
    return cost * gate


def log_effort(env, run, writer, iteration):
    data = {}
    action = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    for a in robot.actuators.values():
        if not isinstance(a, StandingEffortAnkle):
            continue
        mask = a.zero_age >= 1.0
        row = {"zero_command_samples": int(mask.sum()),
               "invalid_physics_samples": float(a.invalid_samples.sum()),
               "current_limit_A": a.motor_cfg["current_limit_A"],
               "joint_effort_limit_sim": a.cfg.effort_limit_sim}
        if bool(mask.any()):
            kt = a.motor_cfg["torque_constant_Nm_per_A"]
            # request_ema stores (tau / rated)^2; applied_ema stores tau^2.
            # Convert both to Nm before printing or comparing them.
            for name, value in (("requested", 6.0 * a.request_ema.sqrt()), ("applied", a.applied_ema.sqrt())):
                rms = value[mask].square().mean(0).sqrt()
                row[name + "_EMA2s_RMS_Nm"] = rms.tolist()
                row[name + "_estimated_RMS_A"] = (rms / kt).tolist()
                if writer is not None:
                    for j, v in enumerate((rms / kt).tolist()):
                        writer.add_scalar(f"StandingEffort/{a.cfg.side}/{name}_motor{j}_RMS_A", v, iteration)
            ids = [robot.joint_names.index(f"ANKLE_{axis}_{a.cfg.side}") for axis in ("PITCH", "ROLL")]
            row["raw_goal_abs_p95_rad"] = action.unclipped_targets[mask][:, ids].abs().quantile(.95, dim=0).tolist()
            row["actual_q_mean_rad"] = robot.data.joint_pos[mask][:, ids].mean(0).tolist()
        data[a.cfg.side] = row
    if not data:
        raise RuntimeError("No standing effort diagnostics")
    (run / f"stand_effort_{iteration}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
