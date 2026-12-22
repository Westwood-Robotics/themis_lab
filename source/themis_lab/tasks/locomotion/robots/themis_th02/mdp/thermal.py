"""Per-motor sustained load model and optional LY reflected armature."""

from __future__ import annotations
from .ankle import ParallelAnkleActuator
from . import ACTUATION_DIR
import json
import math
import re
import torch

RATINGS = json.loads(
    (ACTUATION_DIR / "motor_ratings.json").read_text(
        encoding="utf-8"
    )
)


class PeakRatedAnkle(ParallelAnkleActuator):

    def compute(self, control_action, joint_pos, joint_vel):
        result = super().compute(control_action, joint_pos, joint_vel)
        peak = RATINGS["products"]["KBMB02"]["peak_1p5s_Nm"]
        scale = peak / self.motor_torque.abs().amax(-1, keepdim=True).clamp_min(peak)
        self.motor_torque.mul_(scale)
        self.applied_effort.mul_(scale)
        self.computed_effort.copy_(self.applied_effort)
        result.joint_efforts = self.applied_effort
        return result


def load_penalty(squared_ratio, ema, dt, target=0.8, time_constant=15.0):
    """Soft sustained-load cost; short balance-recovery torques remain possible."""
    ema.lerp_(squared_ratio, -math.expm1(-dt / time_constant))
    sustained = (ema - target**2).clamp_min(0.0)
    immediate = (squared_ratio - target**2).clamp_min(0.0)
    return sustained.mean(-1) + 0.25 * sustained.amax(-1) + 0.05 * immediate.mean(-1)


class MotorThermalMonitor:

    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.groups = []
        self.names = []
        self.sources = {}
        self.dt = float(env.cfg.sim.dt)
        for key, actuator in self.robot.actuators.items():
            ankle = hasattr(actuator, "motor_torque")
            if ankle:
                names = ["ANKLE_" + label + "_" + actuator.cfg.side for label in ["IN", "OUT"]]
            else:
                names = list(actuator.joint_names)
            if any((name not in RATINGS["motors"] for name in names)):
                raise RuntimeError(f"Unrated motors in {key}: {names}")
            self.names.extend(names)
            self.sources[key] = dict(
                motors=names,
                source="nonlinear_motor_torque" if ankle else "actuator_applied_effort_estimate",
                class_type=type(actuator).__name__,
            )
            shape = (env.num_envs, len(names))
            with torch.inference_mode(False):
                group = dict(
                    names=names,
                    actuator=actuator,
                    ankle=ankle,
                    count=0,
                    square=torch.zeros(shape, device=env.device),
                    latest=torch.zeros(shape, device=env.device),
                    peak=torch.zeros(shape, device=env.device),
                    above_time=torch.zeros(shape, device=env.device),
                    max_above_time=torch.zeros(shape, device=env.device),
                )
            original = actuator.compute

            def observed(control_action, joint_pos, joint_vel, original=original, group=group):
                result = original(control_action, joint_pos, joint_vel)
                a = group["actuator"]
                tau = a.motor_torque if group["ankle"] else a.applied_effort
                group["square"].add_(tau.square())
                group["latest"].copy_(tau)
                group["peak"].copy_(torch.maximum(group["peak"], tau.abs()))
                above = tau.abs() > group["rated"]
                group["above_time"].copy_(torch.where(above, group["above_time"] + self.dt, 0.0))
                group["max_above_time"].copy_(torch.maximum(group["max_above_time"], group["above_time"]))
                group["count"] += 1
                return result

            group["rated"] = torch.tensor(
                [RATINGS["motors"][n]["rated_Nm"] for n in names], device=env.device
            )
            actuator.compute = observed
            self.groups.append(group)
        if len(self.names) != 28 or len(set(self.names)) != 28 or set(self.names) != set(RATINGS["motors"]):
            raise RuntimeError(f"Motor coverage is not exactly 28: {self.names}")
        self.rated = torch.tensor([RATINGS["motors"][n]["rated_Nm"] for n in self.names], device=env.device)
        self.kt = torch.tensor([RATINGS["motors"][n]["Kt_Nm_A"] for n in self.names], device=env.device)
        with torch.inference_mode(False):
            z = torch.zeros((env.num_envs, 28), device=env.device)
            self.ema = z.clone()
            self.total_square = z.clone()
            self.stand_square = z.clone()
            self.stand_count = z[:, 0].clone()
            self.above_count = z.clone()
            self.latest_square = z.clone()
        self.policy_steps = 0
        self.positive_steps = 0

    def advance(self):
        mean_square = torch.cat([g["square"] / max(g["count"], 1) for g in self.groups], dim=-1)
        for group in self.groups:
            group["square"].zero_()
            group["count"] = 0
        self.latest_square.copy_(mean_square)
        self.total_square.add_(mean_square)
        self.above_count.add_(mean_square > self.rated.square())
        cmd = self.env.command_manager.get_command("base_velocity")
        data = self.robot.data
        stand = (cmd[:, :2].norm(dim=-1) < 0.02) & (cmd[:, 2].abs() < 0.04)
        stand &= data.root_lin_vel_b[:, :2].norm(dim=-1) < 0.05
        stand &= data.root_ang_vel_b.norm(dim=-1) < 0.15
        stand &= self.env.episode_length_buf * float(self.env.step_dt) > 1.0
        self.stand_square.add_(mean_square * stand[:, None])
        self.stand_count.add_(stand)
        self.policy_steps += 1
        value = load_penalty(
            mean_square / self.rated.square(),
            self.ema,
            float(self.env.step_dt),
            RATINGS["target_rated_fraction"],
            RATINGS["rms_proxy_time_constant_s"],
        )
        return value

    def summary(self):
        peak = torch.cat([g["peak"] for g in self.groups], dim=-1).amax(0)
        duration = torch.cat([g["max_above_time"] for g in self.groups], dim=-1).amax(0)
        total_rms = (self.total_square.mean(0) / max(self.policy_steps, 1)).sqrt()
        stand_samples = float(self.stand_count.sum())
        stand_rms = (self.stand_square.sum(0) / max(stand_samples, 1)).sqrt()
        over = self.above_count.mean(0) / max(self.policy_steps, 1)
        ema_p95 = self.ema.sqrt().quantile(0.95, dim=0)
        values = (
            torch.stack(
                [
                    total_rms,
                    total_rms / self.kt,
                    stand_rms,
                    stand_rms / self.kt,
                    peak,
                    peak / self.kt,
                    duration,
                    over,
                    ema_p95,
                ],
                -1,
            )
            .detach()
            .cpu()
            .tolist()
        )
        fields = [
            "all_frames_RMS_Nm",
            "all_frames_estimated_RMS_A",
            "settled_zero_RMS_Nm",
            "settled_zero_estimated_RMS_A",
            "peak_Nm",
            "estimated_peak_A",
            "max_continuous_above_rated_s",
            "policy_window_above_rated_fraction",
            "ema_ratio_p95",
        ]
        return dict(
            motor_count=28,
            policy_steps=self.policy_steps,
            settled_zero_samples=stand_samples,
            current_note="torque/Kt estimate; no temperature prediction",
            non_ankle_note="implicit actuator torque is an estimate, not a force-sensor measurement",
            motors={name: dict(zip(fields, row)) for (name, row) in zip(self.names, values)},
            sources=self.sources,
        )


def install_motor_monitor(env, env_ids=None):
    if hasattr(env, "_motor_thermal"):
        raise RuntimeError("Motor monitor already installed")
    env._motor_thermal = MotorThermalMonitor(env)


def sustained_motor_load(env):
    return env._motor_thermal.advance()


REFERENCE = ACTUATION_DIR / "joint_armature.json"


def reference_joint_armature():
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    motor = reference["bear_motor_kg_m2"]
    armature = {
        joint: value
        for (joint, value) in motor.items()
        if joint.startswith(("HEAD_", "SHOULDER_", "ELBOW_", "WRIST_"))
    }
    leg_order = reference["leg_joint_order"]
    for side, leg in reference["leg_projection"].items():
        matrix = leg["joint_inertia_kg_m2"]
        for i, name in enumerate(leg_order):
            if any((abs(matrix[i][j]) > 1e-10 for j in range(len(leg_order)) if j != i)):
                raise ValueError("A coupled inertia matrix cannot be represented by diagonal armature.")
            armature[f"{name}_{side.upper()}"] = matrix[i][i]
    if len(armature) != 28 or any((not math.isfinite(value) or value <= 0 for value in armature.values())):
        raise ValueError("Expected a positive reflected inertia for all 28 THEMIS joints.")
    return armature


def apply_reference_armature(actuators):
    armature = reference_joint_armature()
    groups = {}
    covered = set()
    for name, actuator in actuators.items():
        values = {
            joint: value
            for (joint, value) in armature.items()
            if any((re.fullmatch(pattern, joint) for pattern in actuator.joint_names_expr))
        }
        if not values or covered.intersection(values):
            raise ValueError(f"Empty or overlapping LY armature group: {name}")
        groups[name] = values
        covered.update(values)
    if covered != armature.keys():
        raise ValueError(f"Incomplete LY armature coverage: {sorted(armature.keys() - covered)}")
    for name, values in groups.items():
        actuators[name].armature = values
