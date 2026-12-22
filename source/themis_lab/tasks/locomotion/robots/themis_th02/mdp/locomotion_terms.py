"""Locomotion rewards, observations, commands and training curricula."""

from __future__ import annotations

import math
import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.events import push_by_setting_velocity

from ..symmetry import mirror_joints
from .ankle_math import measured_q_dq_from_actual_nosync
from .commands import ThemisVelocityCommand
from .events import VENDOR_STANCE, factory_sole_height, reset_from_ref
from .motor_effort import RatedEffortAnkle
from .rewards import KNEE_CLIP, sole_height

# 8 zero-variance or hard-zeroed joints excluded from AMP discriminator inputs.
EXCLUDED_DISC_JOINTS = frozenset({
    "HEAD_YAW",
    "HEAD_PITCH",
    "ELBOW_YAW_L",
    "ELBOW_YAW_R",
    "WRIST_PITCH_L",
    "WRIST_PITCH_R",
    "WRIST_YAW_L",
    "WRIST_YAW_R",
})

ANG_VEL_REFLECTION = (-1.0, 1.0, -1.0)
QUAT_REFLECTION = (1.0, -1.0, 1.0, -1.0)
LIN_VEL_REFLECTION = (1.0, -1.0, 1.0)
LEVEL_ROOT_QUAT = (1.0, 0.0, 0.0, 0.0)


class FastRatedEffortAnkle(RatedEffortAnkle):
    """RatedEffortAnkle with zero-host-sync GPU training math enabled."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._nosync_training = True


class FrictionWeakAnkle(FastRatedEffortAnkle):
    """FastRatedEffortAnkle with per-episode joint Coulomb friction & viscous damping DR.

    Simulates real parallel-ankle linkage friction/stiction on top of weak-ankle kp/kd DR.
    """

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        with torch.inference_mode(False):
            self.coulomb_friction = torch.zeros(self._num_envs, 2, device=self._device)
            self.viscous_damping = torch.zeros(self._num_envs, 2, device=self._device)

    def compute(self, control_action, joint_pos, joint_vel):
        out = super().compute(control_action, joint_pos, joint_vel)
        ids = self.order
        dq = joint_vel[:, ids]
        # Smooth tanh Coulomb stiction/friction + extra viscous drag opposing joint velocity.
        fric = self.coulomb_friction * torch.tanh(dq / 0.08) + self.viscous_damping * dq
        self.applied_effort[:, ids] = self.applied_effort[:, ids] - fric
        self.computed_effort.copy_(self.applied_effort)
        out.joint_efforts = self.applied_effort
        return out


# ---------------------------------------------------------------------------
# Schedule helper (10,000 PPO updates)
# ---------------------------------------------------------------------------

def _locomotion_update(env) -> float:
    return env.common_step_counter / 24.0 + float(getattr(env.cfg, "_locomotion_schedule_offset", 0.0))


def locomotion_schedule(update: float) -> dict[str, float]:
    def ramp(start: float, end: float) -> float:
        return min(1.0, max(0.0, (update - start) / (end - start)))

    return {
        "lin_x_neg": 0.40 + 0.20 * ramp(1000.0, 4500.0),   # 0.40 -> 0.60 m/s
        "lin_x_pos": 0.50 + 0.30 * ramp(1000.0, 4500.0),   # 0.50 -> 0.80 m/s
        "ang_z": 0.50 + 0.30 * ramp(1000.0, 4500.0),       # 0.50 -> 0.80 rad/s
        "stop": 0.25 + 0.20 * ramp(1500.0, 5000.0),        # 0.25 -> 0.45
        "stand": 0.12 + 0.06 * ramp(1500.0, 5000.0),       # 0.12 -> 0.18
        "factory": 0.20 + 0.15 * ramp(1500.0, 4500.0),     # 0.20 -> 0.35
        # Combined push intensity: gentle early, strong in stages 3-4.
        "push_vel_scale": 0.20 * ramp(1000.0, 3000.0) + 0.45 * ramp(3000.0, 6000.0) + 0.35 * ramp(6000.0, 8000.0),
        "push_force_scale": 0.30 * ramp(2500.0, 5000.0) + 0.70 * ramp(5000.0, 8000.0),
    }


# ---------------------------------------------------------------------------
# Cached joint index helpers
# ---------------------------------------------------------------------------

def _active20_ids(env) -> torch.Tensor:
    ids = getattr(env, "_locomotion_active20_ids", None)
    if ids is None:
        names = env.scene["robot"].joint_names
        keep = [i for i, n in enumerate(names) if n not in EXCLUDED_DISC_JOINTS]
        if len(keep) != 20:
            raise ValueError(f"Expected 20 active AMP joints, got {len(keep)}")
        ids = torch.tensor(keep, dtype=torch.long, device=env.device)
        env._locomotion_active20_ids = ids
        env._locomotion_demo_keep_ids = torch.tensor(
            [0, 1, 2] + [3 + i for i in keep] + [31 + i for i in keep],
            dtype=torch.long,
            device=env.device,
        )
    return ids


def _ankle_ids(env):
    cached = getattr(env, "_locomotion_ankle_ids", None)
    if cached is None:
        names = env.scene["robot"].joint_names
        cached = {
            side: [names.index(f"ANKLE_PITCH_{side}"), names.index(f"ANKLE_ROLL_{side}")]
            for side in ("L", "R")
        }
        env._locomotion_ankle_ids = cached
    return cached


def _knee_ids(env):
    cached = getattr(env, "_locomotion_knee_ids", None)
    if cached is None:
        names = env.scene["robot"].joint_names
        cached = [names.index("KNEE_PITCH_L"), names.index("KNEE_PITCH_R")]
        env._locomotion_knee_ids = cached
    return cached


def _head_action_ids(env):
    cached = getattr(env, "_locomotion_head_action_ids", None)
    if cached is None:
        term = env.action_manager.get_term("joint_pos")
        cached = [term._joint_names.index("HEAD_YAW"), term._joint_names.index("HEAD_PITCH")]
        env._locomotion_head_action_ids = cached
    return cached


# ---------------------------------------------------------------------------
# AMP 20-joint observations (excludes all 8 zero-variance/deadzone DOFs)
# ---------------------------------------------------------------------------

def joint_pos_active20(env, asset_cfg=None):
    return env.scene["robot"].data.joint_pos[:, _active20_ids(env)]


def joint_vel_active20(env, asset_cfg=None):
    return env.scene["robot"].data.joint_vel[:, _active20_ids(env)]


def mirrored_demo_active20(env, animation, mirror_probability=0.5):
    term = env.animation_manager.get_term(animation)
    ang_vel = math_utils.quat_apply_inverse(term.get_root_quat(), term.get_root_ang_vel_w())
    joint_pos, joint_vel = term.get_dof_pos(), term.get_dof_vel()
    names = env.scene["robot"].joint_names
    refl = getattr(env, "_locomotion_ang_vel_refl", None)
    if refl is None:
        refl = torch.tensor(ANG_VEL_REFLECTION, device=ang_vel.device, dtype=ang_vel.dtype)
        env._locomotion_ang_vel_refl = refl
    mirror = torch.rand(env.num_envs, 1, 1, device=ang_vel.device) < mirror_probability
    ang_vel = torch.where(mirror, ang_vel * refl, ang_vel)
    joint_pos = torch.where(mirror, mirror_joints(joint_pos, names), joint_pos)
    joint_vel = torch.where(mirror, mirror_joints(joint_vel, names), joint_vel)
    full = torch.cat([ang_vel, joint_pos, joint_vel], dim=-1)
    _active20_ids(env)
    return full.index_select(-1, env._locomotion_demo_keep_ids)


# ---------------------------------------------------------------------------
# Actor observation sensor-bias DR (IMU pitch/roll + joint zero offset)
# ---------------------------------------------------------------------------

def _ensure_sensor_bias_buffers(env):
    if not hasattr(env, "_locomotion_imu_bias_quat"):
        with torch.inference_mode(False):
            env._locomotion_imu_bias_quat = torch.zeros((env.num_envs, 4), device=env.device)
            env._locomotion_imu_bias_quat[:, 0] = 1.0
            env._locomotion_joint_bias = torch.zeros((env.num_envs, 28), device=env.device)
            names = env.scene["robot"].joint_names
            scales = []
            for n in names:
                if n.startswith("HEAD_"):
                    scales.append(0.0)
                elif n.startswith(("HIP_", "KNEE_", "ANKLE_")):
                    scales.append(0.02)   # +/- 1.15 deg leg zero bias
                else:
                    scales.append(0.05)   # +/- 2.86 deg arm zero bias
            env._locomotion_joint_bias_scale = torch.tensor(scales, device=env.device)


def randomize_sensor_bias(env, env_ids, imu_bias_rad=0.026, ankle_pitch_bias_rad=None):
    """Per-episode constant IMU pitch/roll bias (+/-1.5 deg) & joint zero bias (optional wider ANKLE_PITCH bias)."""
    _ensure_sensor_bias_buffers(env)
    if env_ids is None or len(env_ids) == 0:
        return
    n = len(env_ids)
    roll = (torch.rand(n, device=env.device) * 2.0 - 1.0) * imu_bias_rad
    pitch = (torch.rand(n, device=env.device) * 2.0 - 1.0) * imu_bias_rad
    zeros = torch.zeros(n, device=env.device)
    q_bias = math_utils.quat_from_euler_xyz(roll, pitch, zeros)
    env._locomotion_imu_bias_quat[env_ids] = q_bias
    j_noise = (torch.rand((n, 28), device=env.device) * 2.0 - 1.0) * env._locomotion_joint_bias_scale
    if ankle_pitch_bias_rad is not None:
        names = env.scene["robot"].joint_names
        ap_b = (torch.rand(n, device=env.device) * 2.0 - 1.0) * ankle_pitch_bias_rad
        j_noise[:, names.index("ANKLE_PITCH_L")] = ap_b
        j_noise[:, names.index("ANKLE_PITCH_R")] = ap_b
    env._locomotion_joint_bias[env_ids] = j_noise


def locomotion_root_local_rot_tan_norm(env, asset_cfg=None):
    _ensure_sensor_bias_buffers(env)
    robot = env.scene["robot"]
    root_quat = robot.data.root_quat_w
    yaw_q = math_utils.yaw_quat(root_quat)
    local_q = math_utils.quat_mul(math_utils.quat_conjugate(yaw_q), root_quat)
    # Apply constant per-episode IMU pitch/roll bias to actor obs only.
    biased_q = math_utils.quat_mul(local_q, env._locomotion_imu_bias_quat)
    rotm = math_utils.matrix_from_quat(biased_q)
    return torch.cat([rotm[:, :, 0], rotm[:, :, 2]], dim=-1)


def _locomotion_measured_feedback(env):
    _ensure_sensor_bias_buffers(env)
    robot = env.scene["robot"]
    q = robot.data.joint_pos.clone()
    dq = robot.data.joint_vel.clone()
    ankle_map = _ankle_ids(env)
    for side in ("L", "R"):
        ids = ankle_map[side]
        qhat, dqhat, valid = measured_q_dq_from_actual_nosync(
            q[:, ids], dq[:, ids], side, model=robot.actuators["ankle_" + side].fitted
        )
        robot.actuators["ankle_" + side].invalid_state |= ~valid
        q[:, ids] = torch.where(valid[:, None], qhat, q[:, ids])
        dq[:, ids] = torch.where(valid[:, None], dqhat, dq[:, ids])
    # Add per-episode joint zero bias to actor position obs only.
    q = q + env._locomotion_joint_bias
    return q, dq


def locomotion_actor_joint_pos(env, asset_cfg=None):
    q, dq = _locomotion_measured_feedback(env)
    env._locomotion_paired_feedback = (q, dq)
    return q if asset_cfg is None else q[:, asset_cfg.joint_ids]


def locomotion_actor_joint_vel(env, asset_cfg=None):
    pair = getattr(env, "_locomotion_paired_feedback", None)
    env._locomotion_paired_feedback = None
    if pair is None:
        pair = _locomotion_measured_feedback(env)
    _, dq = pair
    return dq if asset_cfg is None else dq[:, asset_cfg.joint_ids]


# ---------------------------------------------------------------------------
# Reset (level factory stance + 50% mirrored reference resets)
# ---------------------------------------------------------------------------

def locomotion_reset(env, env_ids, animation, asset_cfg=None, height_offset=0.01, noise=0.04, ankle_pitch_range=None):
    if env_ids is None or len(env_ids) == 0:
        return
    robot = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    ref_params = {"animation": animation, "height_offset": height_offset}
    if asset_cfg is not None:
        ref_params["asset_cfg"] = asset_cfg
    reset_from_ref(env, env_ids, **ref_params)

    # Mirror 50% of reference resets across sagittal plane to eliminate single-side demo bias.
    n = len(env_ids)
    mirror = torch.rand(n, device=env.device) < 0.5
    if bool(mirror.any()):
        m_ids = env_ids[mirror]
        names = robot.joint_names
        root_pos = robot.data.root_pos_w[m_ids].clone()
        root_quat = robot.data.root_quat_w[m_ids] * root_pos.new_tensor(QUAT_REFLECTION)
        root_lin = robot.data.root_lin_vel_w[m_ids] * root_pos.new_tensor(LIN_VEL_REFLECTION)
        root_ang = robot.data.root_ang_vel_w[m_ids] * root_pos.new_tensor(ANG_VEL_REFLECTION)
        robot.write_root_pose_to_sim(torch.cat([root_pos, root_quat], dim=-1), env_ids=m_ids)
        robot.write_root_velocity_to_sim(torch.cat([root_lin, root_ang], dim=-1), env_ids=m_ids)
        q_m = mirror_joints(robot.data.joint_pos[m_ids], names)
        dq_m = mirror_joints(robot.data.joint_vel[m_ids], names)
        robot.write_joint_state_to_sim(q_m, dq_m, env_ids=m_ids)

    # Factory stance subset with level ROOT_QUAT = (1, 0, 0, 0).
    fraction = locomotion_schedule(_locomotion_update(env))["factory"]
    if not hasattr(env, "_ground_control_ground_pending"):
        with torch.inference_mode(False):
            env._ground_control_ground_pending = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            env._ground_control_ground_selected = torch.zeros_like(env._ground_control_ground_pending)
    sample = torch.rand(n, device=env.device) < fraction
    env._ground_control_ground_selected[env_ids] = sample
    env._ground_control_ground_pending[env_ids] = sample
    pick = env_ids[sample]
    if len(pick) > 0:
        q = robot.data.default_joint_pos[pick].clone()
        names = robot.joint_names
        for jname, val in VENDOR_STANCE.items():
            q[:, names.index(jname)] = val
        if ankle_pitch_range is not None:
            lo, hi = ankle_pitch_range
            ap_rand = lo + torch.rand(len(pick), device=env.device) * (hi - lo)
            q[:, names.index("ANKLE_PITCH_L")] = ap_rand
            q[:, names.index("ANKLE_PITCH_R")] = ap_rand
        q += (torch.rand_like(q) * 2.0 - 1.0) * noise
        q = q.clamp(robot.data.soft_joint_pos_limits[pick, :, 0], robot.data.soft_joint_pos_limits[pick, :, 1])
        root = robot.data.default_root_state[pick].clone()
        root[:, :3] = env.scene.env_origins[pick]
        root[:, 3:7] = q.new_tensor(LEVEL_ROOT_QUAT)
        root[:, 7:] = 0.0
        soles = factory_sole_height(q, root[:, 3:7], names)
        root[:, 2] += 0.003 - soles.min(dim=1).values
        robot.write_root_pose_to_sim(root[:, :7], env_ids=pick)
        robot.write_root_velocity_to_sim(root[:, 7:], env_ids=pick)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=pick)

    # Clear push state & resample constant sensor bias on reset.
    _ensure_push_buffers(env)
    env._locomotion_push_grace_until[env_ids] = -1.0
    env._locomotion_force_steps[env_ids] = 0
    env._locomotion_force_vec[env_ids] = 0.0
    randomize_sensor_bias(env, env_ids)


# ---------------------------------------------------------------------------
# Combined push perturbations (bounded velocity kicks + sustained force pulses)
# ---------------------------------------------------------------------------

def _ensure_push_buffers(env):
    if not hasattr(env, "_locomotion_push_grace_until"):
        with torch.inference_mode(False):
            env._locomotion_push_grace_until = torch.full((env.num_envs,), -1.0, device=env.device)
            env._locomotion_force_steps = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
            env._locomotion_force_vec = torch.zeros((env.num_envs, 1, 3), device=env.device)
            env._locomotion_zero_torque = torch.zeros((env.num_envs, 1, 3), device=env.device)
            env._locomotion_base_body_ids = [env.scene["robot"].body_names.index("BASE_LINK")]


def _outside_push_grace(env) -> torch.Tensor:
    _ensure_push_buffers(env)
    now = env.episode_length_buf.to(dtype=torch.float32) * float(env.step_dt)
    return now >= env._locomotion_push_grace_until


def locomotion_push(env, env_ids, velocity_range=None, force_range=(60.0, 140.0), grace_s=1.2):
    """Combined moderate velocity kick + 0.20 s external horizontal force pulse."""
    _ensure_push_buffers(env)
    if env_ids is None or len(env_ids) == 0:
        return
    sched = locomotion_schedule(_locomotion_update(env))
    vel_scale = sched["push_vel_scale"]
    frc_scale = sched["push_force_scale"]
    if vel_scale <= 0.0 and frc_scale <= 0.0:
        return

    now = env.episode_length_buf[env_ids].to(dtype=torch.float32) * float(env.step_dt)
    env._locomotion_push_grace_until[env_ids] = now + grace_s

    # Half velocity kick (bounded +/-0.55 m/s), half sustained force pulse (60-140 N for 0.20 s).
    use_force = (torch.rand(len(env_ids), device=env.device) < 0.5) & (frc_scale > 0.0)
    vel_ids = env_ids[~use_force]
    frc_ids = env_ids[use_force]

    if len(vel_ids) > 0 and vel_scale > 0.0:
        vr = velocity_range or {"x": (-0.55, 0.55), "y": (-0.55, 0.55)}
        scaled = {k: (lo * vel_scale, hi * vel_scale) for k, (lo, hi) in vr.items()}
        push_by_setting_velocity(env, vel_ids, scaled)

    if len(frc_ids) > 0 and frc_scale > 0.0:
        angle = torch.rand(len(frc_ids), device=env.device) * (2.0 * math.pi)
        mag = (force_range[0] + torch.rand(len(frc_ids), device=env.device) * (force_range[1] - force_range[0])) * frc_scale
        fx = mag * torch.cos(angle)
        fy = mag * torch.sin(angle)
        env._locomotion_force_vec[frc_ids, 0, 0] = fx
        env._locomotion_force_vec[frc_ids, 0, 1] = fy
        env._locomotion_force_vec[frc_ids, 0, 2] = 0.0
        env._locomotion_force_steps[frc_ids] = 10  # 10 * 20 ms = 0.20 s


def tick_external_force_pulse(env):
    """Apply active external force pulses and decrement their step counter (0-weight reward hook)."""
    _ensure_push_buffers(env)
    active = env._locomotion_force_steps > 0
    forces = torch.where(active[:, None, None], env._locomotion_force_vec, torch.zeros_like(env._locomotion_force_vec))
    env.scene["robot"].set_external_force_and_torque(
        forces, env._locomotion_zero_torque, body_ids=env._locomotion_base_body_ids
    )
    env._locomotion_force_steps = (env._locomotion_force_steps - 1).clamp_min(0)
    return torch.zeros(env.num_envs, device=env.device)


# ---------------------------------------------------------------------------
# Extended walk-to-stop command sampler (5-8 s holding window)
# ---------------------------------------------------------------------------

class CurriculumVelocityCommand(ThemisVelocityCommand):
    stop_probability = 0.25
    moving_seconds = (2.5, 5.0)
    holding_seconds = (5.0, 8.0)

    def _resample_command(self, env_ids):
        sched = locomotion_schedule(_locomotion_update(self._env))
        self.stop_probability = sched["stop"]
        self.cfg.rel_standing_envs = sched["stand"]
        self.cfg.ranges.lin_vel_x = (-sched["lin_x_neg"], sched["lin_x_pos"])
        self.cfg.ranges.ang_vel_z = (-sched["ang_z"], sched["ang_z"])
        super()._resample_command(env_ids)


# ---------------------------------------------------------------------------
# Locomotion rewards (cached, zero-sync, push-grace aware)
# ---------------------------------------------------------------------------

def bidirectional_straight_drift(env):
    """Penalize lateral velocity and yaw drift during BOTH forward and backward straight walking."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    straight = (
        ((cmd[:, 0].abs() - 0.04) / 0.10).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.08).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.12).clamp(0.0, 1.0)
    )
    vy = robot.data.root_lin_vel_b[:, 1]
    wz = robot.data.root_ang_vel_b[:, 2]
    cost = ((vy / 0.12).square() + (wz / 0.20).square()).clamp(max=4.0)
    return cost * straight * _outside_push_grace(env)


def inplace_turn_xy_drift(env):
    """Penalize linear XY velocity during pure in-place turning commands (no circling)."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    turn_only = (
        (1.0 - cmd[:, 0].abs() / 0.04).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.04).clamp(0.0, 1.0)
        * ((cmd[:, 2].abs() - 0.08) / 0.10).clamp(0.0, 1.0)
    )
    vxy = robot.data.root_lin_vel_b[:, :2]
    cost = (vxy / 0.08).square().sum(dim=-1).clamp(max=6.0)
    return cost * turn_only * _outside_push_grace(env)


def touchdown_impact_soft(env, asset_cfg, sensor_cfg, force_threshold=370.0, knee_ext_soft=2.5):
    """Penalize 4-substep peak vertical touchdown force (>370 N) and fast knee-slam near landing."""
    sensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w_history: (N, history_length=4, num_bodies, 3) -> peak Z across all 4 substeps.
    fz_hist = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, 2].clamp_min(0.0)
    fz_peak = fz_hist.amax(dim=1)  # (N, 2)
    force_excess = ((fz_peak - force_threshold).clamp_min(0.0) / 150.0).clamp(max=3.0).square().mean(dim=-1)

    # Pre-landing / landing knee extension speed excess (KNEE_PITCH extending -> dq > 0).
    h = sole_height(env, asset_cfg)
    low_or_contact = (h < 0.05) | (fz_peak > 20.0)
    dq_knee = env.scene["robot"].data.joint_vel[:, _knee_ids(env)]
    ext_excess = ((dq_knee - knee_ext_soft).clamp_min(0.0) / 2.0).clamp(max=3.0).square()
    slam_cost = (ext_excess * low_or_contact).mean(dim=-1)

    return (force_excess + 0.5 * slam_cost) * _outside_push_grace(env)


def stand_root_pitch_graced(env, grace_s=0.8, deadzone_rad=0.026):
    """Soft upright torso pitch penalty after initial 0.8 s settling, exempt during push recovery."""
    monitor = env._motor_effort
    data = env.scene["robot"].data
    pitch = torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)).abs()
    excess = (pitch - deadzone_rad).clamp_min(0.0) / 0.08
    cost = torch.where(excess <= 1.0, excess.square(), 2.0 * excess - 1.0)
    age = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    return age * cost * _outside_push_grace(env)


def stand_knee_bend_graced(env, grace_s=0.8, min_bend=-0.48, max_bend=-0.26):
    """Guide standing knees into a micro-bent basin [-0.48, -0.26] after 0.8 s settling."""
    monitor = env._motor_effort
    knee = env.scene["robot"].data.joint_pos[:, _knee_ids(env)]
    error = (min_bend - knee).clamp_min(0.0) + (knee - max_bend).clamp_min(0.0)
    cost = (error / 0.12).clamp(max=3.0).square().sum(dim=-1)
    age = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    return age * cost * _outside_push_grace(env)


def feet_fore_aft_offset_graced(env, asset_cfg, tolerance=0.03, grace_s=0.8):
    """Align feet fore-aft during side-stepping or settled standing (with 0.8 s brake grace)."""
    cmd = env.command_manager.get_command("base_velocity")
    monitor = env._motor_effort
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    delta = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w), feet[:, 0] - feet[:, 1])
    is_side = (cmd[:, 0].abs() < 0.02) & (cmd[:, 2].abs() < 0.03) & (cmd[:, 1].abs() >= 0.04)
    stand_settled = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    gate = torch.maximum(is_side.to(dtype=delta.dtype), stand_settled) * _outside_push_grace(env)
    return (delta[:, 0].abs() - tolerance).clamp_min(0.0) * gate


def head_action_zero(env):
    """Keep HEAD_YAW/HEAD_PITCH raw actions centered at 0 so exploration std cannot explode."""
    a = env.action_manager.action[:, _head_action_ids(env)]
    return a.square().sum(dim=-1)


FIXED_UPPER_NAMES = (
    "ELBOW_YAW_L",
    "ELBOW_YAW_R",
    "WRIST_PITCH_L",
    "WRIST_PITCH_R",
    "WRIST_YAW_L",
    "WRIST_YAW_R",
)


def _fixed_upper_ids(env):
    cached = getattr(env, "_locomotion_fixed_upper_ids", None)
    if cached is None:
        robot = env.scene["robot"]
        term = env.action_manager.get_term("joint_pos")
        q_ids = [robot.joint_names.index(n) for n in FIXED_UPPER_NAMES]
        a_ids = [term._joint_names.index(n) for n in FIXED_UPPER_NAMES]
        cached = (q_ids, a_ids)
        env._locomotion_fixed_upper_ids = cached
    return cached


def fixed_wrist_elbow_yaw_hold(env):
    """Always-on neutral-pose hold for the 6 zero-variance wrist/elbow-yaw DOFs (28-DOF ABI preserved).

    Penalizes joint deviation from default_q, angular velocity (stops wrist whipping), and raw policy action
    so training, ONNX export, MuJoCo preview, and real robot share the exact same calm neutral wrist pose.
    """
    q_ids, a_ids = _fixed_upper_ids(env)
    robot = env.scene["robot"]
    q_err = robot.data.joint_pos[:, q_ids] - robot.data.default_joint_pos[:, q_ids]
    dq = robot.data.joint_vel[:, q_ids]
    a_raw = env.action_manager.action[:, a_ids]
    return q_err.square().sum(dim=-1) + 0.05 * dq.square().sum(dim=-1) + 0.25 * a_raw.square().sum(dim=-1)


def inplace_turn_xy_drift_soft(env, deadzone=0.03, scale=0.17):
    """Gentle planar XY drift penalty during pure turning with deadzone to allow alternating stepping."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    turn_only = (
        (1.0 - cmd[:, 0].abs() / 0.04).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.04).clamp(0.0, 1.0)
        * ((cmd[:, 2].abs() - 0.08) / 0.10).clamp(0.0, 1.0)
    )
    vxy = (robot.data.root_lin_vel_b[:, :2].abs() - deadzone).clamp_min(0.0)
    cost = (vxy / scale).square().sum(dim=-1).clamp(max=4.0)
    return cost * turn_only * _outside_push_grace(env)


def backward_excess_lift_and_impact(env, asset_cfg, sensor_cfg, max_lift=0.055, force_threshold=370.0, knee_ext_soft=2.5):
    """Touchdown peak-force + knee-slam penalty plus soft cap on excessive backward foot kick."""
    base = touchdown_impact_soft(env, asset_cfg, sensor_cfg, force_threshold=force_threshold, knee_ext_soft=knee_ext_soft)
    cmd = env.command_manager.get_command("base_velocity")
    backward = ((-cmd[:, 0] - 0.04) / 0.10).clamp(0.0, 1.0)
    h = sole_height(env, asset_cfg)
    excess_lift = ((h - max_lift).clamp_min(0.0) / 0.04).clamp(max=3.0).square().mean(dim=-1)
    return base + 0.8 * excess_lift * backward * _outside_push_grace(env)


def backward_overspeed(env, deadband=0.04, scale=0.15):
    """Penalize actual backward speed exceeding commanded backward speed (zero effect on forward/turn/stand)."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    backward = ((-cmd[:, 0] - 0.04) / 0.10).clamp(0.0, 1.0)
    cmd_back = (-cmd[:, 0]).clamp_min(0.0)
    act_back = (-robot.data.root_lin_vel_b[:, 0]).clamp_min(0.0)
    excess = (act_back - cmd_back - deadband).clamp_min(0.0) / scale
    cost = torch.where(excess <= 1.0, excess.square(), 2.0 * excess - 1.0).clamp(max=4.0)
    return cost * backward * _outside_push_grace(env)


def randomize_weak_ankle(
    env,
    env_ids,
    weak_prob=0.50,
    weak_range=(0.55, 0.80),
    nominal_range=(0.80, 1.10),
    nominal_kp=20.0,
    nominal_kd=2.5,
):
    """Independent per-episode weak-ankle gain randomization (hips/knees unaffected).

    Draws ankle kp scale in [0.55, 0.80] with ``weak_prob`` (50%) and [0.80, 1.10] otherwise.
    Damping scale is drawn between kp_scale and max(kp_scale, 1.0) so the policy handles both
    kp-only softening and joint kp+kd softening cleanly.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    robot = env.scene["robot"]
    n = len(env_ids)
    is_weak = torch.rand(n, device=env.device) < weak_prob
    kp_weak = weak_range[0] + torch.rand(n, device=env.device) * (weak_range[1] - weak_range[0])
    kp_nom = nominal_range[0] + torch.rand(n, device=env.device) * (nominal_range[1] - nominal_range[0])
    kp_scale = torch.where(is_weak, kp_weak, kp_nom)
    # Cover both (kp*s, kd*s) and (kp*s, kd*1.0) regimes smoothly.
    kd_hi = torch.maximum(kp_scale, torch.ones_like(kp_scale))
    kd_scale = kp_scale + torch.rand(n, device=env.device) * (kd_hi - kp_scale)
    with torch.inference_mode(False):
        for side in ("L", "R"):
            act = robot.actuators[f"ankle_{side}"]
            act.stiffness[env_ids] = (nominal_kp * kp_scale)[:, None]
            act.damping[env_ids] = (nominal_kd * kd_scale)[:, None]




# ---------------------------------------------------------------------------
# ankle friction DR, arm swing, L/R balance, 220N lateral-heavy push
# ---------------------------------------------------------------------------









def _arm_ids_cached(env):
    cached = getattr(env, "_locomotion_arm_ids_cached", None)
    if cached is None:
        names = env.scene["robot"].joint_names
        cached = (
            [names.index("SHOULDER_PITCH_L"), names.index("SHOULDER_PITCH_R")],
            [names.index("HIP_PITCH_L"), names.index("HIP_PITCH_R")],
        )
        env._locomotion_arm_ids_cached = cached
    return cached






def stand_ankle_torque_balance(env, grace_s=0.60):
    """Softly balance left/right ankle pitch torques & reduce opposite-sign roll fighting during quiet stand."""
    monitor = env._motor_effort
    robot = env.scene["robot"]
    ids = getattr(env, "_locomotion_ankle_all_ids", None)
    if ids is None:
        names = robot.joint_names
        ids = [names.index(n) for n in ("ANKLE_PITCH_L", "ANKLE_PITCH_R", "ANKLE_ROLL_L", "ANKLE_ROLL_R")]
        env._locomotion_ankle_all_ids = ids
    tau = robot.data.applied_torque[:, ids]
    ap_diff = ((tau[:, 0] - tau[:, 1]) / 3.0).square()
    # Closed-chain roll fighting shows up as large |tau_AR_L| + |tau_AR_R| with opposite signs.
    ar_fight = ((tau[:, 2] - tau[:, 3]) / 3.0).square() + (tau[:, 2].square() + tau[:, 3].square()) / 9.0
    age = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    return age * (ap_diff + 0.5 * ar_fight).clamp(max=4.0) * _outside_push_grace(env)


def locomotion_quiet_ankle_bonus(env, grace_s=0.8, target_fraction=0.65):
    """Positive reward for quiet, upright standing with low 4-ankle sustained RMS (<65% rated)."""
    monitor = env._motor_effort
    data = env.scene["robot"].data
    ratio = monitor.ema[:, monitor.ankle_ids].clamp_min(0.0).sqrt()
    excess = (ratio - target_fraction).clamp_min(0.0).square()
    load = 0.5 * (excess.mean(-1) + excess.amax(-1))
    speed = (data.root_lin_vel_b[:, :2] / 0.05).square().sum(-1)
    rotation = (data.root_ang_vel_b / 0.25).square().sum(-1)
    tilt = (data.projected_gravity_b[:, :2] / 0.08).square().sum(-1)
    age = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    return age * torch.exp(-speed - rotation - tilt) / (1.0 + 4.0 * load)


# ---------------------------------------------------------------------------
# calm shoulder swing + soft elbow hold (zero leg changes)
# ---------------------------------------------------------------------------

def _elbow_pitch_ids_cached(env):
    cached = getattr(env, "_locomotion_elbow_pitch_ids", None)
    if cached is None:
        names = env.scene["robot"].joint_names
        cached = [names.index("ELBOW_PITCH_L"), names.index("ELBOW_PITCH_R")]
        env._locomotion_elbow_pitch_ids = cached
    return cached








# ---------------------------------------------------------------------------
# forward-CoM ankle unload + moderate ankle friction + backward stance width
# ---------------------------------------------------------------------------



def stand_ankle_current_unload(env, grace_s=0.60, target_frac=0.45):
    """Softly unload high standing ankle requested-torque EMA above ``target_frac`` of rated (6 Nm / 1.206 = 4.975 A)."""
    monitor = env._motor_effort
    ratio = monitor.ema[:, monitor.ankle_ids].clamp_min(0.0).sqrt()
    excess = (ratio - target_frac).clamp_min(0.0) / 0.35
    cost = excess.clamp(max=3.0).square().mean(dim=-1)
    age = ((monitor.zero_age - grace_s) / 0.6).clamp(0.0, 1.0)
    return age * cost * _outside_push_grace(env)


# ---------------------------------------------------------------------------
# true 3D foot-gap guard + calm torso roll (no backward bias)
# ---------------------------------------------------------------------------



def walk_torso_roll_calm(env, roll_dead_rad=0.044, wx_dead=0.30):
    """Softly calm upper-body roll angle (>2.5 deg) and roll rate during straight walking (1.5x on backward)."""
    data = env.scene["robot"].data
    cmd = env.command_manager.get_command("base_velocity")
    straight = (
        ((cmd[:, 0].abs() - 0.04) / 0.10).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.15).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.25).clamp(0.0, 1.0)
    )
    bwd_boost = 1.0 + 0.5 * ((-cmd[:, 0] - 0.04) / 0.10).clamp(0.0, 1.0)
    roll = torch.asin(data.projected_gravity_b[:, 1].clamp(-1.0, 1.0)).abs()
    wx = data.root_ang_vel_b[:, 0].abs()
    r_cost = ((roll - roll_dead_rad).clamp_min(0.0) / 0.06).clamp(max=3.0).square()
    w_cost = ((wx - wx_dead).clamp_min(0.0) / 0.40).clamp(max=3.0).square()
    return (r_cost + 0.5 * w_cost) * straight * bwd_boost * _outside_push_grace(env)


def ankle_target_excess_penalty(env, pitch_dead_rad=0.35, roll_dead_rad=0.22):
    """Penalize extreme ankle target-actual errors (>20 deg pitch / >12.6 deg roll) that saturate 30 A."""
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    cached = getattr(env, "_locomotion_ankle_tgt_ids", None)
    if cached is None:
        q_p = [robot.joint_names.index(n) for n in ("ANKLE_PITCH_L", "ANKLE_PITCH_R")]
        q_r = [robot.joint_names.index(n) for n in ("ANKLE_ROLL_L", "ANKLE_ROLL_R")]
        a_p = [term._joint_names.index(n) for n in ("ANKLE_PITCH_L", "ANKLE_PITCH_R")]
        a_r = [term._joint_names.index(n) for n in ("ANKLE_ROLL_L", "ANKLE_ROLL_R")]
        cached = (q_p, q_r, a_p, a_r)
        env._locomotion_ankle_tgt_ids = cached
    q_p, q_r, a_p, a_r = cached
    tgt = term.processed_actions
    q = robot.data.joint_pos
    err_p = (tgt[:, a_p] - q[:, q_p]).abs()
    err_r = (tgt[:, a_r] - q[:, q_r]).abs()
    cp = ((err_p - pitch_dead_rad).clamp_min(0.0) / 0.25).clamp(max=3.0).square().sum(dim=-1)
    cr = ((err_r - roll_dead_rad).clamp_min(0.0) / 0.18).clamp(max=3.0).square().sum(dim=-1)
    # Keep 0.5x active even during push grace so extreme 80-deg saturation spikes are always curbed.
    push_scale = torch.where(_outside_push_grace(env), 1.0, 0.5)
    return (cp + cr) * push_scale


# ---------------------------------------------------------------------------
# calm straight-walk hip yaw/roll + 320 N backward/lateral push
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# push-graced arms, gentle bwd swing, straight-only bwd foot gap
# ---------------------------------------------------------------------------

def arm_offplane_graced(env, band=0.08):
    """rewards.arm_offplane multiplied by push-recovery grace so arms yield during push."""
    from .rewards import arm_offplane

    return arm_offplane(env, band=band) * _outside_push_grace(env)






def elbow_pitch_soft_hold_with_vel(env, band_rad=0.18, vel_dead=1.2, vel_scale=0.15):
    """Keep elbows in a +/-10.3 deg free band with a very light overspeed guard (push-graced, never locked)."""
    robot = env.scene["robot"]
    ids = _elbow_pitch_ids_cached(env)
    dev = (robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]).abs()
    pos_cost = ((dev - band_rad).clamp_min(0.0) / 0.12).clamp(max=3.0).square().sum(dim=-1)
    dq_ep = robot.data.joint_vel[:, ids].abs()
    vel_cost = ((dq_ep - vel_dead).clamp_min(0.0) / 0.8).clamp(max=3.0).square().sum(dim=-1)
    return (pos_cost + vel_scale * vel_cost) * _outside_push_grace(env)


def backward_foot_gap_straight(env, asset_cfg, min_gap_m=0.195, max_gap_m=None):
    """Lateral foot-center distance corridor ONLY during mostly straight backward walking (yields on turn/side/push)."""
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    delta = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w), feet[:, 0] - feet[:, 1])
    gap_y = delta[:, 1].abs()
    cmd = env.command_manager.get_command("base_velocity")
    backward = ((-cmd[:, 0] - 0.04) / 0.10).clamp(0.0, 1.0)
    straight = (1.0 - cmd[:, 1].abs() / 0.08).clamp(0.0, 1.0) * (1.0 - cmd[:, 2].abs() / 0.12).clamp(0.0, 1.0)
    deficit = (min_gap_m - gap_y).clamp_min(0.0) / 0.04
    cost = deficit.clamp(max=3.0).square()
    if max_gap_m is not None:
        excess = (gap_y - max_gap_m).clamp_min(0.0) / 0.04
        cost = cost + excess.clamp(max=3.0).square()
    return cost * backward * straight * _outside_push_grace(env)


# ---------------------------------------------------------------------------
# Real-CoM alignment, world-vertical human arm swing, straight-foot hip control,
# progressive push, and 14k end-to-end open-source curriculum
# ---------------------------------------------------------------------------

def _world_vertical_sp(env, sp_upright=-0.07) -> torch.Tensor:
    """Shoulder-pitch angle where the upper arm hangs strictly along world gravity (-Z).

    Empirically calibrated on themis.xml: SP=-0.07 rad is 0.0 deg relative to upright torso,
    and forward torso pitch (+asin(projected_gravity_b[:, 0])) adds +1:1 so arms never trail back
    when the torso pitches forward.
    """
    g_b = env.scene["robot"].data.projected_gravity_b
    torso_pitch = torch.asin(g_b[:, 0].clamp(-0.5, 0.5))
    return (sp_upright + torso_pitch).clamp(-0.20, 0.22)


def vertical_axis_arm_swing(
    env,
    sp_upright=-0.07,
    sigma=0.13,
    gain_f=0.24,
    gain_f_vel=0.10,
    max_f=0.22,
    gain_b=0.14,
    gain_b_vel=0.06,
    max_b=0.14,
):
    """Natural contralateral shoulder swing around world gravity vertical axis (moderate step-up, push-graced)."""
    sp_ids, hip_ids = _arm_ids_cached(env)
    q = env.scene["robot"].data.joint_pos
    sp = q[:, sp_ids]
    hip = q[:, hip_ids]
    sp_vert = _world_vertical_sp(env, sp_upright=sp_upright)

    cmd = env.command_manager.get_command("base_velocity")
    fwd = cmd[:, 0].clamp_min(0.0)
    bwd = (-cmd[:, 0]).clamp_min(0.0)
    gf = gain_f + gain_f_vel * (fwd / 0.6).clamp(0.0, 1.0)
    gb = gain_b + gain_b_vel * (bwd / 0.6).clamp(0.0, 1.0)
    off_f = (gf * (hip[:, 1] - hip[:, 0])).clamp(-max_f, max_f)
    off_b = (gb * (hip[:, 1] - hip[:, 0])).clamp(-max_b, max_b)
    offset = torch.where(cmd[:, 0] >= 0.0, off_f, off_b)

    desired = torch.stack((sp_vert + offset, sp_vert - offset), dim=-1)
    err = (sp - desired).square().sum(dim=-1)
    walking = ((cmd[:, 0].abs() - 0.05) / 0.10).clamp(0.0, 1.0)
    straight = (1.0 - cmd[:, 1].abs() / 0.20).clamp(0.0, 1.0) * (1.0 - cmd[:, 2].abs() / 0.45).clamp(0.0, 1.0)
    return torch.exp(-err / (sigma * sigma)) * walking * straight * _outside_push_grace(env)


def vertical_arm_center_and_noback(env, sp_upright=-0.07, back_margin=0.05, band=0.06):
    """Keep arms centered on the world vertical axis during stand & walk; strictly forbid trailing backward."""
    sp_ids, _ = _arm_ids_cached(env)
    sp = env.scene["robot"].data.joint_pos[:, sp_ids]
    sp_vert = _world_vertical_sp(env, sp_upright=sp_upright)
    sp_mean = sp.mean(dim=-1)

    # Strong asymmetric penalty if mean shoulder pitch drifts behind the vertical axis (arms pulled back).
    back_excess = ((sp_vert - back_margin) - sp_mean).clamp_min(0.0) / 0.08
    # Gentle symmetric centering penalty around the vertical axis.
    center_excess = ((sp_mean - sp_vert).abs() - band).clamp_min(0.0) / 0.12

    # During standing, side-stepping, or turning (any non-straight motion), pull BOTH individual arms
    # symmetrically near sp_vert so one arm never extends forward while the other trails backward.
    cmd = env.command_manager.get_command("base_velocity")
    straight_walk = (
        ((cmd[:, 0].abs() - 0.05) / 0.10).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.12).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.25).clamp(0.0, 1.0)
    )
    non_straight = 1.0 - straight_walk
    indiv_dev = ((sp - sp_vert[:, None]).abs() - 0.06).clamp_min(0.0) / 0.12
    indiv_cost = indiv_dev.clamp(max=3.0).square().sum(dim=-1) * non_straight

    cost = back_excess.clamp(max=3.0).square() + 0.4 * center_excess.clamp(max=3.0).square() + 0.7 * indiv_cost
    return cost * _outside_push_grace(env)


def straight_foot_parallel_and_hip_calm(
    env,
    asset_cfg,
    sensor_cfg,
    foot_yaw_dead=0.035,
    hip_yaw_dead=0.035,
    hip_roll_dead=0.061,
    hip_scale=0.35,
):
    """Directly align actual FOOT_L/R toe heading with torso heading during straight walking & standing.

    Measures real foot forward axis (local +Z of FOOT_L/R, verified on themis.xml) projected into the
    yaw-aligned torso frame, weighted 1.0x during foot stance contact and 0.35x in swing. Also applies a
    light guard on excess HIP_YAW (+/-2.0 deg) and loose HIP_ROLL (+/-3.5 deg free band for single-stance
    pelvis shift). Yields smoothly on turns, lateral motion, and push recovery.
    """
    robot = env.scene[asset_cfg.name]
    foot_q = robot.data.body_quat_w[:, asset_cfg.body_ids]  # (N, 2, 4)
    z_local = getattr(env, "_locomotion_foot_z_local", None)
    if z_local is None or z_local.shape[0] != env.num_envs:
        z_local = torch.zeros((env.num_envs, 2, 3), device=env.device, dtype=foot_q.dtype)
        z_local[:, :, 2] = 1.0
        env._locomotion_foot_z_local = z_local
    foot_fwd_w = math_utils.quat_apply(foot_q, z_local)
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w).unsqueeze(1).expand(-1, 2, -1)
    foot_fwd_b = math_utils.quat_apply_inverse(yaw_q, foot_fwd_w)
    foot_yaw = torch.atan2(foot_fwd_b[:, :, 1], foot_fwd_b[:, :, 0].clamp_min(1e-3)).abs()

    # Emphasize stance foot contact (1.0x) while keeping mild swing guidance (0.35x).
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    fz = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs()
    stance_w = torch.where(fz > 10.0, 1.0, 0.35)
    foot_yaw_cost = (((foot_yaw - foot_yaw_dead).clamp_min(0.0) / 0.06).clamp(max=3.0).square() * stance_w).sum(dim=-1)

    cached = getattr(env, "_locomotion_hip_yr_ids", None)
    if cached is None:
        names = robot.joint_names
        cached = (
            [names.index("HIP_YAW_L"), names.index("HIP_YAW_R")],
            [names.index("HIP_ROLL_L"), names.index("HIP_ROLL_R")],
        )
        env._locomotion_hip_yr_ids = cached
    hy_ids, hr_ids = cached
    q = robot.data.joint_pos
    dq = robot.data.joint_vel
    hy_pos = ((q[:, hy_ids].abs() - hip_yaw_dead).clamp_min(0.0) / 0.06).clamp(max=3.0).square().sum(dim=-1)
    hr_pos = ((q[:, hr_ids].abs() - hip_roll_dead).clamp_min(0.0) / 0.08).clamp(max=3.0).square().sum(dim=-1)
    vel_cost = (dq[:, hy_ids].square().sum(dim=-1) / 3.0 + dq[:, hr_ids].square().sum(dim=-1) / 4.0).clamp(max=3.0)

    cmd = env.command_manager.get_command("base_velocity")
    straight = (1.0 - cmd[:, 1].abs() / 0.08).clamp(0.0, 1.0) * (1.0 - cmd[:, 2].abs() / 0.12).clamp(0.0, 1.0)
    return (foot_yaw_cost + hip_scale * (hy_pos + 0.6 * hr_pos + 0.4 * vel_cost)) * straight * _outside_push_grace(env)




def open_push_curriculum(env, env_ids, grace_s=1.3, max_force_N=300.0):
    """4-stage end-to-end push curriculum for 14,000-iter from-scratch training (never drops prior skills)."""
    _ensure_push_buffers(env)
    if env_ids is None or len(env_ids) == 0:
        return
    upd = _locomotion_update(env)
    if upd < 1500.0:
        return
    ramp = lambda s, e: min(1.0, max(0.0, (upd - s) / max(1.0, e - s)))
    # Stage 1->2: 0->60 N | Stage 2->3: 60->160 N | Stage 3->4: 160->max_force_N (300 N)
    vel_lim = 0.20 * ramp(1500.0, 3500.0) + 0.30 * ramp(3500.0, 8000.0) + 0.15 * ramp(8000.0, 13000.0)
    frc_hi = 60.0 * ramp(2000.0, 4000.0) + 100.0 * ramp(4000.0, 8000.0) + (max_force_N - 160.0) * ramp(8000.0, 13500.0)
    frc_lo = 0.35 * frc_hi

    now = env.episode_length_buf[env_ids].to(dtype=torch.float32) * float(env.step_dt)
    env._locomotion_push_grace_until[env_ids] = now + grace_s

    use_force = (frc_hi > 15.0) & (torch.rand(len(env_ids), device=env.device) < 0.65)
    vel_ids = env_ids[~use_force]
    frc_ids = env_ids[use_force]

    if len(vel_ids) > 0 and vel_lim > 0.05:
        push_by_setting_velocity(env, vel_ids, {"x": (-vel_lim, vel_lim), "y": (-vel_lim, vel_lim)})

    if len(frc_ids) > 0:
        n = len(frc_ids)
        u = torch.rand(n, device=env.device)
        lat_ang = torch.where(torch.rand(n, device=env.device) < 0.5, 0.5 * math.pi, -0.5 * math.pi)
        bwd_ang = torch.full((n,), math.pi, device=env.device) + (torch.rand(n, device=env.device) * 2.0 - 1.0) * 0.25
        rand_ang = torch.rand(n, device=env.device) * (2.0 * math.pi)
        angle = torch.where(u < 0.42, lat_ang, torch.where(u < 0.75, bwd_ang, rand_ang))
        mag = frc_lo + torch.rand(n, device=env.device) * (frc_hi - frc_lo)
        env._locomotion_force_vec[frc_ids, 0, 0] = mag * torch.cos(angle)
        env._locomotion_force_vec[frc_ids, 0, 1] = mag * torch.sin(angle)
        env._locomotion_force_vec[frc_ids, 0, 2] = 0.0
        env._locomotion_force_steps[frc_ids] = 10


def open_readiness_level(env, env_ids, target_updates=14000.0):
    """Internal scalar (0.0 .. 6.0) summarizing curriculum maturity + live tracking/ankle/foot health."""
    upd = _locomotion_update(env)
    stage_score = 3.0 * min(1.0, max(0.0, upd / max(1.0, target_updates)))  # 0 .. 3.0 from curriculum stage
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    vel_err = (robot.data.root_lin_vel_b[:, :2] - cmd[:, :2]).norm(dim=-1).mean()
    vel_score = float(torch.exp(-vel_err / 0.20).clamp(0.0, 1.0).item())     # 0 .. 1.0 tracking quality
    # Foot heading parallelism (HIP_YAW closeness to 0)
    names = robot.joint_names
    hy_ids = [names.index("HIP_YAW_L"), names.index("HIP_YAW_R")]
    hy_abs = robot.data.joint_pos[:, hy_ids].abs().mean()
    foot_score = float(torch.exp(-hy_abs / 0.08).clamp(0.0, 1.0).item())     # 0 .. 1.0 straight feet
    # Standing/overall ankle thermal margin
    monitor = getattr(env, "_motor_effort", None)
    if monitor is not None:
        ank_ratio = monitor.ema[:, monitor.ankle_ids].clamp_min(0.0).sqrt().mean()
        ank_score = float(torch.exp(-(ank_ratio - 0.35).clamp_min(0.0) / 0.50).clamp(0.0, 1.0).item())
    else:
        ank_score = 0.5
    return stage_score + vel_score + foot_score + ank_score


def open_randomize_ankle_curriculum(
    env,
    env_ids,
    start_update=5500.0,
    end_update=10000.0,
    weak_prob=0.50,
    weak_range=(0.60, 0.85),
    nominal_range=(0.85, 1.10),
    max_coulomb_Nm=1.4,
    max_viscous_Nms=0.30,
    nominal_kp=20.0,
    nominal_kd=2.5,
):
    """Stage-gated weak-ankle & linkage friction DR: 0 during Stage 1 so from-scratch gait converges first."""
    if env_ids is None or len(env_ids) == 0:
        return
    upd = _locomotion_update(env)
    prog = min(1.0, max(0.0, (upd - start_update) / max(1.0, end_update - start_update)))
    robot = env.scene["robot"]
    n = len(env_ids)
    with torch.inference_mode(False):
        if prog <= 0.0:
            for side in ("L", "R"):
                act = robot.actuators[f"ankle_{side}"]
                act.stiffness[env_ids] = nominal_kp
                act.damping[env_ids] = nominal_kd
                if hasattr(act, "coulomb_friction"):
                    act.coulomb_friction[env_ids] = 0.0
                    act.viscous_damping[env_ids] = 0.0
            return
        randomize_weak_ankle(
            env, env_ids, weak_prob=weak_prob * prog, weak_range=weak_range,
            nominal_range=nominal_range, nominal_kp=nominal_kp, nominal_kd=nominal_kd,
        )
        for side in ("L", "R"):
            act = robot.actuators[f"ankle_{side}"]
            if hasattr(act, "coulomb_friction"):
                act.coulomb_friction[env_ids] = torch.rand((n, 2), device=env.device) * (max_coulomb_Nm * prog)
                act.viscous_damping[env_ids] = torch.rand((n, 2), device=env.device) * (max_viscous_Nms * prog)


def open_randomize_sensor_bias_curriculum(env, env_ids, start_update=6000.0, end_update=10500.0, max_imu_rad=0.035):
    """Stage-gated IMU & joint zero-bias DR: strictly 0 during Stage 1, then ramps smoothly in Stage 3."""
    _ensure_sensor_bias_buffers(env)
    if env_ids is None or len(env_ids) == 0:
        return
    upd = _locomotion_update(env)
    prog = min(1.0, max(0.0, (upd - start_update) / max(1.0, end_update - start_update)))
    if prog <= 0.0:
        env._locomotion_imu_bias_quat[env_ids] = env._locomotion_imu_bias_quat.new_tensor((1.0, 0.0, 0.0, 0.0))
        env._locomotion_joint_bias[env_ids] = 0.0
        return
    randomize_sensor_bias(env, env_ids, imu_bias_rad=max_imu_rad * prog)
    env._locomotion_joint_bias[env_ids] *= prog




def lateral_step_safe_and_level(env, asset_cfg, min_gap_m=0.145, max_dx_m=0.055):
    """During side-stepping: prevent foot collision (gap_y >= 14.5 cm) AND keep feet level (|dx| <= 5.5 cm)."""
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    delta = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w), feet[:, 0] - feet[:, 1])
    dx = delta[:, 0].abs()
    gap_y = delta[:, 1].abs()

    cmd = env.command_manager.get_command("base_velocity")
    lateral = (
        ((cmd[:, 1].abs() - 0.04) / 0.08).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 0].abs() / 0.10).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.18).clamp(0.0, 1.0)
    )
    gap_cost = ((min_gap_m - gap_y).clamp_min(0.0) / 0.035).clamp(max=3.0).square()
    dx_cost = ((dx - max_dx_m).clamp_min(0.0) / 0.045).clamp(max=3.0).square()
    return (gap_cost + 0.8 * dx_cost) * lateral * _outside_push_grace(env)


def lateral_lead_foot_reward(env, asset_cfg):
    """During side-stepping when feet are close, reward stepping outward with the leading foot first (left for +vy, right for -vy)."""
    robot = env.scene[asset_cfg.name]
    feet_pos = robot.data.body_pos_w[:, asset_cfg.body_ids]
    feet_vel = robot.data.body_lin_vel_w[:, asset_cfg.body_ids]
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w)
    delta = math_utils.quat_apply_inverse(yaw_q, feet_pos[:, 0] - feet_pos[:, 1])
    gap_y = delta[:, 1].abs()
    vy_l = math_utils.quat_apply_inverse(yaw_q, feet_vel[:, 0])[:, 1]
    vy_r = math_utils.quat_apply_inverse(yaw_q, feet_vel[:, 1])[:, 1]

    cmd = env.command_manager.get_command("base_velocity")
    lateral = (
        ((cmd[:, 1].abs() - 0.05) / 0.08).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 0].abs() / 0.10).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.18).clamp(0.0, 1.0)
    )
    close = ((0.20 - gap_y) / 0.05).clamp(0.0, 1.0)
    # Moving left (+vy): want left foot moving outward (+vy_l > 0) rather than right foot moving inward (+vy_r)
    lead_vel = torch.where(cmd[:, 1] >= 0.0, vy_l - 0.5 * vy_r, (-vy_r) - 0.5 * (-vy_l))
    return (lead_vel / 0.30).clamp(0.0, 1.0) * lateral * close * _outside_push_grace(env)


def stand_toe_rock_damp(env, wy_dead=0.08, dq_dead=0.15):
    """Damp standing pitch/ankle/knee oscillation (toe-rocking resonance) under forward lean or light pushes."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    standing = (1.0 - (cmd[:, :2].norm(dim=-1) + 0.5 * cmd[:, 2].abs()) / 0.06).clamp(0.0, 1.0)
    # Only damp once root horizontal speed is low (don't fight an active recovery step)
    slow = (1.0 - robot.data.root_lin_vel_b[:, :2].norm(dim=-1) / 0.18).clamp(0.0, 1.0)

    wy = robot.data.root_ang_vel_b[:, 1].abs()
    wy_cost = ((wy - wy_dead).clamp_min(0.0) / 0.25).clamp(max=3.0).square()

    cached = getattr(env, "_locomotion_ak_ids", None)
    if cached is None:
        names = robot.joint_names
        cached = [names.index(n) for n in ("ANKLE_PITCH_L", "ANKLE_PITCH_R", "KNEE_PITCH_L", "KNEE_PITCH_R")]
        env._locomotion_ak_ids = cached
    dq = robot.data.joint_vel[:, cached].abs()
    dq_cost = ((dq - dq_dead).clamp_min(0.0) / 0.50).clamp(max=3.0).square().mean(dim=-1)
    return (wy_cost + 0.6 * dq_cost) * standing * slow


def ramp_reward_weight_from(env, env_ids, term_name, start_weight, target_weight, start_iteration, end_iteration, steps_per_iteration=24):
    """Linearly ramp a reward weight from start_weight -> target_weight without zeroing it before start_iteration."""
    upd = float(env.common_step_counter) / float(steps_per_iteration)
    if upd <= start_iteration:
        w = float(start_weight)
    elif upd >= end_iteration:
        w = float(target_weight)
    else:
        frac = (upd - start_iteration) / max(1.0, float(end_iteration - start_iteration))
        w = float(start_weight) + frac * (float(target_weight) - float(start_weight))
    env.reward_manager.get_term_cfg(term_name).weight = w
    return w






