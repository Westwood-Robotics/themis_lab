"""Gait, posture and command-tracking reward definitions."""

from __future__ import annotations
from ....mdp.phase import _phase, command_is_stand
from ....mdp.rewards import quat_rotate
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.math import yaw_quat
import math
import os
import torch


SOLE_CORNERS = ((0.052, 0.05, -0.077), (0.052, -0.05, -0.077), (0.052, 0.05, 0.17), (0.052, -0.05, 0.17))


def sole_height(env, asset_cfg, corners=SOLE_CORNERS):
    """Return the lowest sole corner above the flat terrain (one value per foot)."""
    from isaaclab.utils.math import quat_apply

    body = env.scene[asset_cfg.name].data
    pos = body.body_pos_w[:, asset_cfg.body_ids]
    quat = body.body_quat_w[:, asset_cfg.body_ids]
    offsets = pos.new_tensor(corners)
    n, feet = pos.shape[:2]
    k = len(corners)
    rotated = quat_apply(
        quat.unsqueeze(2).expand(n, feet, k, 4).reshape(-1, 4),
        offsets.expand(n, feet, k, 3).reshape(-1, 3),
    ).reshape(n, feet, k, 3)
    return (rotated + pos.unsqueeze(2))[..., 2].min(dim=-1)[0]


def clearance_kernel(height, target=0.08, std=0.005, floor=0.005):
    base = torch.exp(height.new_tensor(-((target - floor) ** 2) / std))
    score = ((torch.exp(-(height - target).square() / std) - base) / (1.0 - base)).clamp(0.0, 1.0)
    return torch.where(height <= floor, torch.zeros_like(score), score)


def sole_clearance_tanh(
    env,
    asset_cfg,
    command_name,
    sensor_cfg,
    target_height=0.08,
    std=0.005,
    tanh_mult=2.0,
    command_threshold=0.02,
):
    height = sole_height(env, asset_cfg)
    speed = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    command = env.command_manager.get_command(command_name)
    moving = command[:, :2].norm(dim=-1) + command[:, 2].abs() > command_threshold
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids] > 0
    return (clearance_kernel(height, target_height, std) * torch.tanh(tanh_mult * speed) * air).mean(
        dim=-1
    ) * moving


def knee_swing_demo_proxy(
    env,
    asset_cfg,
    air_ratio=0.4,
    stance_angle=-0.3,
    peak_angle=-0.8,
    sigma=0.3,
    ankle_speed_soft=6.0,
    speed_scale=2.0,
):
    """A smooth range-matched proxy, not frame-aligned demonstration tracking."""
    robot = env.scene[asset_cfg.name]
    phase = torch.remainder(_phase(env)[:, None] + torch.tensor([0.0, 0.5], device=env.device), 1.0)
    progress = (phase / air_ratio).clamp(0.0, 1.0)
    swing = torch.sin(torch.pi * progress).clamp_min(0.0).square() * (phase < air_ratio)
    ref = stance_angle + (peak_angle - stance_angle) * torch.sin(torch.pi * progress).clamp_min(0.0)
    ids = [robot.joint_names.index("KNEE_PITCH_" + s) for s in "LR"]
    ankles = [robot.joint_names.index("ANKLE_PITCH_" + s) for s in "LR"]
    q = robot.data.joint_pos[:, ids]
    speed = robot.data.joint_vel[:, ankles].abs()
    quality = torch.exp(-((q - ref) / sigma).square())
    speed_gate = torch.exp(-((speed - ankle_speed_soft).clamp_min(0.0) / speed_scale).square())
    moving = ~command_is_stand(env.command_manager.get_command("base_velocity"))
    return (quality * swing * speed_gate).mean(dim=-1) * moving


def airborne_swing_lift(
    env,
    asset_cfg,
    sensor_cfg,
    air_ratio=0.4,
    clearance_deadband=0.003,
    clearance_scale=0.025,
    ankle_speed_soft=6.0,
    speed_scale=2.0,
):
    h = sole_height(env, asset_cfg)
    phase = torch.remainder(_phase(env)[:, None] + torch.tensor([0.0, 0.5], device=env.device), 1.0)
    progress = (phase / air_ratio).clamp(0.0, 1.0)
    swing = torch.sin(torch.pi * progress).clamp_min(0.0).square() * (phase < air_ratio)
    airborne = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids] > 0
    robot = env.scene[asset_cfg.name]
    ankle = [robot.joint_names.index("ANKLE_PITCH_" + side) for side in "LR"]
    dq = robot.data.joint_vel[:, ankle].abs()
    speed_gate = torch.exp(-((dq - ankle_speed_soft).clamp_min(0.0) / speed_scale).square())
    moving = ~command_is_stand(env.command_manager.get_command("base_velocity"))
    lift = torch.tanh((h - clearance_deadband).clamp_min(0.0) / clearance_scale)
    return (lift * airborne * swing * speed_gate).mean(dim=-1) * moving


def hip_knee_action_rate(env):
    term = env.action_manager.get_term("joint_pos")
    names = term._joint_names
    ids = [names.index(j + "_" + side) for j in ("HIP_PITCH", "KNEE_PITCH") for side in "LR"]
    delta = env.action_manager.action[:, ids] - env.action_manager.prev_action[:, ids]
    moving = ~command_is_stand(env.command_manager.get_command("base_velocity"))
    return delta.square().sum(dim=-1) * moving


def walking_ankle_pitch_jump(env, deadband=0.12):
    """Excess change of the projected Pitch targets per 20 ms, before actuator delay."""
    term = env.action_manager.get_term("joint_pos")
    pitch_ids = [pitch for pitch, _ in term.transform.ankles]
    delta = (term.processed_actions[:, pitch_ids] - term.previous_target[:, pitch_ids]).abs()
    cmd = env.command_manager.get_command("base_velocity")[:, :2]
    data = env.scene["robot"].data
    walking = (
        (env.episode_length_buf > 1)
        & (cmd.norm(dim=-1) > 0.04)
        & (data.projected_gravity_b[:, :2].norm(dim=-1) < 0.25)
        & (data.root_ang_vel_b[:, :2].norm(dim=-1) < 1.5)
        & ((data.root_lin_vel_b[:, :2] - cmd).norm(dim=-1) < 0.45)
    )
    return ((delta - deadband).clamp_min(0) / (0.5 - deadband)).square().sum(-1) * walking


def turning_fore_aft(env, asset_cfg, command_name="base_velocity", tolerance=0.06):
    command = env.command_manager.get_command(command_name)
    active = (command[:, 0].abs() < 0.03) & (command[:, 1].abs() < 0.06) & (command[:, 2].abs() > 0.1)
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    delta = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), feet[:, 0] - feet[:, 1])
    return (delta[:, 0].abs() - tolerance).clamp_min(0.0) * active


def low_speed_swing_contact(env, sensor_cfg, air_ratio=0.4, force_scale=20.0):
    command = env.command_manager.get_command("base_velocity")
    active = (
        (command[:, 0].abs() >= 0.04)
        & (command[:, 0].abs() <= 0.22)
        & (command[:, 1].abs() < 0.08)
        & (command[:, 2].abs() < 0.12)
    )
    phase = torch.remainder(_phase(env)[:, None] + torch.tensor([0.0, 0.5], device=env.device), 1.0)
    progress = (phase / air_ratio).clamp(0.0, 1.0)
    window = torch.sin(torch.pi * progress).clamp_min(0.0).square() * (phase < air_ratio)
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1)
    loaded = 1.0 - torch.exp(-(force / force_scale).square())
    return (window * loaded).mean(dim=-1) * active


def startup_shoulders(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    nominal = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command("base_velocity")
    early = env.episode_length_buf * env.step_dt < 0.8
    moving = torch.linalg.vector_norm(cmd[:, :2], dim=-1) > 0.04
    return (q - nominal).square().mean(dim=-1) * early * moving


def stand_arm_deviation(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    actual = robot.data.joint_pos[:, ids]
    reference = robot.data.default_joint_pos[:, ids]
    term = env.action_manager.get_term("joint_pos")
    names = [robot.joint_names[i] for i in ids]
    action_ids = [term._joint_names.index(name) for name in names]
    target = term.processed_actions[:, action_ids]
    stand = command_is_stand(env.command_manager.get_command("base_velocity"))
    return (
        0.5
        * ((actual - reference).square().mean(dim=-1) + (target - reference).square().mean(dim=-1))
        * stand
    )


def low_speed_sustained_swing(env, sensor_cfg, desired_air_time=0.16):
    cmd = env.command_manager.get_command("base_velocity")
    active = (
        (cmd[:, 0].abs() >= 0.04)
        & (cmd[:, 0].abs() <= 0.22)
        & (cmd[:, 1].abs() < 0.08)
        & (cmd[:, 2].abs() < 0.12)
    )
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    exactly_one = contact.sum(dim=-1) == 1
    air_reward = (air_time / desired_air_time).clamp(0.0, 1.0) * ~contact
    return air_reward.mean(dim=-1) * exactly_one * active


def stand_default_pose_error(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    error = (
        robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    stand = command_is_stand(env.command_manager.get_command("base_velocity"))
    return error.square().mean(dim=-1) * stand


def deficit_score(height, phase, moving, target=0.03, air_ratio=0.4):
    progress = (phase / air_ratio).clamp(0.0, 1.0)
    window = torch.sin(torch.pi * progress).clamp_min(0.0) * (phase < air_ratio)
    desired = target * window
    deficit = ((desired - height).clamp_min(0.0) / target).clamp_max(1.0)
    return (deficit.square() * window).mean(dim=-1) * moving


def swing_clearance_deficit(env, asset_cfg):
    h = sole_height(env, asset_cfg)
    phase = torch.remainder(_phase(env)[:, None] + torch.tensor([0.0, 0.5], device=env.device), 1.0)
    moving = ~command_is_stand(env.command_manager.get_command("base_velocity"))
    score = deficit_score(h, phase, moving)
    if os.environ.get("THEMIS_CLEARANCE_DIAG") == "1":
        count = getattr(swing_clearance_deficit, "_audit_calls", 0) + 1
        swing_clearance_deficit._audit_calls = count
        if count % 24 == 0:
            print(
                "PHASE_CLEARANCE_DIAG",
                "step=",
                count,
                "penalized_envs=",
                int((score > 0).sum()),
                "deficit_mean=",
                float(score.mean()),
                "height_max=",
                float(h.max()),
                flush=True,
            )
    return score


def forward_narrow_knees(env, asset_cfg, min_width=0.165, width_scale=0.05):
    """Penalize very narrow knees during mostly straight, faster forward commands."""
    robot = env.scene[asset_cfg.name]
    knees = robot.data.body_pos_w[:, asset_cfg.body_ids]
    forward = torch.zeros_like(robot.data.root_pos_w)
    forward[:, 0] = 1.0
    heading = quat_rotate(robot.data.root_quat_w, forward)[:, :2]
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=-1)
    width = ((knees[:, 0, :2] - knees[:, 1, :2]) * lateral).sum(-1)
    cmd = env.command_manager.get_command("base_velocity")
    forward_gate = ((cmd[:, 0] - 0.2) / 0.2).clamp(0.0, 1.0)
    sideways_gate = (1.0 - cmd[:, 1].abs() / 0.2).clamp(0.0, 1.0)
    turning_gate = (1.0 - cmd[:, 2].abs() / 0.4).clamp(0.0, 1.0)
    return (
        torch.relu((min_width - width) / width_scale).clamp(max=2.0).square()
        * forward_gate
        * sideways_gate
        * turning_gate
    )


def forward_gate(env):
    cmd = env.command_manager.get_command("base_velocity")
    return (
        ((cmd[:, 0] - 0.15) / 0.2).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.15).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.25).clamp(0.0, 1.0)
    )


def forward_toe_in(env, asset_cfg, tolerance_rad=0.05236, scale_rad=0.12):
    robot = env.scene[asset_cfg.name]
    quat = robot.data.body_quat_w[:, asset_cfg.body_ids]
    local = torch.zeros((*quat.shape[:-1], 3), device=quat.device, dtype=quat.dtype)
    local[..., 2] = 1.0
    toe = quat_rotate(quat, local)[..., :2]
    root_local = torch.zeros_like(robot.data.root_pos_w)
    root_local[:, 0] = 1.0
    heading = quat_rotate(robot.data.root_quat_w, root_local)[:, :2]
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    cross = heading[:, None, 0] * toe[..., 1] - heading[:, None, 1] * toe[..., 0]
    dot = (heading[:, None, :] * toe).sum(dim=-1)
    angle = torch.atan2(cross, dot)
    inward = torch.stack((-angle[:, 0], angle[:, 1]), dim=-1)
    return ((inward - tolerance_rad).clamp_min(0.0) / scale_rad).clamp(max=2.0).square().mean(
        dim=-1
    ) * forward_gate(env)


def straight_drift(env):
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command("base_velocity")
    gate = (
        ((cmd[:, 0] - 0.04) / 0.1).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 1].abs() / 0.15).clamp(0.0, 1.0)
        * (1.0 - cmd[:, 2].abs() / 0.25).clamp(0.0, 1.0)
    )
    vy = robot.data.root_lin_vel_b[:, 1]
    wz = robot.data.root_ang_vel_b[:, 2]
    return ((vy / 0.15).square() + (wz / 0.25).square()).clamp(max=4.0) * gate


def hip_knee_action_smooth(env):
    term = env.action_manager.get_term("joint_pos")
    ids = [term._joint_names.index(j + "_" + side) for j in ("HIP_PITCH", "KNEE_PITCH") for side in "LR"]
    delta = env.action_manager.action[:, ids] - env.action_manager.prev_action[:, ids]
    return delta.square().sum(dim=-1)


def maneuver_arm_split(env, asset_cfg, tau=0.8):
    """Penalize the *held* fore-aft arm offset (one hand forward, one back), not the swing.

    Signed wrist split along the heading is low-passed over ~one gait cycle; natural
    anti-phase swing averages to ~0, the scissor pose seen in turns/side-steps does not.
    A soft cap on the instantaneous split keeps extreme reach in check.
    """
    robot = env.scene[asset_cfg.name]
    bodies = robot.data.body_pos_w[:, asset_cfg.body_ids]
    diff = bodies[:, 0] - bodies[:, 2] - (bodies[:, 1] - bodies[:, 3])
    axis = torch.zeros_like(diff)
    axis[:, 0] = 1.0
    heading = quat_rotate(robot.data.root_quat_w, axis)[:, :2]
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    split = (diff[:, :2] * heading).sum(dim=-1)
    ema = getattr(env, "_arm_split_ema", None)
    if ema is None or ema.shape != split.shape:
        ema = split.clone()
    ema = torch.where(env.episode_length_buf <= 1, split, ema)
    ema = ema + env.step_dt / tau * (split - ema)
    env._arm_split_ema = ema.detach()
    cmd = env.command_manager.get_command("base_velocity")
    moving = ((cmd.norm(dim=-1) - 0.05) / 0.1).clamp(0.0, 1.0)
    held = ((ema.abs() - 0.03).clamp_min(0.0) / 0.1).square()
    reach = ((split.abs() - 0.16).clamp_min(0.0) / 0.1).square()
    return (held + 0.3 * reach) * moving


def fast_forward_jump(env, action_scale=0.5):
    term = env.action_manager.get_term("joint_pos")
    ids = [
        term._joint_names.index(f"{joint}_{side}") for joint in ("HIP_PITCH", "KNEE_PITCH") for side in "LR"
    ]
    delta = (
        action_scale * (env.action_manager.action[:, ids] - env.action_manager.prev_action[:, ids]).abs()
    )
    cmd = env.command_manager.get_command("base_velocity")
    speed = torch.maximum(
        cmd[:, 0].abs() / 0.6, torch.maximum(cmd[:, 1].abs() / 0.3, cmd[:, 2].abs() / 0.5)
    )
    gate = (0.4 + 0.6 * ((cmd[:, 0] - 0.35) / 0.25).clamp(0.0, 1.0)) * ((speed - 0.1) / 0.2).clamp(0.0, 1.0)
    excess = (delta - 0.25).clamp_min(0.0) / 0.25
    cost = torch.where(excess <= 1.0, excess.square(), 2.0 * excess - 1.0)
    return cost.mean(dim=-1) * gate


KNEE_CLIP = -0.15


def _knee_ids(env):
    term = env.action_manager.get_term("joint_pos")
    return [term._joint_names.index(f"KNEE_PITCH_{s}") for s in "LR"]


def knee_clip_ride(env):
    """Raw knee target past the straight-knee clip; any time, not only standing."""
    raw = env.action_manager.get_term("joint_pos").unclipped_targets[:, _knee_ids(env)]
    return ((raw - KNEE_CLIP).clamp_min(0.0) / 0.2).clamp_max(3.0).square().sum(dim=-1)


SMOKE = os.environ.get("THEMIS_NATURAL_ARMS_SMOKE") == "1"


def _check_smoke(env, name, value, active=None):
    if SMOKE:
        if not torch.isfinite(value).all().item():
            raise RuntimeError(f"Non-finite raw reward: {name}")
        if env.common_step_counter % 24 == 0:
            selected = value[active] if active is not None else value
            mean = selected.mean().item() if len(selected) else 0.0
            print(
                f"NATURAL_ARMS_RAW {name} max={value.abs().max().item():.8f} active={len(selected)} mean={mean:.8f}",
                flush=True,
            )
    return value


def _ids(env, names):
    jn = env.scene["robot"].data.joint_names
    return [jn.index(n) for n in names]


def stand_knee_range(env):
    robot = env.scene["robot"]
    knee = robot.data.joint_pos[:, _ids(env, ("KNEE_PITCH_L", "KNEE_PITCH_R"))]
    cmd = env.command_manager.get_command("base_velocity")
    error = (-0.5 - knee).clamp_min(0.0) + (knee + 0.25).clamp_min(0.0)
    value = (error / 0.15).square().sum(dim=-1) * command_is_stand(cmd)
    return _check_smoke(env, "stand_knee_bend", value)


SP_DEFAULT = -0.1995


def _ema(env, key, x, tau):
    buf = getattr(env, key, None)
    if buf is None or buf.shape != x.shape:
        buf = x.clone()
    reset = (env.episode_length_buf <= 1).view(-1, *[1] * (x.dim() - 1))
    buf = torch.where(reset, x, buf)
    buf = buf + env.step_dt / tau * (x - buf)
    setattr(env, key, buf.detach())
    return buf


def _arm_movement_weight(env):
    cmd = env.command_manager.get_command("base_velocity")
    return ((cmd.norm(dim=-1) - 0.05) / 0.1).clamp(0.0, 1.0)


def arm_pitch_center(env, tau=0.8, band=0.05):
    q = env.scene["robot"].data.joint_pos[:, _ids(env, ["SHOULDER_PITCH_L", "SHOULDER_PITCH_R"])]
    mean = _ema(env, "_arm_center_ema", q.mean(dim=-1), tau)
    value = (((mean - SP_DEFAULT).abs() - band).clamp_min(0.0) / 0.1).square() * _arm_movement_weight(env)
    return _check_smoke(env, "arm_pitch_center", value)


def arm_contra_swing(env, sigma=0.12):
    """Track a bounded contralateral shoulder reference in forward walking."""
    q = env.scene["robot"].data.joint_pos
    sp = q[:, _ids(env, ["SHOULDER_PITCH_L", "SHOULDER_PITCH_R"])]
    hip = q[:, _ids(env, ["HIP_PITCH_L", "HIP_PITCH_R"])]
    cmd = env.command_manager.get_command("base_velocity")
    forward = cmd[:, 0]
    gain = 0.16 + 0.1 * (forward / 0.6).clamp(0.0, 1.0)
    offset = (gain * (hip[:, 1] - hip[:, 0])).clamp(-0.26, 0.26)
    desired = torch.stack((SP_DEFAULT + offset, SP_DEFAULT - offset), dim=-1)
    err = (sp - desired).square().sum(dim=-1)
    walking = ((forward - 0.08) / 0.12).clamp(0.0, 1.0)
    straight = (1.0 - cmd[:, 1].abs() / 0.2).clamp(0.0, 1.0) * (1.0 - cmd[:, 2].abs() / 0.5).clamp(0.0, 1.0)
    value = torch.exp(-err / sigma**2) * walking * straight
    return _check_smoke(env, "arm_contra_swing", value, walking * straight >= 0.5)


def arm_offplane(env, band=0.08):
    robot = env.scene["robot"]
    ids = _ids(
        env,
        [
            "SHOULDER_ROLL_L",
            "SHOULDER_ROLL_R",
            "SHOULDER_YAW_L",
            "SHOULDER_YAW_R",
            "ELBOW_YAW_L",
            "ELBOW_YAW_R",
        ],
    )
    dev = (robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]).abs()
    value = ((dev - band).clamp_min(0.0) / 0.1).square().sum(dim=-1) * _arm_movement_weight(env)
    return _check_smoke(env, "arm_offplane", value)


def arm_target_jerk(env):
    term = env.action_manager.get_term("joint_pos")
    ids = [i for (i, n) in enumerate(term._joint_names) if n.startswith(("SHOULDER_", "ELBOW_"))]
    a = env.action_manager.action[:, ids]
    prev = env.action_manager.prev_action[:, ids]
    prev2 = getattr(env, "_arm_prev2_action", None)
    if prev2 is None or prev2.shape != a.shape:
        prev2 = prev.clone()
    prev2 = torch.where((env.episode_length_buf <= 2).unsqueeze(-1), prev, prev2)
    jerk = (a - 2.0 * prev + prev2).square().sum(dim=-1)
    env._arm_prev2_action = prev.detach().clone()
    return _check_smoke(env, "arm_target_jerk", jerk)


def stand_root_pitch(env):
    (w, x, y, z) = env.scene["robot"].data.root_quat_w.unbind(dim=-1)
    pitch = torch.asin((2.0 * (w * y - z * x)).clamp(-1.0, 1.0))
    cmd = env.command_manager.get_command("base_velocity")
    excess = (pitch.abs() - math.radians(2.0)).clamp_min(0.0)
    value = (excess / math.radians(5.0)).square() * command_is_stand(cmd)
    return _check_smoke(env, "stand_root_pitch", value)


def stand_root_xy_speed(env):
    vx_vy = env.scene["robot"].data.root_lin_vel_w[:, :2]
    cmd = env.command_manager.get_command("base_velocity")
    value = (vx_vy / 0.15).square().sum(dim=-1) * command_is_stand(cmd)
    return _check_smoke(env, "stand_root_xy_speed", value)


def forward_overspeed(env):
    vx_command = env.command_manager.get_command("base_velocity")[:, 0]
    vx_measured = env.scene["robot"].data.root_lin_vel_b[:, 0]
    excess = (vx_measured.abs() - 1.1 * vx_command.abs()).clamp_min(0.0)
    value = (excess / 0.1).square() * (vx_command > 0.05)
    return _check_smoke(env, "forward_overspeed", value)


def _smooth_l1(value):
    value = value.abs()
    return torch.where(value <= 1.0, 0.5 * value.square(), value - 0.5)


# Conservative bounds of the ACTUAL FOOT_L/R collision meshes in FOOT local
# coordinates (metres). Local z points toward the toe, x toward the sole.
# These are not ankle angles and do not constrain foot Pitch or Roll to zero.
FOOT_BOX = tuple((x, y, z) for x in (-0.0070, 0.0545)
                 for y in (-0.0501, 0.0501) for z in (-0.0775, 0.1703))


def foot_box_world(pos, quat):
    offsets = pos.new_tensor(FOOT_BOX).expand(*pos.shape[:-1], 8, 3)
    rotations = quat.unsqueeze(-2).expand(*quat.shape[:-1], 8, 4)
    return quat_rotate(rotations, offsets) + pos.unsqueeze(-2)


def foot_box_gap(boxes, quat):
    """Signed horizontal separating-axis gap and world-vertical gap, in metres.

    Two oriented mesh bounds, NOT just foot-origin distance. Subset of box
    projection axes is conservative under large tilt: it may warn early, never
    certifies actual mesh clearance. Physical self-collision remains essential.
    """
    local = boxes.new_tensor(((0., 1., 0.), (0., 0., 1.)))
    directions = quat_rotate(quat.unsqueeze(-2).expand(*quat.shape[:-1], 2, 4),
                             local.expand(*quat.shape[:-1], 2, 3))[..., :2]
    axes = torch.stack((-directions[..., 1], directions[..., 0]), dim=-1).flatten(1, 2)
    norm = axes.norm(dim=-1, keepdim=True)
    fallback = axes.new_tensor((1., 0.)).expand_as(axes)
    axes = torch.where(norm > 1e-6, axes / norm.clamp_min(1e-6), fallback)
    projections = torch.einsum("nfpc,nac->nfpa", boxes[..., :2], axes)
    lo, hi = projections.amin(dim=2), projections.amax(dim=2)
    horizontal = torch.maximum(lo[:, 0] - hi[:, 1], lo[:, 1] - hi[:, 0]).amax(-1)
    zlo, zhi = boxes[..., 2].amin(-1), boxes[..., 2].amax(-1)
    vertical = torch.maximum(zlo[:, 0] - zhi[:, 1], zlo[:, 1] - zhi[:, 0])
    return horizontal, vertical


def feet_proximity(env, asset_cfg, horizontal_margin=0.015, vertical_margin=0.01):
    """Light pre-contact cost in ALL directions, including side steps/turns.

    A lifted foot can pass above the other foot when its 3-D bounds clear it.
    No fixed stance width, target rewriting or restriction on landing Pitch.
    """
    data = env.scene[asset_cfg.name].data
    quat = data.body_quat_w[:, asset_cfg.body_ids]
    boxes = foot_box_world(data.body_pos_w[:, asset_cfg.body_ids], quat)
    xy_gap, z_gap = foot_box_gap(boxes, quat)
    deficit = -torch.maximum(xy_gap - horizontal_margin, z_gap - vertical_margin)
    return _smooth_l1(deficit.clamp_min(0.) / 0.03)


def straight_leg_alignment(env, asset_cfg, knee_cfg, toe_tolerance=0.08727,
                           shin_tolerance=0.04):
    """Soft toe-in/shin-convergence cost for BOTH forward and backward walking.

    Release during turns, side steps and balance recovery. Do not force knees
    apart: penalize feet converging inward relative to the knee pivots, allowing
    4 cm of natural width difference and 0.08727 rad of toe-in before any cost.
    """
    data = env.scene[asset_cfg.name].data
    quat = data.body_quat_w[:, asset_cfg.body_ids]
    toe_axis = quat.new_tensor((0., 0., 1.)).expand(*quat.shape[:-1], 3)
    toe = quat_rotate(quat, toe_axis)[..., :2]
    root_axis = data.root_pos_w.new_tensor((1., 0., 0.)).expand_as(data.root_pos_w)
    heading = quat_rotate(data.root_quat_w, root_axis)[:, :2]
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=-1)
    angle = torch.atan2(heading[:, None, 0] * toe[..., 1] - heading[:, None, 1] * toe[..., 0],
                        (heading[:, None, :] * toe).sum(-1))
    inward = torch.stack((-angle[:, 0], angle[:, 1]), dim=-1)
    toe_cost = _smooth_l1((inward - toe_tolerance).clamp_min(0.) / 0.15).mean(-1)
    centers = foot_box_world(data.body_pos_w[:, asset_cfg.body_ids], quat).mean(-2)
    knees = data.body_pos_w[:, knee_cfg.body_ids]
    foot_width = ((centers[:, 0, :2] - centers[:, 1, :2]) * lateral).sum(-1)
    knee_width = ((knees[:, 0, :2] - knees[:, 1, :2]) * lateral).sum(-1)
    shin_cost = _smooth_l1((knee_width - foot_width - shin_tolerance).clamp_min(0.) / 0.06)
    cmd = env.command_manager.get_command("base_velocity")
    ordinary = ((cmd[:, 0].abs() > 0.04) & (cmd[:, 1].abs() < 0.04) & (cmd[:, 2].abs() < 0.08)
                & (data.projected_gravity_b[:, :2].norm(dim=-1) < 0.15)
                & (data.root_ang_vel_b.norm(dim=-1) < 0.7) & (data.root_lin_vel_b[:, 1].abs() < 0.15))
    return (toe_cost + 0.5 * shin_cost) * ordinary


def ordinary_roll_cost(q, dq, raw_target, cmd, gravity, angular, linear):
    """Soft joint-Roll centering, distinct from keeping the sole level.

    No new limit or target rewriting. Permit normal small Roll and release the
    objective during side-stepping, turning or a large balance correction.
    Include requests BEFORE clipping so clipping cannot hide a large command.
    All angles are radians; velocities are rad/s or m/s.
    """
    straight = (cmd[:, 1].abs() < 0.04) & (cmd[:, 2].abs() < 0.08)
    balanced = ((gravity[:, :2].norm(dim=-1) < 0.15)
                & (angular.norm(dim=-1) < 0.7) & (linear[:, 1].abs() < 0.15))
    actual = _smooth_l1((q.abs() - 0.04).clamp_min(0.0) / 0.05).mean(-1)
    request = _smooth_l1((raw_target.abs() - 0.10).clamp_min(0.0) / 0.20).mean(-1)
    rate = _smooth_l1((dq.abs() - 0.50).clamp_min(0.0) / 0.80).mean(-1)
    return (actual + 0.25 * request + 0.10 * rate) * straight * balanced


def ordinary_ankle_roll(env):
    data = env.scene["robot"].data
    term = env.action_manager.get_term("joint_pos")
    if not hasattr(env, "_ordinary_roll_indices"):
        names = ["ANKLE_ROLL_L", "ANKLE_ROLL_R"]
        env._ordinary_roll_indices = (_ids(env, names), [term._joint_names.index(n) for n in names])
    joints, targets = env._ordinary_roll_indices
    return ordinary_roll_cost(data.joint_pos[:, joints], data.joint_vel[:, joints],
                              term.unclipped_targets[:, targets],
                              env.command_manager.get_command("base_velocity"),
                              data.projected_gravity_b, data.root_ang_vel_b, data.root_lin_vel_b)


def backward_arm_excess(env):
    """Gently bound excessive elbow lift; retain alternating shoulder swing.

    Penalize bilateral shoulder CENTER, not each shoulder's instantaneous angle.
    Do not freeze elbows or impose a hand pose on recovery or turning.
    """
    data = env.scene["robot"].data
    cmd = env.command_manager.get_command("base_velocity")
    elbows = _ids(env, ["ELBOW_PITCH_L", "ELBOW_PITCH_R"])
    shoulders = _ids(env, ["SHOULDER_PITCH_L", "SHOULDER_PITCH_R"])
    elbow = data.joint_pos[:, elbows] - data.default_joint_pos[:, elbows]
    center = (data.joint_pos[:, shoulders] - data.default_joint_pos[:, shoulders]).mean(-1)
    active = ((cmd[:, 0] < -0.04) & (cmd[:, 1].abs() < 0.04) & (cmd[:, 2].abs() < 0.08)
              & (data.projected_gravity_b[:, :2].norm(dim=-1) < 0.15)
              & (data.root_ang_vel_b.norm(dim=-1) < 0.7))
    return active * (_smooth_l1((elbow.abs() - 0.25).clamp_min(0) / 0.25).mean(-1)
                     + 0.25 * _smooth_l1((center.abs() - 0.15).clamp_min(0) / 0.20))


def maneuver_arm_split_only(env, asset_cfg, tau=0.8):
    value = maneuver_arm_split(env, asset_cfg, tau)
    cmd = env.command_manager.get_command("base_velocity")
    # The original helper also applies to forward/backward motion. This variant
    # deliberately leaves ordinary alternating walking arms unconstrained.
    maneuver = (cmd[:, 1].abs() > 0.06) | (cmd[:, 2].abs() > 0.12)
    return value * maneuver
