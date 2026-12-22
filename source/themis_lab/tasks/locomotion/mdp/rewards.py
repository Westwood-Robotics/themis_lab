"""Reusable biped contact, stance, step-width and clock rewards."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp import joint_deviation_l1

from .phase import _phase, command_is_stand


def _moving(env, command_name, threshold):
    command = env.command_manager.get_command(command_name)
    return command[:, :2].norm(dim=-1) + command[:, 2].abs() > threshold


def feet_air_time_biped(env, command_name, threshold, sensor_cfg, command_threshold=0.1):
    """Isaac Lab ``feet_air_time_positive_biped`` that also counts in-place turning as moving."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.int().sum(dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    return reward.clamp(max=threshold) * _moving(env, command_name, command_threshold)


def standing_deviation(env, command_name, asset_cfg, command_threshold=0.06, max_base_speed=None):
    command = env.command_manager.get_command(command_name)
    standing = (torch.linalg.vector_norm(command[:, :2], dim=-1) < command_threshold) & (
        command[:, 2].abs() < command_threshold
    )
    if max_base_speed is not None:
        speed = torch.linalg.vector_norm(env.scene[asset_cfg.name].data.root_lin_vel_b[:, :2], dim=-1)
        standing &= speed < max_base_speed
    return joint_deviation_l1(env, asset_cfg) * standing


def quat_rotate(quat, vector):
    """Rotate vectors by unit wxyz quaternions, retaining gradients."""
    imaginary = quat[..., 1:]
    cross = 2.0 * torch.cross(imaginary, vector, dim=-1)
    return vector + quat[..., :1] * cross + torch.cross(imaginary, cross, dim=-1)


def feet_width_l2(env, asset_cfg, min_width=0.12, max_width=0.32):
    robot = env.scene[asset_cfg.name]
    quat = robot.data.root_quat_w
    forward = torch.zeros(quat.shape[:-1] + (3,), device=quat.device, dtype=quat.dtype)
    forward[..., 0] = 1
    forward = quat_rotate(quat, forward)
    xy = forward[..., :2] / forward[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-06)
    lateral = torch.stack((-xy[..., 1], xy[..., 0]), dim=-1)
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    width = ((feet[:, 0, :2] - feet[:, 1, :2]) * lateral).sum(dim=-1)
    return (torch.relu(min_width - width) / min_width).square() + (
        torch.relu(width - max_width) / max_width
    ).square()


def _standing(env, command_name, threshold):
    command = env.command_manager.get_command(command_name)
    return (command[:, :2].norm(dim=-1) < threshold) & (command[:, 2].abs() < threshold)


def standstill_still_exp(env, command_name, asset_cfg, std=1.0, threshold=0.06, max_base_speed=None):
    """Positive reward in [0, 1] for still joints while commanded to stand; 0 otherwise.

    Replaces the ``standstill_joint_vel`` penalty. Under exploration noise that penalty made standing
    worth less than ending the episode, and gait_v3b learned to pitch back past the 60 deg
    termination within ~0.9 s of every standing command (iterations 3000-6000, ~19.5 % of episodes).
    A positive reward never pays for terminating early. ``std`` 1 rad/s keeps a gradient over the
    training-noise range (RMS ~1.2 rad/s) as well as near the still pose.
    With ``max_base_speed`` the reward is off while the base moves faster than that (m/s), e.g. after
    a push, so that it does not discourage recovery steps.
    """
    robot = env.scene[asset_cfg.name]
    active = _standing(env, command_name, threshold)
    if max_base_speed is not None:
        active &= robot.data.root_lin_vel_b[:, :2].norm(dim=-1) < max_base_speed
    speed = robot.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.exp(-speed.square().mean(dim=-1) / std**2) * active


def long_double_support(
    env, command_name, sensor_cfg, threshold=0.25, max_excess=0.5, command_threshold=0.1
):
    """Seconds by which the current double support exceeds ``threshold`` under a moving command.

    gait_v4b met small side-step / backward commands by standing, and turned in place with both feet
    down (92-100 % double support, 0-4 touchdowns in 4 s); walking also stayed at 65-70 % double
    support. A short double support between steps costs nothing.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    excess = (contact_time.min(dim=1)[0] - threshold).clamp(0.0, max_excess)
    return excess * _moving(env, command_name, command_threshold)


def feet_contact_yaw_rate(env, sensor_cfg, asset_cfg):
    """Sum of |yaw rate| of the feet that touch the ground (rad/s).

    ``feet_slide`` only sees linear foot velocity, so twisting on planted feet was free; gait_v4b
    turned in place that way instead of stepping.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    yaw_rate = env.scene[asset_cfg.name].data.body_ang_vel_w[:, asset_cfg.body_ids, 2].abs()
    return (yaw_rate * in_contact).sum(dim=1)


def fore_aft_mode(command, vx_deadband=0.01, yaw_deadband=0.02):
    return (command[:, 0].abs() < vx_deadband) & (command[:, 2].abs() < yaw_deadband)


def feet_fore_aft_offset(env, command_name, asset_cfg, tolerance=0.03, vx_deadband=0.01, yaw_deadband=0.02):
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat

    command = env.command_manager.get_command(command_name)
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids]
    delta = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), feet[:, 0] - feet[:, 1])
    return (delta[:, 0].abs() - tolerance).clamp_min(0) * fore_aft_mode(command, vx_deadband, yaw_deadband)


def phase_contact_motion(
    env, sensor_cfg, asset_cfg, air_ratio=0.4, transition=0.04, force_scale=20.0, speed_scale=0.2
):
    phase = torch.remainder(_phase(env)[:, None] + torch.tensor([0.0, 0.5], device=env.device), 1.0)
    signed = torch.minimum(phase, 1 - phase)
    swing = torch.minimum(signed / transition, (air_ratio - phase) / transition).clamp(0.0, 1.0)
    stance = 1.0 - swing
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids].norm(dim=-1)
    v = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    no_force = torch.exp(-(f / force_scale).square())
    planted_force = 1.0 - no_force
    still = torch.exp(-(v / speed_scale).square())
    cmd = env.command_manager.get_command("base_velocity")
    moving = ~command_is_stand(cmd)
    return (swing * no_force + stance * still * planted_force).mean(dim=-1) * moving
