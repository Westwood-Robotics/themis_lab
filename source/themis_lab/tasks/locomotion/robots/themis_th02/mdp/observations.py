"""Policy, critic and discriminator measurements."""

from __future__ import annotations
from .ankle import measured_q_dq_from_actual
from dataclasses import MISSING
from ..symmetry import mirror_joints
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils
import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def root_local_rot_tan_norm(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    root_quat = robot.data.root_quat_w
    yaw_quat = math_utils.yaw_quat(root_quat)
    root_quat_local = math_utils.quat_mul(math_utils.quat_conjugate(yaw_quat), root_quat)
    root_rotm_local = math_utils.matrix_from_quat(root_quat_local)
    tan_vec = root_rotm_local[:, :, 0]
    norm_vec = root_rotm_local[:, :, 2]
    obs = torch.cat([tan_vec, norm_vec], dim=-1)
    return obs


def measured_joint_feedback(env):
    """Experimental full joint q/dq; actor only, never mutate physical state."""
    robot = env.scene["robot"]
    q = robot.data.joint_pos.clone()
    dq = robot.data.joint_vel.clone()
    for side in ("L", "R"):
        ids = [robot.joint_names.index("ANKLE_" + a + "_" + side) for a in ("PITCH", "ROLL")]
        (qhat, dqhat, valid) = measured_q_dq_from_actual(
            q[:, ids], dq[:, ids], side, model=robot.actuators["ankle_" + side].fitted
        )
        robot.actuators["ankle_" + side].invalid_state |= ~valid
        q[:, ids] = torch.where(valid[:, None], qhat, q[:, ids])
        dq[:, ids] = torch.where(valid[:, None], dqhat, dq[:, ids])
    return (q, dq)


def actor_joint_pos(env, asset_cfg=SceneEntityCfg("robot")):
    if asset_cfg.name != "robot":
        raise ValueError("expected robot articulation")
    (q, dq) = measured_joint_feedback(env)
    env._ground_control_paired_actor_feedback = (q, dq)
    return q[:, asset_cfg.joint_ids]


def actor_joint_vel(env, asset_cfg=SceneEntityCfg("robot")):
    if asset_cfg.name != "robot":
        raise ValueError("expected robot articulation")
    pair = getattr(env, "_ground_control_paired_actor_feedback", None)
    env._ground_control_paired_actor_feedback = None
    if pair is None:
        pair = measured_joint_feedback(env)
    (_, dq) = pair
    return dq[:, asset_cfg.joint_ids]


def key_body_pos_b(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    key_body_pos_w = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    root_pos_w = robot.data.root_pos_w
    root_quat = robot.data.root_quat_w
    num_key_bodies = key_body_pos_w.shape[1]
    num_envs = root_pos_w.shape[0]
    key_body_pos_b = math_utils.quat_apply_inverse(
        root_quat.unsqueeze(1).expand(-1, num_key_bodies, -1),
        key_body_pos_w - root_pos_w.unsqueeze(1).expand(-1, num_key_bodies, -1),
    )
    return key_body_pos_b.reshape(num_envs, -1)


def _keep(names):
    if len(names) != 28 or len(set(names)) != 28 or (not {"HEAD_YAW", "HEAD_PITCH"}.issubset(names)):
        raise ValueError("Expected full 28-joint THEMIS contract")
    return [i for (i, n) in enumerate(names) if n not in ("HEAD_YAW", "HEAD_PITCH")]


def joint_pos_nohead(env, asset_cfg=SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_pos[:, _keep(robot.joint_names)]


def joint_vel_nohead(env, asset_cfg=SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, _keep(robot.joint_names)]


ANG_VEL_REFLECTION = (-1.0, 1.0, -1.0)


def ref_disc_obs_mirrored(env, animation, mirror_probability=0.5):
    """Same layout as [ref_root_ang_vel_b, ref_joint_pos, ref_joint_vel] with flatten_steps_dim=False,
    i.e. (num_envs, num_steps, 3 + 2 * num_joints), mirrored for a random subset of environments."""
    term = env.animation_manager.get_term(animation)
    ang_vel = math_utils.quat_apply_inverse(term.get_root_quat(), term.get_root_ang_vel_w())
    (joint_pos, joint_vel) = (term.get_dof_pos(), term.get_dof_vel())
    names = env.scene["robot"].joint_names
    mirror = torch.rand(env.num_envs, 1, 1, device=ang_vel.device) < mirror_probability
    ang_vel = torch.where(mirror, ang_vel * ang_vel.new_tensor(ANG_VEL_REFLECTION), ang_vel)
    joint_pos = torch.where(mirror, mirror_joints(joint_pos, names), joint_pos)
    joint_vel = torch.where(mirror, mirror_joints(joint_vel, names), joint_vel)
    return torch.cat([ang_vel, joint_pos, joint_vel], dim=-1)


def mirrored_demo_nohead(env, animation, mirror_probability=0.5):
    full = ref_disc_obs_mirrored(env, animation, mirror_probability=mirror_probability)
    keep = _keep(env.scene["robot"].joint_names)
    if full.shape[-1] != 59:
        raise ValueError("Unexpected full demonstration feature layout")
    return full[..., [0, 1, 2] + [3 + i for i in keep] + [31 + i for i in keep]]
