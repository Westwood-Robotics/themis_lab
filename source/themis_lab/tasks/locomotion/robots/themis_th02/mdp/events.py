"""Factory-stance and reference resets; training perturbations."""

from __future__ import annotations
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import push_by_setting_velocity
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.math import quat_from_angle_axis
from . import ACTUATION_DIR
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from legged_lab.envs import ManagerBasedAnimationEnv
    from legged_lab.managers.animation_manager import AnimationTerm

import json
import torch

ROOT_QUAT = (0.9997355, 0.0, -0.023, 0.0)

VENDOR_STANCE = {
    "HIP_PITCH_L": 0.257,
    "HIP_PITCH_R": 0.258,
    "KNEE_PITCH_L": -0.557,
    "KNEE_PITCH_R": -0.561,
    "ANKLE_PITCH_L": 0.282,
    "ANKLE_PITCH_R": 0.277,
    "HIP_ROLL_L": 0.0,
    "HIP_ROLL_R": 0.0,
    "HIP_YAW_L": 0.0,
    "HIP_YAW_R": 0.0,
    "ANKLE_ROLL_L": 0.0,
    "ANKLE_ROLL_R": 0.0,
}

FK = json.loads((ACTUATION_DIR / "factory_takeover_fk.json").read_text(encoding="utf-8"))["legs"]


def factory_sole_height(q, orientation, names):
    """Lowest collision-mesh point relative to the root, for the new q batch."""
    height = []
    start = matrix_from_quat(orientation)
    for leg in FK:
        p = q.new_zeros((len(q), 3))
        R = start
        for joint in leg["joints"]:
            p = p + (R @ q.new_tensor(joint["pos"])).reshape(-1, 3)
            R = R @ q.new_tensor(joint["rot"])
            theta = q[:, names.index(joint["name"])] - joint["ref"]
            axis = q.new_tensor(joint["axis"]).expand(len(q), -1)
            rotation = matrix_from_quat(quat_from_angle_axis(theta, axis))
            a = q.new_tensor(joint["anchor"])
            p = p + (R @ (a - rotation @ a).unsqueeze(-1)).squeeze(-1)
            R = R @ rotation
        height.append((p[:, 2:3] + R[:, 2, :] @ q.new_tensor(leg["points"]).T).amin(dim=1))
    return torch.stack(height, dim=1)


def reset_from_ref(
    env: ManagerBasedAnimationEnv,
    env_ids: torch.Tensor,
    animation: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.1,
):
    robot: Articulation = env.scene[asset_cfg.name]
    animation_term: AnimationTerm = env.animation_manager.get_term(animation)
    offset = torch.tensor([0.0, 0.0, height_offset], device=env.device, dtype=torch.float32).unsqueeze(0)
    position = animation_term.get_root_pos_w(env_ids)[:, 0, :] + env.scene.env_origins[env_ids, :] + offset
    orientation = animation_term.get_root_quat(env_ids)[:, 0, :]
    lin_vel = animation_term.get_root_vel_w(env_ids)[:, 0, :]
    ang_vel = animation_term.get_root_ang_vel_w(env_ids)[:, 0, :]
    pos = torch.cat([position, orientation], dim=-1)
    vel = torch.cat([lin_vel, ang_vel], dim=-1)
    robot.write_root_pose_to_sim(pos, env_ids=env_ids)
    robot.write_root_velocity_to_sim(vel, env_ids=env_ids)
    dof_pos = animation_term.get_dof_pos(env_ids)[:, 0, :]
    dof_vel = animation_term.get_dof_vel(env_ids)[:, 0, :]
    robot.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)


def reset_vendor_stance(
    env, env_ids, animation, asset_cfg=None, height_offset=0.1, fraction=0.35, noise=0.04
):
    """Keep reference resets and schedule a zero command for the measured stance subset."""
    if env_ids is None or len(env_ids) == 0:
        return
    reference_params = {"animation": animation, "height_offset": height_offset}
    if asset_cfg is not None:
        reference_params["asset_cfg"] = asset_cfg
    reset_from_ref(env, env_ids, **reference_params)
    if not hasattr(env, "_ground_control_ground_pending"):
        with torch.inference_mode(False):
            env._ground_control_ground_pending = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            env._ground_control_ground_selected = torch.zeros_like(env._ground_control_ground_pending)
    sample = torch.rand(len(env_ids), device=env.device) < fraction
    env._ground_control_ground_selected[env_ids] = sample
    env._ground_control_ground_pending[env_ids] = sample
    pick = env_ids[sample]
    if len(pick) == 0:
        return
    robot = env.scene["robot" if asset_cfg is None else asset_cfg.name]
    q = robot.data.default_joint_pos[pick].clone()
    names = robot.joint_names
    for name, value in VENDOR_STANCE.items():
        q[:, names.index(name)] = value
    q += (torch.rand_like(q) * 2.0 - 1.0) * noise
    q = q.clamp(robot.data.soft_joint_pos_limits[pick, :, 0], robot.data.soft_joint_pos_limits[pick, :, 1])
    root = robot.data.default_root_state[pick].clone()
    root[:, :3] = env.scene.env_origins[pick]
    orientation = q.new_tensor(ROOT_QUAT)
    root[:, 3:7] = orientation / orientation.norm()
    root[:, 7:] = 0.0
    soles = factory_sole_height(q, root[:, 3:7], names)
    root[:, 2] += 0.003 - soles.min(dim=1).values
    if not hasattr(env, "_factory_takeover_reset_logged"):
        print(
            "FACTORY_TAKEOVER_RESET",
            len(pick),
            "root_z_from_ground",
            (root[:, 2] - env.scene.env_origins[pick, 2]).min().item(),
            "min_sole_proxy",
            float((soles - soles.min(dim=1, keepdim=True).values + 0.003).min()),
            flush=True,
        )
        env._factory_takeover_reset_logged = True
    robot.write_root_state_to_sim(root, env_ids=pick)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=pick)


def staged_push(
    env, env_ids, velocity_range, asset_cfg=SceneEntityCfg("robot"),
    start_iteration=9500, end_iteration=10500, initial_scale=1.0, final_scale=1.25,
):
    iteration = env.common_step_counter / 24.0
    frac = min(max((iteration - start_iteration) / (end_iteration - start_iteration), 0.0), 1.0)
    scale = initial_scale + (final_scale - initial_scale) * frac
    if scale == 0.0:
        return
    ranges = {axis: (lo * scale, hi * scale) for (axis, (lo, hi)) in velocity_range.items()}
    return push_by_setting_velocity(env, env_ids, ranges, asset_cfg)
