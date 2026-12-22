"""Mirror the THEMIS policy and critic observations, including the gait clock."""

from functools import lru_cache
from math import prod

import torch


KINDS = {
    "HEAD_YAW",
    "HEAD_PITCH",
    "HIP_YAW",
    "HIP_ROLL",
    "HIP_PITCH",
    "KNEE_PITCH",
    "ANKLE_PITCH",
    "ANKLE_ROLL",
    "SHOULDER_PITCH",
    "SHOULDER_ROLL",
    "SHOULDER_YAW",
    "ELBOW_PITCH",
    "ELBOW_YAW",
    "WRIST_PITCH",
    "WRIST_YAW",
}

POSITIVE = {"HEAD_PITCH", "HIP_PITCH", "KNEE_PITCH", "ANKLE_PITCH", "SHOULDER_PITCH"}


def opposite(name):
    if name.endswith(("_L", "_R")):
        return name[:-2] + ("_R" if name.endswith("_L") else "_L")
    return name


@lru_cache(maxsize=16)
def _joint_mapping(names, device):
    if len(names) != 28 or len(set(names)) != 28:
        raise ValueError("THEMIS symmetry requires exactly 28 unique controlled joints")
    kinds = [n[:-2] if n.endswith(("_L", "_R")) else n for n in names]
    if set(kinds) != KINDS:
        raise ValueError(f"Unknown THEMIS joint contract: {names}")
    permutation = torch.tensor([names.index(opposite(n)) for n in names], device=device)
    signs = torch.tensor([1.0 if k in POSITIVE else -1.0 for k in kinds], device=device)
    return (permutation, signs)


def joint_mapping(names, device):
    return _joint_mapping(tuple(names), str(device))


def mirror_joints(values, names):
    (permutation, signs) = joint_mapping(names, values.device)
    return values[..., permutation] * signs


def scan_permutation(env, sensor_name='height_scanner'):
    """Ray index mirrored across the sagittal plane: ray (x, y) -> ray (x, -y), yaw-aligned grid."""
    permutation = getattr(env, '_themis_scan_permutation', None)
    if permutation is None:
        starts = env.scene.sensors[sensor_name].ray_starts[0, :, :2]
        mirrored = starts * starts.new_tensor([1., -1.])
        permutation = torch.cdist(mirrored, starts).argmin(dim=1)
        if not torch.allclose(starts[permutation], mirrored, atol=1e-5):
            raise ValueError('Height scan grid must be symmetric about the sagittal plane')
        env._themis_scan_permutation = permutation
    return permutation


def mirror_term(values, name, names, scan_permutation=None):
    if name in ('joint_pos', 'joint_vel', 'actions'):
        width = 28
        result = mirror_joints(values.reshape(*values.shape[:-1], -1, width), names)
    elif name == 'key_body_pos_b':
        # Contract: foot L/R, wrist L/R, shoulder L/R in root coordinates.
        width = 18
        bodies = values.reshape(*values.shape[:-1], -1, 6, 3)
        result = bodies[..., [1, 0, 3, 2, 5, 4], :] * values.new_tensor([1, -1, 1])
    elif name == 'height_scan':
        if scan_permutation is None:
            raise ValueError('height_scan reflection needs the scanner ray permutation')
        width = len(scan_permutation)
        result = values.reshape(*values.shape[:-1], -1, width)[..., scan_permutation]
    else:
        factors = {'base_lin_vel': [1, -1, 1], 'base_ang_vel': [-1, 1, -1],
                   'root_local_rot_tan_norm': [1, -1, 1, 1, -1, 1],
                   'velocity_commands': [1, -1, -1]}
        if name not in factors:
            raise ValueError(f'Unreviewed symmetry observation term: {name}')
        width = len(factors[name])
        result = values.reshape(*values.shape[:-1], -1, width) * values.new_tensor(factors[name])
    if values.shape[-1] % width:
        raise ValueError(f'Invalid history dimensions for {name}')
    return result.reshape_as(values)


def _mirror_group(values, term_names, term_dims, joint_names, scan):
    pieces = []
    widths = [prod(dim) for dim in term_dims]
    for name, part in zip(term_names, values.split(widths, dim=-1), strict=True):
        if name == "gait_phase":
            if part.shape[-1] % 2:
                raise ValueError("Expected sin/cos pairs for each gait phase history frame")
            # Swapping the feet advances their shared clock by half a cycle.
            pieces.append(-part)
        else:
            pieces.append(mirror_term(part, name, joint_names, scan))
    return torch.cat(pieces, dim=-1)


@torch.no_grad()
def compute_symmetric_states(env, obs=None, actions=None):
    env = env.unwrapped
    names = env.scene["robot"].joint_names
    obs_aug = None
    if obs is not None:
        obs_aug = obs.repeat(2)
        manager = env.observation_manager
        groups = ("policy", "critic")
        scan = scan_permutation(env) if any("height_scan" in manager.active_terms[g] for g in groups) else None
        for group in groups:
            obs_aug[group][obs.batch_size[0]:] = _mirror_group(
                obs[group], manager.active_terms[group], manager.group_obs_term_dim[group], names, scan
            )
    actions_aug = None if actions is None else torch.cat((actions, mirror_joints(actions, names)), dim=0)
    return obs_aug, actions_aug
