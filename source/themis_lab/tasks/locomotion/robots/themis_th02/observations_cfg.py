"""Actor, critic and discriminator observations in their training order."""

from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg as Entity
from isaaclab.utils import configclass
from isaaclab.managers import ObservationGroupCfg as Group, ObservationTermCfg as Obs
from isaaclab.utils.noise import UniformNoiseCfg
from ...mdp import phase
from .mdp import observations


@configclass
class PolicyObs(Group):
    concatenate_terms = True
    concatenate_dim = -1
    enable_corruption = True
    history_length = 5
    flatten_history_dim = True
    base_ang_vel = Obs(
        func=isaac_mdp.base_ang_vel, noise=UniformNoiseCfg(operation="add", n_min=-0.2, n_max=0.2)
    )
    root_local_rot_tan_norm = Obs(
        func=observations.root_local_rot_tan_norm,
        noise=UniformNoiseCfg(operation="add", n_min=-0.05, n_max=0.05),
    )
    velocity_commands = Obs(func=isaac_mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = Obs(
        func=observations.actor_joint_pos, noise=UniformNoiseCfg(operation="add", n_min=-0.01, n_max=0.01)
    )
    joint_vel = Obs(
        func=observations.actor_joint_vel, noise=UniformNoiseCfg(operation="add", n_min=-1.5, n_max=1.5)
    )
    actions = Obs(func=isaac_mdp.last_action)
    gait_phase = Obs(func=phase.phase_observation)


@configclass
class CriticObs(Group):
    concatenate_terms = True
    concatenate_dim = -1
    enable_corruption = False
    history_length = 5
    flatten_history_dim = True
    base_lin_vel = Obs(func=isaac_mdp.base_lin_vel)
    base_ang_vel = Obs(func=isaac_mdp.base_ang_vel)
    root_local_rot_tan_norm = Obs(func=observations.root_local_rot_tan_norm)
    velocity_commands = Obs(func=isaac_mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = Obs(func=isaac_mdp.joint_pos)
    joint_vel = Obs(func=isaac_mdp.joint_vel)
    actions = Obs(func=isaac_mdp.last_action)
    key_body_pos_b = Obs(
        func=observations.key_body_pos_b,
        params={
            "asset_cfg": Entity(
                "robot",
                body_names=[
                    "FOOT_L",
                    "FOOT_R",
                    "LOWERWRIST_L",
                    "LOWERWRIST_R",
                    "LOWERSHOULDER_L",
                    "LOWERSHOULDER_R",
                ],
                preserve_order=True,
            )
        },
    )
    gait_phase = Obs(func=phase.phase_observation)


@configclass
class DiscObs(Group):
    concatenate_terms = True
    concatenate_dim = -1
    enable_corruption = False
    history_length = 4
    flatten_history_dim = False
    base_ang_vel = Obs(func=isaac_mdp.base_ang_vel)
    joint_pos = Obs(func=observations.joint_pos_nohead)
    joint_vel = Obs(func=observations.joint_vel_nohead)


@configclass
class DemoObs(Group):
    concatenate_terms = True
    concatenate_dim = -1
    enable_corruption = False
    history_length = None
    flatten_history_dim = True
    ref_disc_mirrored = Obs(func=observations.mirrored_demo_nohead, params={"animation": "animation"})


@configclass
class ObservationsCfg:
    policy = PolicyObs()
    critic = CriticObs()
    disc = DiscObs()
    disc_demo = DemoObs()
