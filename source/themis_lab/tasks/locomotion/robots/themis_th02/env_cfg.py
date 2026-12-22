"""THEMIS flat locomotion: change reward weights, commands, randomization and curricula here."""

import yaml
from isaaclab.managers import (
    RewardTermCfg as Reward,
    EventTermCfg as Event,
    CurriculumTermCfg as Curriculum,
    TerminationTermCfg as Termination,
)
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import feet_slide
from legged_lab.managers import MotionDataTermCfg, AnimationTermCfg
from themis_lab.paths import ROOT
from ...base_env_cfg import BaseLocomotionEnvCfg, FlatSceneCfg
from ...mdp import curriculum as common_curriculum, phase, rewards as common_rewards
from .mdp import actions, commands, curriculum, events, rewards, thermal
from .observations_cfg import ObservationsCfg
from .robot import ROBOT
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg as Entity
from isaaclab.utils import configclass

@configclass
class SceneCfg(FlatSceneCfg):
    robot = ROBOT


@configclass
class ActionsCfg:
    joint_pos = actions.DelayedJointPositionActionCfg(
        class_type=actions.ThemisJointAction,
        asset_name="robot",
        joint_names=[".*"],
        scale=0.5,
        offset=actions.CONFIG["default_q"].copy(),
        use_default_offset=False,
        clip={j: (actions.CONFIG["lower"][j], actions.CONFIG["upper"][j]) for j in actions.JOINTS},
        min_delay_substeps=0,
        max_delay_substeps=4,
    )


@configclass
class CommandsCfg:
    base_velocity = commands.ThemisModeVelocityCommandCfg(
        class_type=commands.ThemisVelocityCommand,
        resampling_time_range=(4.0, 8.0),
        debug_vis=False,
        asset_name="robot",
        heading_command=False,
        heading_control_stiffness=0.5,
        rel_standing_envs=0.1,
        rel_heading_envs=0.0,
        mode_probabilities=(0.4, 0.2, 0.2, 0.2),
        min_pure_command=(0.1, 0.1, 0.15),
        acceleration_limits=(0.8, 0.6, 1.2),
        ranges=commands.ThemisModeVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.4, 0.8),
            lin_vel_y=(-0.4, 0.4),
            ang_vel_z=(-0.6, 0.6),
            heading=(-3.141592653589793, 3.141592653589793),
        ),
    )


def feet(source="robot"):
    """Select both feet in left/right order from the robot or contact sensor."""
    return Entity(source, body_names=["FOOT_L", "FOOT_R"], preserve_order=True)


@configclass
class RewardsCfg:
    """Weights before curriculum updates; the corresponding schedules are in CurriculumCfg."""

    # Command tracking, trunk balance and joint costs.
    track_lin_vel_xy_exp = Reward(
        func=isaac_mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.2},
    )
    track_ang_vel_z_exp = Reward(
        func=isaac_mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    flat_orientation_l2 = Reward(func=isaac_mdp.flat_orientation_l2, weight=-1.0)
    lin_vel_z_l2 = Reward(func=isaac_mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = Reward(func=isaac_mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = Reward(func=isaac_mdp.joint_torques_l2, weight=-2e-06)
    dof_acc_l2 = Reward(func=isaac_mdp.joint_acc_l2, weight=-1e-07)
    action_rate_l2 = Reward(func=isaac_mdp.action_rate_l2, weight=-0.02)
    dof_pos_limits = Reward(
        func=isaac_mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": Entity("robot", joint_names=["ANKLE_PITCH_.*", "ANKLE_ROLL_.*"])},
    )

    # Contact, posture and step geometry.
    feet_air_time = Reward(
        func=common_rewards.feet_air_time_biped,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.4,
            "sensor_cfg": feet("contact_forces"),
            "command_threshold": 0.02,
        },
    )
    feet_slide = Reward(
        func=feet_slide, weight=-0.25, params={"sensor_cfg": feet("contact_forces"), "asset_cfg": feet()}
    )
    termination_penalty = Reward(func=isaac_mdp.is_terminated, weight=-200.0)
    joint_deviation_hip = Reward(
        func=common_rewards.standing_deviation,
        weight=-0.1,
        params={
            "command_name": "base_velocity",
            "asset_cfg": Entity("robot", joint_names=["HIP_YAW_.*", "HIP_ROLL_.*"]),
            "max_base_speed": 0.2,
            "command_threshold": 0.02,
        },
    )
    joint_deviation_arms = Reward(
        func=common_rewards.standing_deviation,
        weight=-0.05,
        params={
            "command_name": "base_velocity",
            "asset_cfg": Entity("robot", joint_names=["SHOULDER_.*", "ELBOW_.*", "WRIST_.*"]),
            "max_base_speed": 0.2,
            "command_threshold": 0.02,
        },
    )
    feet_clearance = Reward(
        func=rewards.sole_clearance_tanh,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": feet(),
            "target_height": 0.08,
            "std": 0.005,
            "tanh_mult": 2.0,
            "command_threshold": 0.02,
            "sensor_cfg": feet("contact_forces"),
        },
    )
    feet_width = Reward(
        func=common_rewards.feet_width_l2,
        weight=-1.0,
        params={"asset_cfg": feet(), "min_width": 0.12, "max_width": 0.35},
    )
    standstill_still = Reward(
        func=common_rewards.standstill_still_exp,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": Entity("robot", joint_names=["HIP_.*", "KNEE_.*", "ANKLE_.*"]),
            "std": 0.3,
            "max_base_speed": 0.2,
            "threshold": 0.02,
        },
    )
    long_double_support = Reward(
        func=common_rewards.long_double_support,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": feet("contact_forces"),
            "threshold": 0.2,
            "command_threshold": 0.02,
        },
    )
    feet_contact_yaw_rate = Reward(
        func=common_rewards.feet_contact_yaw_rate,
        weight=-1.0,
        params={"sensor_cfg": feet("contact_forces"), "asset_cfg": feet()},
    )
    feet_fore_aft_offset = Reward(
        func=common_rewards.feet_fore_aft_offset,
        weight=-5.0,
        params={"command_name": "base_velocity", "asset_cfg": feet()},
    )

    # Phase-based stepping and smoothness.
    phase_contact_motion = Reward(
        func=common_rewards.phase_contact_motion,
        weight=0.5,
        params={"asset_cfg": feet(), "sensor_cfg": feet("contact_forces")},
    )
    knee_swing_demo_proxy = Reward(
        func=rewards.knee_swing_demo_proxy, weight=0.5, params={"asset_cfg": Entity("robot")}
    )
    airborne_swing_lift = Reward(
        func=rewards.airborne_swing_lift,
        weight=1e-12,
        params={"asset_cfg": feet(), "sensor_cfg": feet("contact_forces")},
    )
    hip_knee_action_rate = Reward(func=rewards.hip_knee_action_rate, weight=-1e-12)
    turning_fore_aft = Reward(func=rewards.turning_fore_aft, weight=-1e-12, params={"asset_cfg": feet()})
    low_speed_swing_contact = Reward(
        func=rewards.low_speed_swing_contact, weight=-1e-12, params={"sensor_cfg": feet("contact_forces")}
    )
    startup_shoulders = Reward(
        func=rewards.startup_shoulders,
        weight=-0.03,
        params={
            "asset_cfg": Entity(
                "robot", joint_names=["SHOULDER_PITCH_L", "SHOULDER_PITCH_R"], preserve_order=True
            )
        },
    )
    stand_arm_deviation = Reward(
        func=rewards.stand_arm_deviation,
        weight=-1e-12,
        params={
            "asset_cfg": Entity(
                "robot",
                joint_names=["SHOULDER_PITCH_L", "SHOULDER_PITCH_R", "ELBOW_PITCH_L", "ELBOW_PITCH_R"],
                preserve_order=True,
            )
        },
    )
    low_speed_sustained_swing = Reward(
        func=rewards.low_speed_sustained_swing, weight=1e-12, params={"sensor_cfg": feet("contact_forces")}
    )
    stand_default_pose_error = Reward(
        func=rewards.stand_default_pose_error,
        weight=-1e-12,
        params={"asset_cfg": Entity("robot", joint_names=".*")},
    )
    swing_clearance_deficit = Reward(
        func=rewards.swing_clearance_deficit, weight=-1.6, params={"asset_cfg": feet()}
    )
    forward_narrow_knees = Reward(
        func=rewards.forward_narrow_knees,
        weight=-1e-12,
        params={"asset_cfg": Entity("robot", body_names=["TIBIA_L", "TIBIA_R"], preserve_order=True)},
    )
    forward_toe_in = Reward(func=rewards.forward_toe_in, weight=-1e-12, params={"asset_cfg": feet()})
    straight_drift = Reward(func=rewards.straight_drift, weight=-1e-12)
    hip_knee_action_smooth = Reward(func=rewards.hip_knee_action_smooth, weight=-1e-12)

    # Takeover, arms and directional refinements.
    maneuver_arm_split = Reward(
        func=rewards.maneuver_arm_split,
        weight=-1e-12,
        params={
            "asset_cfg": Entity(
                "robot",
                body_names=["LOWERWRIST_L", "LOWERWRIST_R", "LOWERSHOULDER_L", "LOWERSHOULDER_R"],
                preserve_order=True,
            )
        },
    )
    fast_forward_jump = Reward(func=rewards.fast_forward_jump, weight=-1e-12)
    knee_clip_ride = Reward(func=rewards.knee_clip_ride, weight=-1e-12)
    stand_knee_bend = Reward(func=rewards.stand_knee_range, weight=-1e-12)
    arm_pitch_center = Reward(func=rewards.arm_pitch_center, weight=-1e-12)
    arm_contra_swing = Reward(func=rewards.arm_contra_swing, weight=1e-12)
    arm_offplane = Reward(func=rewards.arm_offplane, weight=-1e-12)
    arm_target_jerk = Reward(func=rewards.arm_target_jerk, weight=-1e-12)
    stand_root_pitch = Reward(func=rewards.stand_root_pitch, weight=-1e-12)
    stand_root_xy_speed = Reward(func=rewards.stand_root_xy_speed, weight=-1e-12)
    forward_overspeed = Reward(func=rewards.forward_overspeed, weight=-1e-12)


@configclass
class EventsCfg:
    physics_material = Event(
        func=isaac_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", body_names=".*"),
            "static_friction_range": (0.25, 1.05),
            "dynamic_friction_range": (0.25, 1.05),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = Event(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", body_names="BASE_LINK"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    base_external_force_torque = Event(
        func=isaac_mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": Entity("robot", body_names=["BASE_LINK"]),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_from_ref = Event(
        func=events.reset_vendor_stance,
        mode="reset",
        params={"animation": "animation", "height_offset": 0.01, "fraction": 0.35, "noise": 0.04},
    )
    push_robot = Event(
        func=events.staged_push,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.8, 0.8), "y": (-0.8, 0.8)}},
    )
    link_mass = Event(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", body_names="(?!BASE_LINK).*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    base_com = Event(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", body_names="BASE_LINK"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.02, 0.02), "z": (-0.03, 0.03)},
        },
    )
    actuator_gains = Event(
        func=isaac_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.75, 1.15),
            "damping_distribution_params": (0.85, 1.25),
            "operation": "scale",
        },
    )
    joint_armature = Event(
        func=isaac_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": Entity("robot", joint_names=".*"),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    phase_reset = Event(func=phase.reset_phase, mode="reset")


def ramp(term, weight, start, end):
    """Linear reward-weight schedule, with start/end in 24-step PPO updates."""
    return Curriculum(
        func=common_curriculum.ramp_reward_weight,
        params={"term_name": term, "target_weight": weight, "start_iteration": start, "end_iteration": end},
    )


@configclass
class CurriculumCfg:
    ramp_long_double_support = ramp("long_double_support", -3.0, 500, 2500)
    ramp_feet_contact_yaw_rate = ramp("feet_contact_yaw_rate", -1.0, 500, 2500)
    ramp_feet_fore_aft_offset = ramp("feet_fore_aft_offset", -5.0, 500, 2500)
    ramp_polish_lift = ramp("airborne_swing_lift", 0.2, 5000, 5500)
    ramp_polish_smooth = ramp("hip_knee_action_rate", -0.004, 5000, 5500)
    ramp_turning_fore_aft = ramp("turning_fore_aft", -2.0, 3500, 6000)
    ramp_low_speed_swing_contact = ramp("low_speed_swing_contact", -0.12, 3500, 6000)
    ramp_stand_arm_deviation = ramp("stand_arm_deviation", -0.4, 500, 2500)
    ramp_low_speed_sustained_swing = ramp("low_speed_sustained_swing", 0.2, 1500, 4000)
    ramp_stand_default_pose_error = ramp("stand_default_pose_error", -0.15, 500, 2500)
    ramp_swing_clearance_deficit = Curriculum(
        func=curriculum.phase_deficit_ramp, params={"term_name": "swing_clearance_deficit"}
    )
    ramp_forward_narrow_knees = ramp("forward_narrow_knees", -0.2, 14800, 15050)
    ramp_forward_toe_in = ramp("forward_toe_in", -0.3, 15050, 15300)
    ramp_straight_drift = ramp("straight_drift", -0.08, 15050, 15300)
    ramp_hip_knee_action_smooth = ramp("hip_knee_action_smooth", -0.003, 15050, 15300)
    ramp_maneuver_arm_split = ramp("maneuver_arm_split", -0.4, 17300, 17600)
    ramp_fast_forward_jump = ramp("fast_forward_jump", -0.1, 17300, 17600)
    ramp_knee_clip_ride = ramp("knee_clip_ride", -0.5, 17300, 17600)
    ramp_stand_knee_bend = ramp("stand_knee_bend", -1.0, 17300, 17600)
    ramp_arm_pitch_center = ramp("arm_pitch_center", -0.5, 17300, 17600)
    ramp_arm_contra_swing = ramp("arm_contra_swing", 0.4, 17300, 17600)
    ramp_arm_offplane = ramp("arm_offplane", -0.3, 17300, 17600)
    ramp_arm_target_jerk = ramp("arm_target_jerk", -0.02, 17300, 17600)
    ramp_stand_root_pitch = ramp("stand_root_pitch", -0.6, 17300, 17600)
    ramp_stand_root_xy_speed = ramp("stand_root_xy_speed", -0.35, 17300, 17600)
    ramp_forward_overspeed = ramp("forward_overspeed", -0.6, 17300, 17600)


@configclass
class TerminationsCfg:
    time_out = Termination(func=isaac_mdp.time_out, time_out=True)
    base_contact = Termination(
        func=isaac_mdp.illegal_contact,
        time_out=False,
        params={"sensor_cfg": Entity("contact_forces", body_names="BASE_LINK"), "threshold": 1.0},
    )
    base_height = Termination(
        func=isaac_mdp.root_height_below_minimum, time_out=False, params={"minimum_height": 0.6}
    )
    bad_orientation = Termination(
        func=isaac_mdp.bad_orientation, time_out=False, params={"limit_angle": 1.0471975511965976}
    )


MOTIONS = ROOT / "data/motions/themis_28dof/amp"


@configclass
class MotionDataCfg:
    motion_dataset = MotionDataTermCfg(
        weight=1.0,
        motion_data_dir=str(MOTIONS),
        motion_data_weights={
            name: record["weight"]
            for name, record in yaml.safe_load((MOTIONS / "manifest.yaml").read_text(encoding="utf-8"))[
                "clips"
            ].items()
        },
    )


@configclass
class AnimationCfg:
    animation = AnimationTermCfg(
        motion_data_term="motion_dataset",
        motion_data_components=[
            "root_pos_w",
            "root_quat",
            "root_vel_w",
            "root_ang_vel_w",
            "dof_pos",
            "dof_vel",
            "key_body_pos_b",
        ],
        num_steps_to_use=4,
        random_initialize=True,
        random_fetch=True,
        enable_visualization=False,
        vis_root_offset=(0.0, 0.0, 0.0),
    )


@configclass
class ThemisEnvCfg(BaseLocomotionEnvCfg):
    scene = SceneCfg(num_envs=4096, env_spacing=2.5)
    actions = ActionsCfg()
    commands = CommandsCfg()
    observations = ObservationsCfg()
    motion_data = MotionDataCfg()
    animation = AnimationCfg()
    rewards = RewardsCfg()
    events = EventsCfg()
    terminations = TerminationsCfg()
    curriculum = CurriculumCfg()


# (target weight, first update, last update) on the new run's own clock.
# The phase clearance schedule follows the historical from-scratch PhaseFresh run.
SCRATCH_RAMPS = {
    "swing_clearance_deficit": (-4.0, 500, 3500),
    "long_double_support": (-3.0, 500, 2500),
    "feet_fore_aft_offset": (-5.0, 500, 2500),
    "low_speed_sustained_swing": (0.2, 1500, 4000),
    "stand_arm_deviation": (-0.4, 2500, 5000),
    "forward_narrow_knees": (-0.2, 3500, 6000),
    "forward_toe_in": (-0.3, 3500, 6000),
    "stand_root_xy_speed": (-0.35, 3500, 6000),
    "arm_pitch_center": (-0.15, 5000, 7500),
    "maneuver_arm_split": (-0.2, 5000, 7500),
}


def configure_initial_curriculum(cfg):
    """Configure initial curriculum."""
    cfg.events.reset_from_ref.params["fraction"] = 0.20
    cfg.events.push_robot.params.update(
        start_iteration=1000, end_iteration=5500, initial_scale=0.0, final_scale=1.0
    )
    # Remove old fine-tuning schedules together with their reward terms. The remaining
    # base rewards (tracking, AMP's task component, phase, etc.) keep their definitions.
    for name, schedule in vars(cfg.curriculum).items():
        if not isinstance(schedule, Curriculum):
            continue
        term = schedule.params["term_name"]
        if term in SCRATCH_RAMPS:
            getattr(cfg.rewards, term).weight = 0.0
            setattr(cfg.curriculum, name, ramp(term, *SCRATCH_RAMPS[term]))
        else:
            setattr(cfg.rewards, term, None)
            setattr(cfg.curriculum, name, None)

    # Isaac skips zero-weight rewards. Keep this term active so advance() integrates all
    # four physics substeps every control tick, even before sustained-load shaping ramps up.
    cfg.rewards.sustained_motor_load.weight = -0.02
    load_ramp = ramp("sustained_motor_load", -0.5, 1500, 6000)
    load_ramp.params["initial_weight"] = cfg.rewards.sustained_motor_load.weight
    cfg.curriculum.ramp_sustained_motor_load = load_ramp


def configure_motor_limits(cfg):
    """Configure motor limits."""
    from .mdp import motor_effort
    import re

    thermal.apply_reference_armature(cfg.scene.robot.actuators)
    cfg.rewards.sustained_motor_load=Reward(func=thermal.sustained_motor_load,weight=-0.5)
    configure_initial_curriculum(cfg)
    # Keep each successful early ramp, but stop it at its update-3000 value.
    # In particular, do not restore later knee/toe/arm-posture constraints.
    for name, schedule in list(vars(cfg.curriculum).items()):
        if not isinstance(schedule,Curriculum):
            continue
        p=schedule.params
        if p['term_name']=='sustained_motor_load':
            setattr(cfg.curriculum,name,None)
            continue
        initial=p.get('initial_weight',0.0)
        fraction=max(0.0,min(1.0,(3000-p['start_iteration'])/(p['end_iteration']-p['start_iteration'])))
        p['target_weight']=initial+fraction*(p['target_weight']-initial)
        p['end_iteration']=min(p['end_iteration'],3000)
        if p['start_iteration']>=p['end_iteration']:
            setattr(cfg.rewards,p['term_name'],None)
            setattr(cfg.curriculum,name,None)

    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions=True
    from .robot import self_collision_asset
    cfg.scene.robot.spawn.usd_path=self_collision_asset()
    for name,drive in cfg.scene.robot.actuators.items():
        if name.startswith('ankle_'):
            drive.class_type=motor_effort.RatedEffortAnkle
            continue
        caps={joint:row['hard_motor_limit_Nm'] for joint,row in motor_effort.CONTRACT['motors'].items()
              if any(re.fullmatch(pattern,joint) for pattern in drive.joint_names_expr)}
        if not caps:
            raise ValueError(f'No motor rating for {name}')
        drive.effort_limit_sim=caps
        drive.effort_limit=caps.copy()

    cfg.events.motor_load_monitor=None
    cfg.rewards.sustained_motor_load=None
    cfg.events.motor_effort_monitor=Event(func=motor_effort.install_motor_effort,mode='startup',
                                        params={'cost_mode':'sustained_mean'})
    cfg.rewards.motor_rated_effort=Reward(func=motor_effort.motor_rated_effort,weight=-0.002)
    schedule=ramp('motor_rated_effort',-0.04,2000,6000)
    schedule.params['initial_weight']=-0.002
    cfg.curriculum.ramp_motor_rated_effort=schedule
    cfg.events.push_robot.params.update(start_iteration=1000,end_iteration=6000,
                                        initial_scale=0.0,final_scale=1.0)

    scheduled={s.params['term_name'] for s in vars(cfg.curriculum).values() if isinstance(s,Curriculum)}
    for name,term in list(vars(cfg.rewards).items()):
        if isinstance(term,Reward) and abs(term.weight)<=1e-10 and name not in scheduled:
            setattr(cfg.rewards,name,None)


    # Tracking remains at its original weight. No hard knee bend, fixed ankle
    # Pitch, global arm-lock or additional 20 Nm joint-side ankle limit.


def configure_gait(cfg):
    """Configure gait."""
    from .mdp import motor_effort, locomotion_terms

    configure_motor_limits(cfg)

    # 1. Exact 4-substep contact history & fast PhysX solver for 4090 throughput.
    cfg.scene.contact_forces.history_length = 4
    cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = 6
    cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 2

    # 2. Zero-host-sync parallel ankle actuator (preserves the motor limits and parallel-ankle arithmetic).
    for side in ("L", "R"):
        cfg.scene.robot.actuators[f"ankle_{side}"].class_type = locomotion_terms.FastRatedEffortAnkle

    # 3. Clean 30-FPS AMP dataset (drops 5 choppy 10-FPS legacy turning clips).
    motions = ROOT / "data/motions/themis_28dof/amp"
    dataset = cfg.motion_data.motion_dataset
    dataset.motion_data_dir = str(motions)
    dataset.motion_data_weights = {
        name: row["weight"]
        for name, row in yaml.safe_load((motions / "manifest.yaml").read_text(encoding="utf-8"))["clips"].items()
    }

    # 4. 20-joint AMP discriminator observations (drops all 8 zero-variance/deadzone DOFs)
    #    + actor sensor-bias DR (per-episode constant IMU +/-1.5 deg & joint zero offset).
    cfg.observations.disc.joint_pos.func = locomotion_terms.joint_pos_active20
    cfg.observations.disc.joint_vel.func = locomotion_terms.joint_vel_active20
    cfg.observations.disc_demo.ref_disc_mirrored.func = locomotion_terms.mirrored_demo_active20
    cfg.observations.policy.root_local_rot_tan_norm.func = locomotion_terms.locomotion_root_local_rot_tan_norm
    cfg.observations.policy.joint_pos.func = locomotion_terms.locomotion_actor_joint_pos
    cfg.observations.policy.joint_vel.func = locomotion_terms.locomotion_actor_joint_vel

    # 5. Commands (5-8 s stop holds, symmetric speed ramps), level+mirrored reset, combined push.
    cfg.commands.base_velocity.class_type = locomotion_terms.CurriculumVelocityCommand
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.6, 0.8)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)
    cfg.events.reset_from_ref.func = locomotion_terms.locomotion_reset
    cfg.events.reset_from_ref.params = {"animation": "animation", "height_offset": 0.01, "noise": 0.04}
    cfg.events.push_robot.func = locomotion_terms.locomotion_push
    cfg.events.push_robot.interval_range_s = (3.5, 7.0)
    cfg.events.push_robot.params = {
        "velocity_range": {"x": (-0.55, 0.55), "y": (-0.55, 0.55)},
        "force_range": (60.0, 140.0),
        "grace_s": 1.2,
    }

    # 6. Domain randomization targeting real-robot forward CoM bias & softer ankle response.
    cfg.events.base_com.params["com_range"] = {"x": (-0.03, 0.05), "y": (-0.02, 0.02), "z": (-0.03, 0.03)}
    cfg.events.actuator_gains.params["stiffness_distribution_params"] = (0.65, 1.15)
    cfg.events.actuator_gains.params["damping_distribution_params"] = (0.80, 1.25)

    # 7. Tracking & core penalties tuned for straightness, in-place turn, micro-bent stand & low current.
    cfg.rewards.track_lin_vel_xy_exp.weight = 1.2
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.18
    cfg.rewards.track_ang_vel_z_exp.weight = 1.2
    cfg.rewards.track_ang_vel_z_exp.params["std"] = 0.20
    cfg.rewards.action_rate_l2.weight = -0.025

    # Replace ungraced feet_fore_aft_offset with graced + push-exempt version.
    cfg.rewards.feet_fore_aft_offset = Reward(
        func=locomotion_terms.feet_fore_aft_offset_graced, weight=0.0, params={"asset_cfg": feet(), "grace_s": 0.8}
    )
    cfg.curriculum.ramp_feet_fore_aft_offset = ramp("feet_fore_aft_offset", -3.0, 800, 3000)

    # Active force pulse ticker (non-zero tiny weight so RewardManager executes it every step).
    cfg.rewards._force_pulse_tick = Reward(func=locomotion_terms.tick_external_force_pulse, weight=1e-12)

    # Always-on structural protections from update 0.
    cfg.rewards.feet_proximity = Reward(func=rewards.feet_proximity, weight=-0.5, params={"asset_cfg": feet()})
    cfg.rewards.head_action_zero = Reward(func=locomotion_terms.head_action_zero, weight=-0.05)

    # Stronger sustained motor effort (still brief-peak-friendly for push recovery).
    cfg.curriculum.ramp_motor_rated_effort = ramp("motor_rated_effort", -0.08, 1500, 6000)
    cfg.curriculum.ramp_motor_rated_effort.params["initial_weight"] = -0.002

    # Staged reward ramps over 10,000 updates.
    for name, func, target, start, end, params in (
        # Stage 1-2: micro-bent knee basin, upright stand, natural arms, straightness.
        ("knee_clip_ride", rewards.knee_clip_ride, -0.60, 500, 2500, {}),
        ("stand_knee_bend", locomotion_terms.stand_knee_bend_graced, -1.00, 500, 2500, {"grace_s": 0.8}),
        ("stand_root_pitch", locomotion_terms.stand_root_pitch_graced, -0.80, 1000, 3500, {"grace_s": 0.8}),
        ("zero_command_settle", motor_effort.zero_command_settle, -0.25, 1000, 3500,
         {"roll_deadzone": 0.10, "pitch_deadzone": 0.03, "grace_s": 0.8}),
        ("quiet_ankle", locomotion_terms.locomotion_quiet_ankle_bonus, 0.40, 1500, 4500, {"grace_s": 0.8}),
        ("ordinary_ankle_roll", rewards.ordinary_ankle_roll, -0.15, 1000, 3000, {}),
        ("straight_leg_alignment", rewards.straight_leg_alignment, -0.15, 500, 2500,
         {"asset_cfg": feet(), "knee_cfg": Entity("robot", body_names=["TIBIA_L", "TIBIA_R"], preserve_order=True)}),
        ("arm_pitch_center", rewards.arm_pitch_center, -0.20, 1000, 3500, {}),
        ("arm_contra_swing", rewards.arm_contra_swing, 0.25, 1000, 3500, {}),
        ("stand_arm_deviation", rewards.stand_arm_deviation, -0.30, 1000, 3500,
         {"asset_cfg": Entity("robot", joint_names=["SHOULDER_PITCH_L", "SHOULDER_PITCH_R",
                                                    "ELBOW_PITCH_L", "ELBOW_PITCH_R"], preserve_order=True)}),
        # Stage 2-3: bidirectional straightness, true in-place turn, soft touchdown, smooth ankles/knees.
        ("bidirectional_straight_drift", locomotion_terms.bidirectional_straight_drift, -0.25, 1500, 4500, {}),
        ("inplace_turn_xy_drift", locomotion_terms.inplace_turn_xy_drift, -1.20, 2000, 5000, {}),
        ("feet_contact_yaw_rate", common_rewards.feet_contact_yaw_rate, -0.60, 1500, 4000,
         {"sensor_cfg": feet("contact_forces"), "asset_cfg": feet()}),
        ("turning_fore_aft", rewards.turning_fore_aft, -0.80, 2500, 5000, {"asset_cfg": feet()}),
        ("touchdown_impact_soft", locomotion_terms.touchdown_impact_soft, -0.08, 2000, 5500,
         {"asset_cfg": feet(), "sensor_cfg": feet("contact_forces")}),
        ("hip_knee_action_smooth", rewards.hip_knee_action_smooth, -0.004, 2500, 5500, {}),
        ("walking_ankle_pitch_jump", rewards.walking_ankle_pitch_jump, -0.15, 2500, 5500, {}),
    ):
        setattr(cfg.rewards, name, Reward(func=func, weight=0.0, params=params))
        setattr(cfg.curriculum, "ramp_" + name, ramp(name, target, start, end))


def configure_gait_refinement(cfg):
    """Configure gait refinement."""
    from .mdp import locomotion_terms

    configure_gait(cfg)

    # 1. Fix wrist/elbow-yaw 180 deg flip consistently across training, export, and preview (28-DOF ABI).
    cfg.rewards.fixed_wrist_elbow_yaw = Reward(func=locomotion_terms.fixed_wrist_elbow_yaw_hold, weight=-0.50)

    # 2. Restore alternating stepping in turns (remove 45x over-harsh XY lock).
    cfg.rewards.inplace_turn_xy_drift = Reward(func=locomotion_terms.inplace_turn_xy_drift_soft, weight=0.0)
    cfg.curriculum.ramp_inplace_turn_xy_drift = ramp("inplace_turn_xy_drift", -0.18, 2000, 5000)
    cfg.curriculum.ramp_feet_contact_yaw_rate = ramp("feet_contact_yaw_rate", -0.15, 1500, 4000)
    cfg.curriculum.ramp_turning_fore_aft = ramp("turning_fore_aft", -0.40, 2500, 5000)

    # 3. Curb backward high-kick (>5.5 cm) and heavy touchdown slam (1278 N).
    cfg.rewards.touchdown_impact_soft = Reward(
        func=locomotion_terms.backward_excess_lift_and_impact,
        weight=0.0,
        params={"asset_cfg": feet(), "sensor_cfg": feet("contact_forces")},
    )
    cfg.curriculum.ramp_touchdown_impact_soft = ramp("touchdown_impact_soft", -0.30, 1500, 4500)


def configure_hardware_curriculum(cfg, real_com=False):
    """Configure hardware curriculum."""
    from .mdp import locomotion_terms

    configure_gait_refinement(cfg)

    # Keep Stage-1 tracking (weight=1.2, std=0.18), base_com, mass & action_rate
    # untouched so early walking never stalls; only shift base_com center slightly forward if real_com=True.
    if real_com:
        cfg.events.base_com.params["com_range"] = {"x": (-0.015, 0.055), "y": (-0.02, 0.02), "z": (-0.03, 0.03)}

    # Stage 2 (5,500 -> 9,500): world-vertical human arm swing, arm_offplane, calm wrists, straight feet & calm roll.
    ramp_from = lambda term, w0, w1, s, e: Curriculum(
        func=locomotion_terms.ramp_reward_weight_from,
        params={"term_name": term, "start_weight": w0, "target_weight": w1, "start_iteration": s, "end_iteration": e},
    )
    cfg.rewards.arm_offplane = Reward(func=locomotion_terms.arm_offplane_graced, weight=0.0, params={"band": 0.045})
    cfg.curriculum.ramp_arm_offplane = ramp("arm_offplane", -0.95, 5500, 9000)
    cfg.curriculum.ramp_fixed_wrist = ramp_from("fixed_wrist_elbow_yaw", -0.50, -1.20, 5500, 9000)
    cfg.rewards.arm_contra_swing = Reward(
        func=locomotion_terms.vertical_axis_arm_swing,
        weight=0.0,
        params={"gain_f": 0.45, "gain_f_vel": 0.12, "max_f": 0.24, "gain_b": 0.40, "gain_b_vel": 0.10, "max_b": 0.22},
    )
    cfg.curriculum.ramp_arm_contra_swing = ramp("arm_contra_swing", 1.05, 5500, 9000)
    cfg.rewards.arm_pitch_center = Reward(func=locomotion_terms.vertical_arm_center_and_noback, weight=0.0)
    cfg.curriculum.ramp_arm_pitch_center = ramp("arm_pitch_center", -0.65, 5500, 9000)
    cfg.rewards.stand_arm_deviation.params["asset_cfg"] = Entity(
        "robot", joint_names=["ELBOW_PITCH_L", "ELBOW_PITCH_R"], preserve_order=True
    )
    cfg.rewards.elbow_pitch_hold = Reward(
        func=locomotion_terms.elbow_pitch_soft_hold_with_vel,
        weight=0.0,
        params={"band_rad": 0.10, "vel_dead": 0.8, "vel_scale": 0.20},
    )
    cfg.curriculum.ramp_elbow_pitch_hold = ramp("elbow_pitch_hold", -0.25, 5500, 9000)

    cfg.rewards.straight_hip_calm = Reward(
        func=locomotion_terms.straight_foot_parallel_and_hip_calm,
        weight=0.0,
        params={
            "asset_cfg": feet(),
            "sensor_cfg": feet("contact_forces"),
            "foot_yaw_dead": 0.035,
            "hip_yaw_dead": 0.035,
            "hip_roll_dead": 0.061,
            "hip_scale": 0.35,
        },
    )
    cfg.curriculum.ramp_straight_hip_calm = ramp("straight_hip_calm", -0.50, 5500, 9000)
    cfg.rewards.walk_torso_roll = Reward(
        func=locomotion_terms.walk_torso_roll_calm, weight=0.0, params={"roll_dead_rad": 0.015, "wx_dead": 0.16}
    )
    cfg.curriculum.ramp_walk_torso_roll = ramp("walk_torso_roll", -1.05, 6000, 10000)
    cfg.rewards.backward_overspeed = Reward(
        func=locomotion_terms.backward_overspeed, weight=0.0, params={"deadband": 0.015, "scale": 0.10}
    )
    cfg.curriculum.ramp_backward_overspeed = ramp("backward_overspeed", -1.10, 6000, 9500)
    cfg.rewards.backward_foot_gap = Reward(
        func=locomotion_terms.backward_foot_gap_straight,
        weight=0.0,
        params={"asset_cfg": feet(), "min_gap_m": 0.165, "max_gap_m": 0.205},
    )
    cfg.curriculum.ramp_backward_foot_gap = ramp("backward_foot_gap", -0.35, 6000, 9500)
    cfg.curriculum.ramp_inplace_turn_xy_drift = ramp("inplace_turn_xy_drift", -0.90, 5500, 9500)
    cfg.curriculum.ramp_turning_fore_aft = ramp("turning_fore_aft", -0.60, 5500, 9500)
    cfg.curriculum.ramp_bidirectional_straight_drift = ramp_from("bidirectional_straight_drift", -0.35, -0.85, 6000, 10000)
    cfg.curriculum.ramp_track_ang_vel = ramp_from("track_ang_vel_z_exp", 1.0, 1.45, 6000, 10000)
    # Single writer for touchdown_impact_soft: keep 1500->4500 (-0.30) then extend to -0.45.
    cfg.curriculum.ramp_touchdown_impact_soft = ramp("touchdown_impact_soft", -0.45, 1500, 9000)
    cfg.curriculum.ramp_track_lin_vel = ramp_from("track_lin_vel_xy_exp", 1.2, 1.80, 8000, 11500)

    # Stage 2-3 (6,500 -> 10,500): Standing ankle unload, L/R symmetry & anti-saturation guard.
    cfg.rewards.stand_ankle_balance = Reward(
        func=locomotion_terms.stand_ankle_torque_balance, weight=0.0, params={"grace_s": 0.60}
    )
    cfg.curriculum.ramp_stand_ankle_balance = ramp("stand_ankle_balance", -0.18, 6500, 10000)
    cfg.rewards.stand_ankle_unload = Reward(
        func=locomotion_terms.stand_ankle_current_unload, weight=0.0, params={"grace_s": 0.60, "target_frac": 0.45}
    )
    cfg.curriculum.ramp_stand_ankle_unload = ramp("stand_ankle_unload", -0.28, 6500, 10000)
    cfg.rewards.ankle_target_excess = Reward(func=locomotion_terms.ankle_target_excess_penalty, weight=0.0)
    cfg.curriculum.ramp_ankle_target_excess = ramp("ankle_target_excess", -0.25, 7000, 10500)

    # Stage 3-4 (8,000 -> 12,500): Real-robot hardware DR (strictly 0 during Stage 1-2).
    for side in ("L", "R"):
        cfg.scene.robot.actuators[f"ankle_{side}"].class_type = locomotion_terms.FrictionWeakAnkle
    cfg.events.weak_ankle_dr = Event(
        func=locomotion_terms.open_randomize_ankle_curriculum,
        mode="reset",
        params={"start_update": 8000.0, "end_update": 12000.0, "weak_prob": 0.50,
                "weak_range": (0.60, 0.85), "nominal_range": (0.85, 1.10),
                "max_coulomb_Nm": 1.4, "max_viscous_Nms": 0.30},
    )
    cfg.events.sensor_bias_robust = Event(
        func=locomotion_terms.open_randomize_sensor_bias_curriculum,
        mode="reset",
        params={"start_update": 8500.0, "end_update": 12500.0, "max_imu_rad": 0.035},
    )

    # Progressive push curriculum (0 -> 60 -> 160 -> 300 N, 42% lateral + 33% backward, 5.5-9.0 s interval).
    cfg.events.push_robot.func = locomotion_terms.open_push_curriculum
    cfg.events.push_robot.interval_range_s = (5.5, 9.0)
    cfg.events.push_robot.params = {"grace_s": 1.3, "max_force_N": 300.0}
    cfg.curriculum.readiness_level = Curriculum(
        func=locomotion_terms.open_readiness_level, params={"target_updates": 14000.0}
    )


def configure_locomotion(cfg):
    """Configure locomotion."""
    from .mdp import locomotion_terms

    configure_hardware_curriculum(cfg, real_com=True)

    # 1. Modest shoulder_pitch stiffness bump (15 -> 22, kd 2.0 -> 2.2); keep other_arms at 15/2.0
    #    so Stage-1 random arm exploration never knocks over the untrained robot.
    cfg.scene.robot.actuators["shoulder_pitch"].stiffness = 22.0
    cfg.scene.robot.actuators["shoulder_pitch"].damping = 2.2

    # 2. Keep proven Stage-1 (0-5,500) untouched; add Stage-2 safe/level side-stepping & toe-rock damping.
    cfg.rewards.lateral_step_safe = Reward(
        func=locomotion_terms.lateral_step_safe_and_level,
        weight=0.0,
        params={"asset_cfg": feet(), "min_gap_m": 0.145, "max_dx_m": 0.055},
    )
    cfg.curriculum.ramp_lateral_step_safe = ramp("lateral_step_safe", -0.55, 5500, 9000)
    cfg.rewards.lateral_lead_foot = Reward(
        func=locomotion_terms.lateral_lead_foot_reward, weight=0.0, params={"asset_cfg": feet()}
    )
    cfg.curriculum.ramp_lateral_lead_foot = ramp("lateral_lead_foot", 0.35, 5500, 9000)
    cfg.rewards.stand_toe_rock = Reward(func=locomotion_terms.stand_toe_rock_damp, weight=0.0)
    cfg.curriculum.ramp_stand_toe_rock = ramp("stand_toe_rock", -0.40, 6000, 10000)
    cfg.curriculum.ramp_touchdown_impact_soft = ramp("touchdown_impact_soft", -0.50, 1500, 9500)


def get_env_cfg(variant="themis_rl"):
    """Build the THEMIS locomotion environment."""
    if variant != "themis_rl":
        raise ValueError(f"Unknown task: {variant}")
    cfg = ThemisEnvCfg()
    configure_locomotion(cfg)
    return cfg
