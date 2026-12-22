"""THEMIS rigid-body model and actuator parameters in Isaac joint units."""

from themis_lab.paths import ROOT
from isaaclab import sim
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from .mdp import actions, ankle

def self_collision_asset():
    """Layer out same-leg ankle-assembly overlap while retaining cross-leg contact."""
    import os
    from pxr import Usd, UsdPhysics

    source = ROOT / 'assets/themis_th02/usd/TH02-A7.usd'
    original = Usd.Stage.Open(str(source))
    links = {p.GetName(): p.GetPath() for p in original.Traverse()
             if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    destination = ROOT / 'outputs/asset_cache' / f'th02_self_contact_{os.getpid()}.usda'
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(destination))
    stage.GetRootLayer().subLayerPaths = [str(source)]
    stage.SetDefaultPrim(stage.GetPrimAtPath(original.GetDefaultPrim().GetPath()))
    for side in ('L', 'R'):
        # Tibia and foot are two joints apart, so the direct-parent filter misses
        # their overlapping assembly colliders. Opposite legs remain unfiltered.
        tibia, foot = links[f'TIBIA_{side}'], links[f'FOOT_{side}']
        prim = stage.OverridePrim(tibia)
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(foot)
    stage.GetRootLayer().Save()
    return str(destination)


# The armatures below preserve the nominal actuator baseline. Current scratch,
# scratch_motor and LY fine-tuning recipes replace all 28 in env_cfg.py via
# thermal.apply_reference_armature(), using actuation/joint_armature.json.
# Inspect the run's params/env.yaml for nominal values and the saved PhysX
# actual_joint_armature.npy for the values after startup randomization.
ROBOT = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim.UsdFileCfg(
        usd_path=str(ROOT / "assets/themis_th02/usd/TH02-A7.usd"),
        activate_contact_sensors=True,
        rigid_props=sim.RigidBodyPropertiesCfg(
            disable_gravity=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
            retain_accelerations=False,
        ),
        articulation_props=sim.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.1578524679852569),
        rot=(0.9998000086946368, 0.0, 0.01999856530364397, 0.0),
        lin_vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        joint_vel={".*": 0.0},
        joint_pos=actions.CONFIG["default_q"].copy(),
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip_yaw_roll": ImplicitActuatorCfg(
            joint_names_expr=["HIP_YAW_.*", "HIP_ROLL_.*"],
            effort_limit_sim=117.9,
            velocity_limit_sim=15.0,
            stiffness=50.0,
            damping=4.0,
            armature=0.0297,
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["HEAD_.*"],
            effort_limit_sim=3.15,
            velocity_limit_sim=20.0,
            stiffness=10.0,
            damping=1.0,
            armature=0.0182,
        ),
        "hip_pitch": ImplicitActuatorCfg(
            joint_names_expr=["HIP_PITCH_.*"],
            effort_limit_sim=128.7,
            velocity_limit_sim=10.0,
            stiffness=60.0,
            damping=4.0,
            armature=0.1153,
        ),
        "knee": ImplicitActuatorCfg(
            joint_names_expr=["KNEE_PITCH_.*"],
            effort_limit_sim=154.44,
            velocity_limit_sim=10.0,
            stiffness=80.0,
            damping=5.0,
            armature=0.1153,
        ),
        "shoulder_pitch": ImplicitActuatorCfg(
            joint_names_expr=["SHOULDER_PITCH_.*"],
            effort_limit_sim=30.24,
            velocity_limit_sim=20.0,
            stiffness=15.0,
            damping=2.0,
            armature=0.009,
        ),
        "other_arms": ImplicitActuatorCfg(
            joint_names_expr=["SHOULDER_ROLL_.*", "SHOULDER_YAW_.*", "ELBOW_.*", "WRIST_.*"],
            effort_limit_sim=36.18,
            velocity_limit_sim=20.0,
            stiffness=15.0,
            damping=2.0,
            armature=0.009,
        ),
        "ankle_L": ankle.ParallelAnkleCfg(
            class_type=ankle.ParallelAnkleActuator,
            joint_names_expr=["ANKLE_PITCH_L", "ANKLE_ROLL_L"],
            effort_limit=100.0,
            velocity_limit=20.0,
            effort_limit_sim=100.0,
            velocity_limit_sim=20.0,
            stiffness=20.0,
            damping=2.5,
            armature=0.009,
            side="L",
        ),
        "ankle_R": ankle.ParallelAnkleCfg(
            class_type=ankle.ParallelAnkleActuator,
            joint_names_expr=["ANKLE_PITCH_R", "ANKLE_ROLL_R"],
            effort_limit=100.0,
            velocity_limit=20.0,
            effort_limit_sim=100.0,
            velocity_limit_sim=20.0,
            stiffness=20.0,
            damping=2.5,
            armature=0.009,
            side="R",
        ),
    },
)
