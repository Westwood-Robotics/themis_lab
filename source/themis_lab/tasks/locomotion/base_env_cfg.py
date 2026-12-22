"""Shared flat-ground scene and AMP simulation timing for locomotion tasks."""

from dataclasses import MISSING

from isaaclab import sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from legged_lab.envs.manager_based_amp_env_cfg import ManagerBasedAmpEnvCfg


GROUND_MATERIAL = sim.RigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=1.0,
    dynamic_friction=1.0,
)


@configclass
class FlatSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        max_init_terrain_level=5,
        physics_material=GROUND_MATERIAL,
        visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
    )
    robot: ArticulationCfg = MISSING
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.005, history_length=3, track_air_time=True
    )
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim.DomeLightCfg(intensity=750.0))


@configclass
class BaseLocomotionEnvCfg(ManagerBasedAmpEnvCfg):
    seed = 42
    decimation = 4
    episode_length_s = 20.0
    sim = sim.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics_material=GROUND_MATERIAL,
        physx=sim.PhysxCfg(gpu_max_rigid_patch_count=327680),
    )
    terminal_obs_groups = ("disc",)
