"""THEMIS TH02 locomotion task."""
from ...agents.ppo_amp_cfg import get_agent_cfg as shared_agent_cfg

DEFAULT_VARIANT = "themis_rl"
VARIANTS = {DEFAULT_VARIANT: (14_000, 50)}
DEFAULT_CHECKPOINTS = {}
REQUIRES_CHECKPOINT = ()


def get_env_cfg(variant=DEFAULT_VARIANT):
    from .env_cfg import get_env_cfg as build_env
    return build_env(variant)


def get_agent_cfg(variant=DEFAULT_VARIANT):
    if variant != DEFAULT_VARIANT:
        raise ValueError(f"Unknown task: {variant}")
    cfg = shared_agent_cfg()
    cfg["experiment_name"] = "themis_rl"
    cfg["algorithm"]["amp_cfg"]["disc_update_interval"] = 10
    cfg["algorithm"]["entropy_coef"] = 0.0015
    cfg["algorithm"]["amp_cfg"]["grad_penalty_scale"] = 25.0
    cfg["algorithm"]["amp_cfg"]["amp_discriminator"]["task_style_lerp"] = 0.55
    cfg["algorithm"]["amp_cfg"]["amp_discriminator"]["style_reward_scale"] = 2.0
    cfg["algorithm"]["symmetry_cfg"] = {
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "data_augmentation_func": f"{__name__}.symmetry:compute_symmetric_states",
        "mirror_loss_coeff": 0.3,
    }
    return cfg


def configure_runner(runner, env, args, run):
    import json
    import numpy as np
    robot=env.scene['robot']
    readback={}
    for name,a in robot.actuators.items():
        row=dict(joint_names=list(a.joint_names),
                 kp_min=float(a.stiffness.min()),kp_max=float(a.stiffness.max()),
                 kd_min=float(a.damping.min()),kd_max=float(a.damping.max()),
                 actuator_effort_min=float(a.effort_limit.min()),actuator_effort_max=float(a.effort_limit.max()))
        if hasattr(a,'motor_cfg'):
            row.update(motor_current_limit_A=a.motor_cfg['current_limit_A'],
                       motor_Kt_Nm_A=a.motor_cfg['torque_constant_Nm_per_A'])
        readback[name]=row
    (run/'params/motor_readback.json').write_text(json.dumps(readback,indent=2,allow_nan=False))
    np.save(run/'params/actual_joint_armature.npy',robot.root_physx_view.get_dof_armatures().cpu().numpy())
    if hasattr(robot.root_physx_view,'get_dof_max_forces'):
        np.save(run/'params/actual_joint_max_forces.npy',robot.root_physx_view.get_dof_max_forces().cpu().numpy())
    start = runner.current_learning_iteration
    def log_motor_effort(iteration):
        count = iteration-start+1
        if count in (1,args.iterations) or count%args.save_interval==0:
            data = env._motor_effort.summary()
            (run/f'motor_effort_{iteration}.json').write_text(json.dumps(data,indent=2,allow_nan=False))
            writer=runner.logger.writer
            if writer is not None:
                for name,row in data['motors'].items():
                    for key,value in row.items():
                        writer.add_scalar(f'MotorEffort/{name}/{key}',value,iteration)
    runner.on_update=log_motor_effort
    return
