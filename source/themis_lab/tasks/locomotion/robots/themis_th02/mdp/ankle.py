"""Isaac Lab actuator wrapper for the TH02 parallel ankle."""
from __future__ import annotations
import json
import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from . import ACTUATION_DIR
from .ankle_math import (
    AnkleTable, FittedAnkle, load_contract, motor_pd_candidate, motor_pd_training_fast,
    motor_pd_training_nosync, measured_q_from_actual, measured_q_dq_from_actual,
    measured_q_dq_from_actual_nosync,
)


class _MappedMotorActuator(IdealPDActuator):

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        contract = load_contract(ACTUATION_DIR)
        self.motor_cfg = contract["ankle_motor"]
        side = cfg.side
        expected = [f"ANKLE_PITCH_{side}", f"ANKLE_ROLL_{side}"]
        self.order = [self.joint_names.index(n) for n in expected]
        if len(self.joint_names) != 2:
            raise ValueError("One ankle actuator must contain exactly pitch and roll")
        self.table = AnkleTable(
            ACTUATION_DIR / self.motor_cfg["mapping_paths"][side],
            self.motor_cfg["mapping_sha256"][side],
            device=self._device,
            dtype=torch.float32,
            joint_limits=contract["ankle_limits_rad"],
        )
        self.invalid_state = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self.command_invalid_state = torch.zeros_like(self.invalid_state)
        self.motor_torque = torch.zeros(self._num_envs, 2, device=self._device)
        self.motor_velocity = torch.zeros_like(self.motor_torque)

    def reset(self, env_ids):
        self.invalid_state[env_ids] = False
        self.command_invalid_state[env_ids] = False
        self.motor_torque[env_ids] = 0
        self.motor_velocity[env_ids] = 0


CONTRACT = json.loads((ACTUATION_DIR / "ankle_motor_gains.json").read_text(encoding="utf8"))


class _CurrentMappedAnkleActuator(_MappedMotorActuator):
    """Same nonlinear mapping/current PD as DiamondAnkleActuator, no new terminations."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.table.lower[:] = self.table.lower.new_tensor([-0.945, -0.37])
        self.table.upper[:] = self.table.upper.new_tensor([0.955, 0.37])
        motor = CONTRACT["ankle_current_gain"]
        self.motor_cfg["torque_constant_Nm_per_A"] = motor["Kt_Nm_per_A"]
        self.motor_cfg["current_limit_A"] = motor["current_limit_A"]


class ParallelAnkleActuator(_CurrentMappedAnkleActuator):

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.kinematic_side = cfg.side
        self.fitted = FittedAnkle(cfg.side)
        self.vendor_table_outside = torch.zeros_like(self.invalid_state)

    def reset(self, env_ids):
        super().reset(env_ids)
        self.vendor_table_outside[env_ids] = False

    def compute(self, control_action, joint_pos, joint_vel):
        ids = self.order
        (q, dq) = (joint_pos[:, ids], joint_vel[:, ids])
        goal = control_action.joint_positions[:, ids]
        goalvel = (
            None if control_action.joint_velocities is None else control_action.joint_velocities[:, ids]
        )
        ff = None if control_action.joint_efforts is None else control_action.joint_efforts[:, ids]
        use_nosync = getattr(self, "_nosync_training", False)
        pd_fn = motor_pd_training_nosync if use_nosync else motor_pd_training_fast
        (result, valid, diag) = pd_fn(
            self.table,
            self.kinematic_side,
            q,
            dq,
            goal,
            self.stiffness[:, ids],
            self.damping[:, ids],
            self.motor_cfg["torque_constant_Nm_per_A"],
            self.motor_cfg["current_limit_A"],
            goalvel,
            ff,
            self.fitted,
        )
        if not use_nosync:
            self.vendor_table_outside |= ~self.table.evaluate(q)[2]
        self.invalid_state |= ~diag["analytic_valid"]
        self.command_invalid_state |= ~valid
        self.motor_torque.copy_(diag["motor_torque"])
        self.motor_velocity.copy_(diag["motor_velocity"])
        observer = getattr(self, "observe_requested_effort", None)
        if observer is not None:
            observer(diag, valid)
        self.applied_effort[:, ids] = result
        self.computed_effort.copy_(self.applied_effort)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class ParallelAnkleCfg(IdealPDActuatorCfg):
    class_type: type = _MappedMotorActuator
    side: str = "L"
    stiffness: float = 12.0
    damping: float = 1.2
    effort_limit: float = 100.0
    effort_limit_sim: float = 100.0
    velocity_limit: float = 8.0
    velocity_limit_sim: float = 8.0
    armature: float = 0.009
