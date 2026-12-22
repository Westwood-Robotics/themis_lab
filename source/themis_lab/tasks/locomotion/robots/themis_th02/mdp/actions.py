"""Delayed joint targets with actuator-domain projection."""

from __future__ import annotations
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from .action_math import CONFIG, JOINTS, TargetTransform
import torch


class DelayedJointPositionAction(JointPositionAction):
    """After each policy step, keep the previous targets for a random number of physics substeps.

    With sim.dt 0.005 and decimation 4, ``max_delay_substeps=4`` covers 0-20 ms of latency.
    The delay is resampled per environment at every reset.
    """

    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._previous = self._processed_actions.clone()
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._substep = 0

    def process_actions(self, actions):
        self._previous = self._processed_actions
        super().process_actions(actions)
        self._substep = 0

    def apply_actions(self):
        delayed = (self._delay > self._substep).unsqueeze(-1)
        targets = torch.where(delayed, self._previous, self._processed_actions)
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        offset = self._offset[env_ids] if isinstance(self._offset, torch.Tensor) else self._offset
        self._processed_actions[env_ids] = offset
        count = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        self._delay[env_ids] = torch.randint(
            self.cfg.min_delay_substeps, self.cfg.max_delay_substeps + 1, (count,), device=self.device
        )



class ThemisJointAction(DelayedJointPositionAction):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if abs(float(env.step_dt) - 0.02) > 1e-07:
            raise ValueError("Parallel ankle requires the deployment 20ms policy period")
        self.transform = TargetTransform(self._joint_names, self.device)
        self._offset = self.transform.default.expand(self.num_envs, -1).clone()
        self.unclipped_targets = torch.zeros_like(self._processed_actions)
        self.previous_target = self._processed_actions.clone()
        self._env = env

    def process_actions(self, actions):
        # One immutable snapshot per 20 ms command, before the base class processes it.
        self.previous_target = self._processed_actions.clone()
        super().process_actions(actions)
        self.unclipped_targets = actions * self._scale + self._offset
        self._processed_actions = self.transform.transition(self.unclipped_targets, self.previous_target)

    def reset(self, env_ids=None):
        with torch.inference_mode(False):
            for name in ("_raw_actions", "_processed_actions", "_previous", "_delay", "unclipped_targets", "previous_target"):
                value = getattr(self, name)
                if value.is_inference():
                    setattr(self, name, value.detach().clone())
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        q = self._asset.data.joint_pos[ids][:, self._joint_ids]
        self._processed_actions[ids] = q
        self._previous[ids] = q
        self.previous_target[ids] = q
        self.unclipped_targets[ids] = q


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    min_delay_substeps: int = 0
    max_delay_substeps: int = 4
