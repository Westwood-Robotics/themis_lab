"""Velocity command modes and walk-to-stop sampling."""

from __future__ import annotations
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.utils import configclass
import torch


def slew_command(current, target, limits, dt):
    return current + (target - current).clamp(-limits * dt, limits * dt)


class ThemisModeVelocityCommand(UniformVelocityCommand):
    """Uniform commands plus a share of pure single-axis commands.

    Independent uniform sampling almost never produces a clean backward, side-step or in-place
    turn command, and a forward-dominated policy can ignore the small leftover components. Pure
    modes zero the other two axes and keep the active one at least ``min_pure_command`` in size.

    With ``acceleration_limits`` the policy sees the sampled goal through the same rate limiter that
    deployment applies to joystick input, so it learns ramps between any two commands (walk to stop,
    forward to backward, turn to side step) instead of only step changes every resample.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._mode_probabilities = torch.tensor(cfg.mode_probabilities, device=self.device)
        self.smoothed_command_b = self.vel_command_b.clone()
        self._acceleration = (
            None
            if cfg.acceleration_limits is None
            else torch.tensor(cfg.acceleration_limits, device=self.device)
        )

    @property
    def command(self):
        return self.vel_command_b if self._acceleration is None else self.smoothed_command_b

    def reset(self, env_ids=None):
        extras = super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self.smoothed_command_b[env_ids] = self.vel_command_b[env_ids]
        return extras

    def _update_command(self):
        super()._update_command()
        if self._acceleration is not None:
            self.smoothed_command_b.copy_(
                slew_command(
                    self.smoothed_command_b, self.vel_command_b, self._acceleration, self._env.step_dt
                )
            )

    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_vel_xy"] += (self.command[:, :2] - self.robot.data.root_lin_vel_b[:, :2]).norm(
            dim=-1
        ) / steps
        self.metrics["error_vel_yaw"] += (
            self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]
        ).abs() / steps

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        count = len(env_ids)
        mode = torch.multinomial(self._mode_probabilities, count, replacement=True)
        command = self.vel_command_b[env_ids]
        ranges = (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)
        for axis, ((low, high), minimum) in enumerate(zip(ranges, self.cfg.min_pure_command)):
            negative = torch.rand(count, device=self.device) < 0.5
            limit = torch.where(
                negative, torch.full_like(command[:, axis], -low), torch.full_like(command[:, axis], high)
            )
            magnitude = minimum + torch.rand(count, device=self.device) * (limit - minimum).clamp(min=0.0)
            pure = torch.where(negative, -magnitude, magnitude)
            command[:, axis] = torch.where(
                mode == axis + 1, pure, torch.where(mode > 0, 0.0, command[:, axis])
            )
        self.vel_command_b[env_ids] = command


class LowSpeedCommandBase(ThemisModeVelocityCommand):
    """Half of pure vx/vy goals use 0.05--0.15 m/s; applied before stop scheduling."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        goal = self.vel_command_b[env_ids].clone()
        pure = (goal.abs() > 1e-06).sum(-1) == 1
        selected = (
            (torch.rand(len(env_ids), device=self.device) < 0.5) & pure & ~self.is_standing_env[env_ids]
        )
        for axis in (0, 1):
            mask = selected & (goal[:, axis].abs() > 1e-06)
            magnitude = 0.05 + 0.1 * torch.rand(len(env_ids), device=self.device)
            goal[:, axis] = torch.where(mask, goal[:, axis].sign() * magnitude, goal[:, axis])
        self.vel_command_b[env_ids] = goal


class StopScheduleMixin:
    stop_probability = 0.3
    moving_seconds = (3.0, 6.0)
    holding_seconds = (4.0, 6.0)

    def _stop_buffers(self):
        if not hasattr(self, "_walk_stop_at"):
            with torch.inference_mode(False):
                self._walk_stop_at = torch.full((self.num_envs,), -1.0, device=self.device)
                self._walk_stop_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._walk_stop_fired = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._walk_stop_resetting = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._walk_stop_eligible_total = torch.zeros((), dtype=torch.long, device=self.device)
                self._walk_stop_selected_total = torch.zeros((), dtype=torch.long, device=self.device)
                self._walk_stop_started_total = torch.zeros((), dtype=torch.long, device=self.device)

    def _schedule_now(self, env_ids):
        """Isaac resets command managers before zeroing episode_length_buf."""
        self._stop_buffers()
        elapsed = (
            self._env.episode_length_buf[env_ids].to(dtype=self.vel_command_b.dtype) * self._env.step_dt
        )
        return torch.where(self._walk_stop_resetting[env_ids], torch.zeros_like(elapsed), elapsed)

    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not len(env_ids):
            return
        super()._resample_command(env_ids)
        self._stop_buffers()
        self._walk_stop_at[env_ids] = -1.0
        self._walk_stop_active[env_ids] = False
        self._walk_stop_fired[env_ids] = False
        moving = self.vel_command_b[env_ids].abs().amax(dim=1) > 1e-06
        standing = self.is_standing_env[env_ids]
        limit_values = tuple(self.cfg.acceleration_limits or ())
        if len(limit_values) != 3 or any((v <= 0 for v in limit_values)):
            raise ValueError("Stop schedule needs positive deployment-matched acceleration limits")
        limits = torch.as_tensor(limit_values, device=self.device, dtype=self.vel_command_b.dtype)
        now_all = self._schedule_now(env_ids)
        remaining = float(self._env.max_episode_length_s) - now_all
        max_slew = (self.vel_command_b[env_ids].abs() / limits).amax(dim=1)
        required = self.moving_seconds[1] + self.holding_seconds[1] + max_slew + 2.0 * self._env.step_dt
        eligible = moving & ~standing & (remaining >= required)
        selected = (torch.rand(len(env_ids), device=self.device) < self.stop_probability) & eligible
        self._walk_stop_eligible_total += eligible.sum()
        self._walk_stop_selected_total += selected.sum()
        ids = env_ids[selected]
        if not len(ids):
            return
        move = torch.empty(len(ids), device=self.device).uniform_(*self.moving_seconds)
        hold = torch.empty(len(ids), device=self.device).uniform_(*self.holding_seconds)
        now = self._schedule_now(ids)
        self._walk_stop_at[ids] = now + move
        self._walk_stop_active[ids] = True
        slew = (self.vel_command_b[ids].abs() / limits).amax(dim=1)
        self.time_left[ids] = move + slew + hold + 2.0 * self._env.step_dt

    def _update_command(self):
        self._stop_buffers()
        now = self._env.episode_length_buf.to(dtype=self._walk_stop_at.dtype) * self._env.step_dt
        stop = self._walk_stop_active & (now >= self._walk_stop_at)
        started = stop & ~self._walk_stop_fired
        self._walk_stop_started_total += started.sum()
        self._walk_stop_fired |= started
        self.vel_command_b[stop] = 0.0
        super()._update_command()

    def stop_schedule_counters(self):
        self._stop_buffers()
        return {
            "eligible": self._walk_stop_eligible_total,
            "selected": self._walk_stop_selected_total,
            "started": self._walk_stop_started_total,
            "active_now": self._walk_stop_active.sum(),
        }


class ThemisVelocityCommand(StopScheduleMixin, LowSpeedCommandBase):

    def _ground_buffers(self):
        if not hasattr(self, "_ground_until"):
            with torch.inference_mode(False):
                self._ground_until = torch.full((self.num_envs,), -1.0, device=self.device)
                self._ground_goal = torch.zeros((self.num_envs, 3), device=self.device)
                self._ground_wait = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._ground_buffers()
        self._ground_wait[env_ids] = False
        self._ground_until[env_ids] = -1.0
        self._ground_goal[env_ids] = 0.0
        super()._resample_command(env_ids)
        pending = getattr(self._env, "_ground_control_ground_pending", None)
        if pending is None:
            return
        ids = env_ids[pending[env_ids]]
        if not len(ids):
            return
        self._ground_goal[ids] = self.vel_command_b[ids]
        hold = torch.empty(len(ids), device=self.device).uniform_(2.0, 4.0)
        now = self._schedule_now(ids)
        self._ground_until[ids] = now + hold
        self._ground_wait[ids] = True
        self._walk_stop_at[ids] += hold
        self.time_left[ids] += hold
        self.vel_command_b[ids] = 0.0
        self.smoothed_command_b[ids] = 0.0
        pending[ids] = False

    def _update_command(self):
        self._ground_buffers()
        now = self._env.episode_length_buf * self._env.step_dt
        release = self._ground_wait & (now >= self._ground_until)
        self.vel_command_b[release] = self._ground_goal[release]
        self._ground_wait[release] = False
        self.vel_command_b[self._ground_wait] = 0.0
        super()._update_command()

    def reset(self, env_ids=None):
        self._ground_buffers()
        ids = slice(None) if env_ids is None else env_ids
        self._ground_wait[ids] = False
        self._ground_until[ids] = -1.0
        self._stop_buffers()
        self._walk_stop_resetting[ids] = True
        try:
            return super().reset(env_ids)
        finally:
            self._walk_stop_resetting[ids] = False


class StableVelocityCommand(ThemisVelocityCommand):
    """Keep all directions; gradually sample more walking-to-zero transitions."""

    def _resample_command(self, env_ids):
        from .curriculum import stable_schedule
        values = stable_schedule(self._env.common_step_counter / 24.0)
        self.stop_probability = values["stop"]
        self.cfg.rel_standing_envs = values["stand"]
        speed = values["linear_x_limit"]
        self.cfg.ranges.lin_vel_x = (-speed, speed)
        super()._resample_command(env_ids)


@configclass
class ThemisModeVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = ThemisModeVelocityCommand
    mode_probabilities: tuple[float, float, float, float] = (0.4, 0.2, 0.2, 0.2)
    min_pure_command: tuple[float, float, float] = (0.1, 0.1, 0.15)
    acceleration_limits: tuple[float, float, float] | None = None
