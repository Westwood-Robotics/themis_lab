"""Alternating phase clock shared by observations and rewards."""

from __future__ import annotations
import torch


def command_is_stand(command):
    return (torch.linalg.vector_norm(command[..., :2], dim=-1) < 0.02) & (command[..., 2].abs() < 0.04)


def advance_phase(phase, command, dt, period=0.8):
    return torch.remainder(phase + (~command_is_stand(command)).to(phase.dtype) * (dt / period), 1.0)


def _phase(env):
    if not hasattr(env, "_v4r_phase"):
        env._v4r_phase = torch.zeros(env.num_envs, device=env.device)
        env._v4r_phase_step = int(env.common_step_counter)
    if env._v4r_phase_step != int(env.common_step_counter):
        env._v4r_phase.copy_(
            advance_phase(env._v4r_phase, env.command_manager.get_command("base_velocity"), env.step_dt)
        )
        env._v4r_phase_step = int(env.common_step_counter)
    return env._v4r_phase


def phase_observation(env):
    phase = 2 * torch.pi * _phase(env)
    return torch.stack((phase.sin(), phase.cos()), -1)


def reset_phase(env, env_ids):
    phase = _phase(env)
    phase[env_ids] = 0.0
