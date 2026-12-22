"""Reward weight schedules indexed by simulator control steps."""

from __future__ import annotations


def ramp_reward_weight(
    env, env_ids, term_name, target_weight, start_iteration, end_iteration, steps_per_iteration=24,
    initial_weight=0.0,
):
    """Move a reward from its initial weight to its target between two PPO iterations.

    The gait penalties found by fine-tuning a walking policy (double support, foot twist, foot stagger,
    arm posture) are strong enough to stop a policy that cannot walk yet from learning to walk, so a
    from-scratch run starts without them and phases them in. ``env.common_step_counter`` counts
    environment steps; an iteration is ``num_steps_per_env`` (24) of them.
    """
    iteration = env.common_step_counter / steps_per_iteration
    fraction = min(max((iteration - start_iteration) / (end_iteration - start_iteration), 0.0), 1.0)
    term = env.reward_manager.get_term_cfg(term_name)
    term.weight = initial_weight * (1.0 - fraction) + target_weight * fraction
    env.reward_manager.set_term_cfg(term_name, term)
    return term.weight
