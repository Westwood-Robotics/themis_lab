"""TH02 training schedules. Update indices refer to 24 policy steps."""


def stable_schedule(update):
    """Sampling and push curriculum for scratch_stable; no policy-side filter."""
    def ramp(start, end):
        return min(1.0, max(0.0, (update - start) / (end - start)))

    return {
        # Symmetric forward/backward limits; broaden difficulty on the same clock.
        "linear_x_limit": 0.40 + 0.40 * ramp(1000, 4000),
        "stop": 0.30 + 0.15 * ramp(1500, 4500),
        "stand": 0.10 + 0.05 * ramp(1500, 4500),
        "factory": 0.20 + 0.10 * ramp(2000, 4500),
        # A root-velocity kick, NOT an external force in newtons.
        "push_scale": (0.15 * ramp(1000, 3000) + 0.35 * ramp(3000, 6000)
                       + 0.50 * ramp(6000, 9000)),
    }


def stable_reset(env, env_ids, animation, asset_cfg=None, height_offset=0.1,
                 fraction=0.20, noise=0.04):
    from .events import reset_vendor_stance
    fraction = stable_schedule(env.common_step_counter / 24.0)["factory"]
    reset_vendor_stance(env, env_ids, animation, asset_cfg, height_offset, fraction, noise)


def stable_push(env, env_ids, velocity_range, start_iteration=1000, end_iteration=9000,
                initial_scale=0.0, final_scale=1.0):
    from .events import staged_push
    scale = stable_schedule(env.common_step_counter / 24.0)["push_scale"]
    staged_push(env, env_ids, velocity_range, initial_scale=scale, final_scale=scale)

def phase_deficit_ramp(env, env_ids, term_name, steps_per_iteration=24):
    iteration = env.common_step_counter / steps_per_iteration
    fraction = min(max((iteration - 13800) / 250, 0.0), 1.0)
    term = env.reward_manager.get_term_cfg(term_name)
    term.weight = -1.6 - 2.4 * fraction
    env.reward_manager.set_term_cfg(term_name, term)
    return term.weight
