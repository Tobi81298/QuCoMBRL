import jax.numpy as jnp

ALPHA_START = 1.0   # linear loss; the only sensible starting point


def alpha_at(step, ramp_start, ramp_steps, final_alpha):
    """alpha at `step`: 1.0 before the ramp, `final_alpha` after, linear between.

    `step` may be a Python int or a traced array -- `jnp.clip` handles both, so
    the loss and the logging cannot drift apart.

    `ramp_steps = 0` means an instant switch: the divisor floors at 1, so
    progress is 0 at `ramp_start` and 1 one step later.
    """
    span = max(int(ramp_steps), 1)
    progress = jnp.clip((step - ramp_start) / span, 0.0, 1.0)
    # linear interpolation that returns both endpoints exactly
    return ALPHA_START * (1.0 - progress) + final_alpha * progress
