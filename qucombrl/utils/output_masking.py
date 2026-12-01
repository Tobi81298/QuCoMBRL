import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def center_mask(max_len, idx_tocut):
    """Mask centered around the middle, covering idx_tocut elements."""
    start = (max_len - idx_tocut) // 2
    end = start + idx_tocut
    idxs = jnp.arange(max_len)
    return ((idxs >= start) & (idxs < end)).astype(jnp.float64)


def left_mask(max_len, idx_tocut):
    """Mask the first idx_tocut elements."""
    return (jnp.arange(max_len) < idx_tocut).astype(jnp.float64)


def right_mask(max_len, idx_tocut):
    """Mask the last idx_tocut elements."""
    start = max_len - idx_tocut
    idxs = jnp.arange(max_len)
    return (idxs >= start).astype(jnp.float64)


# registry for easy lookup
mask_fns = {
    "center": center_mask,
    "right": right_mask,
    "left": left_mask,
}