import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import flax.linen as nn
from typing import Callable, List, Optional


# -------------------------
# EMA (batch-parallel scan) with unroll
# -------------------------
def ema_pass_batch(x_bl: jnp.ndarray, alpha: float, unroll: int = 16) -> jnp.ndarray:
    """
    One EMA pass over time, vectorized over batch.

    Args:
        x_bl: (B, L)
        alpha: EMA parameter in (0, 1]
        unroll: scan unroll factor (e.g., 8/16/32)

    Returns:
        y_bl: (B, L)
    """
    if x_bl.ndim != 2:
        raise ValueError(f"Expected x_bl shape (B, L), got {x_bl.shape}")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1].")

    a = 1.0 - alpha
    x_lb = jnp.swapaxes(x_bl, 0, 1)  # (L, B)

    def step(y_prev, x_t):
        # y_prev: (B,), x_t: (B,)
        y_t = alpha * x_t + a * y_prev
        return y_t, y_t

    y0 = x_lb[0]  # (B,)
    _, y_lb = jax.lax.scan(step, y0, x_lb, unroll=unroll)  # (L, B)

    return jnp.swapaxes(y_lb, 0, 1)  # (B, L)


def ema_zero_phase_batch(x_bl: jnp.ndarray, alpha: float, unroll: int = 16) -> jnp.ndarray:
    """
    Zero-phase EMA: forward pass + backward pass.
    """
    y_fwd = ema_pass_batch(x_bl, alpha, unroll=unroll)
    y_bwd = ema_pass_batch(y_fwd[:, ::-1], alpha, unroll=unroll)[:, ::-1]
    return y_bwd


class FixedEMA1D(nn.Module):
    """
    Deterministic EMA smoother for signals shaped (B, L, 1).
    No trainable parameters.
    """
    alpha: float = 0.2
    zero_phase: bool = True
    unroll: int = 16

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if x.ndim != 3 or x.shape[-1] != 1:
            raise ValueError(f"Expected x shape (B, L, 1), got {x.shape}")

        x_bl = x[..., 0]  # (B, L)

        if self.zero_phase:
            y_bl = ema_zero_phase_batch(x_bl, self.alpha, unroll=self.unroll)
        else:
            y_bl = ema_pass_batch(x_bl, self.alpha, unroll=self.unroll)

        return y_bl[..., None]  # (B, L, 1)


class SimpleControlNet(nn.Module):
    hidden_layers: List[int]
    dropout_rate: float
    max_len: int
    activation_fn: Callable = nn.relu

    @nn.compact
    def __call__(self, x, training: bool):
        x = nn.Dense(self.hidden_layers[0])(x)
        x = self.activation_fn(x)

        for size in self.hidden_layers[1:]:
            x = nn.Dense(size)(x)
            x = self.activation_fn(x)
            if self.dropout_rate > 0.0:
                x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        x = nn.Dense(self.max_len)(x)  # (B, max_len) or (max_len,)
        return x


# -------------------------
# Hybrid model with EMA instead of Conv
# -------------------------
class FCEMAModel(nn.Module):
    hidden_layers: List[int]
    dropout_rate: float
    max_len: int
    activation_fn: Callable

    # EMA settings
    ema_alpha: float = 0.2
    ema_zero_phase: bool = True
    ema_unroll: int = 16

    @nn.compact
    def __call__(self, x, training: bool):
        x = SimpleControlNet(
            hidden_layers=self.hidden_layers,
            dropout_rate=self.dropout_rate,
            max_len=self.max_len,
            activation_fn=self.activation_fn,
        )(x, training=training)

        # Ensure batch dim
        if x.ndim == 1:
            x = x[None, :]

        # (B, L, 1)
        x = x.reshape((x.shape[0], self.max_len, 1))

        # Deterministic EMA smoothing
        x = FixedEMA1D(
            alpha=self.ema_alpha,
            zero_phase=self.ema_zero_phase,
            unroll=self.ema_unroll,
        )(x)

        # Flatten back to (B, L)
        x = x[:, :self.max_len, 0]

        # Remove dummy batch if single input
        if x.shape[0] == 1:
            x = x[0]

        return x


class FCEMAModel_2(nn.Module):
    hidden_layers: List[int]
    dropout_rate: float
    max_len: int
    activation_fn: Callable

    # EMA settings
    ema_alpha: float = 0.2
    ema_zero_phase: bool = True
    ema_unroll: int = 16

    @nn.compact
    def __call__(self, x, training: bool):
        # 1. Get the raw phase from the fully connected backbone
        raw_phase = SimpleControlNet(
            hidden_layers=self.hidden_layers,
            dropout_rate=self.dropout_rate,
            max_len=self.max_len,
            activation_fn=self.activation_fn,
        )(x, training=training)

        # Ensure batch dim
        if raw_phase.ndim == 1:
            raw_phase = raw_phase[None, :]
        batch = raw_phase.shape[0]

        # 2. Convert to Cartesian components to avoid the wrapping discontinuity
        ux = jnp.cos(raw_phase)
        uy = jnp.sin(raw_phase)

        # (B, L, 1) for the EMA module
        ux = ux.reshape((batch, self.max_len, 1))
        uy = uy.reshape((batch, self.max_len, 1))

        # 3. Instantiate the EMA smoother
        ema_smoother = FixedEMA1D(
            alpha=self.ema_alpha,
            zero_phase=self.ema_zero_phase,
            unroll=self.ema_unroll,
        )

        # Apply EMA to x and y independently
        ux_smoothed = ema_smoother(ux)
        uy_smoothed = ema_smoother(uy)

        # Flatten back to (B, L)
        ux_smoothed = ux_smoothed[:, :self.max_len, 0]
        uy_smoothed = uy_smoothed[:, :self.max_len, 0]

        # 4. Recover the phase using arctan2 (this naturally restores the constant amplitude)
        smoothed_phase = jnp.arctan2(uy_smoothed, ux_smoothed)

        smoothed_phase = smoothed_phase.reshape((batch, self.max_len))

        # Remove dummy batch if single input
        if smoothed_phase.shape[0] == 1:
            smoothed_phase = smoothed_phase[0]

        return smoothed_phase