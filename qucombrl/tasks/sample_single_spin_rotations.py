import jax
jax.config.update("jax_enable_x64", True)
from collections import Counter
import jax.numpy as jnp
import numpy as np

def denormalize_task(input_value, min_vals, max_vals, symmetric_rotation=False):
    """
    Denormalizes the input value based on the provided min and max values.
    If symmetric_rotation is True, the rotation column (index 2) is
    denormalized from [-1, 1] instead of [0, 1].
    """
    result = input_value * (max_vals - min_vals) + min_vals
    if symmetric_rotation:
        # Undo [-1, 1] normalization for rotation column
        beta_min = min_vals[2]
        beta_max = max_vals[2]
        result = result.at[..., 2].set(
            input_value[..., 2] * (beta_max - beta_min) / 2
            + (beta_max + beta_min) / 2
        )
    return result


def _duration_probs(config, n_timesteps, xp=jnp):
    """Sampling weights over the duration grid from the LongShortRatio ramp.

    `xp=np` gives the same weights as a host array, for decisions that must not
    touch the device.
    """
    prob_ratio = config["LongShortRatio"]
    if prob_ratio == 1.0:
        weights = xp.ones(n_timesteps)
    elif prob_ratio > 1.0:
        # later timesteps have higher probability
        weights = 1.0 + (prob_ratio - 1.0) * xp.arange(n_timesteps) / (n_timesteps - 1)
    else:
        # earlier timesteps have higher probability
        weights = 1.0 + ((1.0 / prob_ratio) - 1.0) * (1.0 - xp.arange(n_timesteps) / (n_timesteps - 1))
    return weights / weights.sum()


def duration_grid(config):
    """All trainable durations, in timesteps, as a host int array."""
    n_timesteps = int((config["MaxTrainingDuration"] - config["MinTrainingDuration"])
                      / config["TrainingDurationGrid"]) + 1
    return config["MinTrainingDuration"] + np.arange(n_timesteps) * config["TrainingDurationGrid"]


def task_bounds(config):
    """(min_vals, max_vals) for input normalization -- derived purely from config.

    Nothing here depends on which samples get drawn, which is what makes
    per-batch resampling safe: the normalization the network sees is identical
    for every batch and for the fixed test batch.
    """
    return _bounds(config)


def _bounds(config):
    # jnp.min/jnp.max, not the Python builtins: builtin min() iterates the array,
    # which under jit unstacks it into tracers and then fails on the comparison.
    # Same value either way; this keeps task_bounds usable inside a jitted sampler.
    min_vals = jnp.array([
        config["MinTrainingDuration"],
        config["OffsetRange"][0],
        jnp.min(jnp.asarray(config["BetaValues"])),
        config["FieldInhomegenityRange"][0],
    ])
    max_vals = jnp.array([
        config["MaxTrainingDuration"],
        config["OffsetRange"][1],
        jnp.max(jnp.asarray(config["BetaValues"])),
        config["FieldInhomegenityRange"][1],
    ])
    return min_vals, max_vals


def sample_tasks(config, key, n):
    """Draw `n` normalized tasks. No pool, no split -- used once per training step.

    Returns (data, min_vals, max_vals) with data of shape (n, 4):
    [duration, offset, rotation angle, field inhomogeneity], normalized to [0, 1]
    (rotation to [-1, 1] when SymmetricRotationNorm is set).
    """
    symmetric_rotation = config.get("SymmetricRotationNorm", 0) == 1
    min_vals, max_vals = task_bounds(config)

    # Split into 5 (k5 unused) to keep the same key stream as the original runs.
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)

    # Durations live on a grid of multiples of TrainingDurationGrid.
    n_timesteps = int((config["MaxTrainingDuration"] - config["MinTrainingDuration"])
                      / config["TrainingDurationGrid"]) + 1
    p = _duration_probs(config, n_timesteps)
    idx = jax.random.choice(k1, n_timesteps, shape=(n, 1), p=p)
    x1 = config["MinTrainingDuration"] + idx * config["TrainingDurationGrid"]

    x2 = jax.random.uniform(k2, (n, 1), minval=config["OffsetRange"][0],
                            maxval=config["OffsetRange"][1])
    x3 = jax.random.choice(k3, jnp.array(config["BetaValues"], dtype=float),
                           (n, 1), replace=True)
    x4 = jax.random.uniform(k4, (n, 1), minval=config["FieldInhomegenityRange"][0],
                            maxval=config["FieldInhomegenityRange"][1])

    data = jnp.hstack([x1, x2, x3, x4])

    range_vals = max_vals - min_vals
    range_vals = jnp.where(range_vals == 0, 1.0, range_vals)
    full_data = (data - min_vals) / range_vals

    if symmetric_rotation:
        beta_min, beta_max = min_vals[2], max_vals[2]
        beta_mid = (beta_max + beta_min) / 2
        beta_half_range = (beta_max - beta_min) / 2
        beta_half_range = jnp.where(beta_half_range == 0, 1.0, beta_half_range)
        full_data = full_data.at[:, 2].set((data[:, 2] - beta_mid) / beta_half_range)

    return full_data, min_vals, max_vals


def sample_task_batch(config, key):
    """DEPRECATED pool-and-split sampler. Use `sample_tasks` instead.

    Kept for `tests/sandbox/` and any caller that still wants a fixed pool split
    by `DataSplitRatio`. `main.py` no longer uses it: an epoch is one batch, and
    each step draws fresh tasks via `sample_tasks`.

    Create normalized training and testing data from config parameters.

    Args:
        config (dict): A dictionary with the following keys:
            - n_samples (int)
            - split_ratio (float)
            - beta_vals (array-like)
            - dt (float)
            - offset (list or tuple of [min, max])
            - b_amplitude (list or tuple of [min, max])
            - min_time (int)
            - max_time (int)
            - timestep (int)
            - SymmetricRotationNorm (int, 0 or 1): if 1, normalize
              rotation angles to [-1, 1]; if 0, normalize to [0, 1]
        key: jax.random.PRNGKey

    Returns:
        train_data: normalized training samples
        test_data: normalized testing samples
        min_vals: array of min values for normalization
        max_vals: array of max values for normalization
    """

    symmetric_rotation = config.get("SymmetricRotationNorm", 0) == 1

    # Min/Max value arrays for normalization
    min_vals = jnp.array([
        config["MinimalTime"],
        config["OffsetRange"][0],
        min(config["BetaValues"]),
        config["FieldInhomegenityRange"][0],
    ])
    max_vals = jnp.array([
        config["MaximalTime"],
        config["OffsetRange"][1],
        max(config["BetaValues"]),
        config["FieldInhomegenityRange"][1],
    ])

    # Random keys
    key, k1, k2, k3, k4, subkey = jax.random.split(key, 6)

    # Sample time values (multiples of `timestep`)
    n_timesteps = int((config["MaximalTime"] - config["MinimalTime"]) / config["TimestepData"]) + 1

    # --- OLD VERSION (LongShortRatio ramp) ---
    prob_ratio = config["LongShortRatio"]  # ratio: last probability is r times the first (if <1 → early timesteps more likely)
    if prob_ratio == 1.0:
        weights = jnp.ones(n_timesteps)
    elif prob_ratio > 1.0:
        # later timesteps have higher probability
        weights = 1.0 + (prob_ratio - 1.0) * jnp.arange(n_timesteps) / (n_timesteps - 1)
    else:
        # earlier timesteps have higher probability
        weights = 1.0 + ((1.0 / prob_ratio) - 1.0) * (1.0 - jnp.arange(n_timesteps) / (n_timesteps - 1))
    probs = weights / weights.sum()

    idx = jax.random.choice(k1, n_timesteps, shape=(config["SampleNumber"], 1), p=probs)
    x1 = config["MinimalTime"] + idx * config["TimestepData"]

    # Sample offset values uniformly
    x2 = jax.random.uniform(
        k2,
        (config["SampleNumber"], 1),
        minval=config["OffsetRange"][0],
        maxval=config["OffsetRange"][1],
    )

    # Sample rotation angles
    x3 = jax.random.choice(
        k3,
        jnp.array(config["BetaValues"], dtype=float),
        (config["SampleNumber"], 1),
        replace=True,
    )

    # Sample amplitudes
    x4 = jax.random.uniform(
        k4,
        (config["SampleNumber"], 1),
        minval=config["FieldInhomegenityRange"][0],
        maxval=config["FieldInhomegenityRange"][1],
    )

    # Stack raw data
    data = jnp.hstack([x1, x2, x3, x4])

    # Normalize: default [0, 1] for all columns
    range_vals = max_vals - min_vals
    range_vals = jnp.where(range_vals == 0, 1.0, range_vals)
    full_data = (data - min_vals) / range_vals

    # Override rotation column to [-1, 1] if flag is set
    if symmetric_rotation:
        beta_min = min_vals[2]
        beta_max = max_vals[2]
        beta_mid = (beta_max + beta_min) / 2
        beta_half_range = (beta_max - beta_min) / 2
        beta_half_range = jnp.where(beta_half_range == 0, 1.0, beta_half_range)
        full_data = full_data.at[:, 2].set(
            (data[:, 2] - beta_mid) / beta_half_range
        )

    # Shuffle and split
    indices = jax.random.permutation(subkey, config["SampleNumber"])
    split = int(config["DataSplitRatio"] * config["SampleNumber"])
    train_data, test_data = full_data[indices[:split]], full_data[indices[split:]]

    return train_data, test_data, min_vals, max_vals

