import os

import jax
jax.config.update("jax_enable_x64", True)

import sys
import time
import datetime
import jax.numpy as jnp


# Import training entrypoint
from qucombrl.main import start

# --- High model: beta in [157.5°, 382.5°] (extended by ±pi/8 beyond (180°, 360°]) ---
# Training slightly beyond the evaluated range keeps edge effects of the input normalization outside (180°, 360°].
# 312 optimizer steps = one pass over 49,920 tasks at batch 128 (the "epoch" of the published runs).
# All *Interval / *Steps values below are in optimizer steps.
STEPS_PER_OLD_EPOCH = 312

wandb_config = {
    # --- General experiment parameters ---
    "WandbProject": "half_rotation_space",
    "WandbLogging": "online",            # "online" or "disabled"
    "Seed": 3584976160,
    "RunName": f'high_extended_rot{datetime.datetime.now().strftime("%Y-%m-%d")}',

    # --- Network parameters ---
    "ModelArchitecture": "FCEMAModel_2",
    "ActivationFunction": "relu",
    "HiddenLayers": [2048, 2048, 2048, 2048, 2048, 2048, 2048],
    "Optimizer": "adan",
    "OptimizerScheduler": "exponential",

    # --- Training parameters ---
    "BatchSize": 128,
    "TestBatchSize": 1024,

    # --- Single phase: constant LR, alpha curriculum handled in loss ---
    "MaxTrainingStepsInitial": 4_056_000,
    "LearningRateStartInitialTraining":   0.0002,
    "LearningRateEndInitialTraining":     0.0002,
    "OptimizerDecayRateInitialTraining":  0.95,
    "OptimizerDecayStepsInitial": 6_240,


    # --- Loss curriculum: J -> J**alpha once fine tuning starts. The ramp
    # is anchored at MaxTrainingStepsInitial, so it cannot drift out of
    # sync with the schedule. Omit both keys to disable.
    "FineTuningAlpha": 0.2,
    "AlphaRampSteps": 312,

    # --- Fine tuning ---
    "MaxTrainingStepsFineTuning": 8_424_000,
    "LearningRateStartFineTuning":   0.000005,
    "LearningRateEndFineTuning":     0.000005,
    "OptimizerDecayRateFineTuning":  0.95,
    "OptimizerDecayStepsFineTuning": 6_240,

    # --- Physical parameters ---
    "RabiFrequency": float(2 * jnp.pi * 10000),
    "Theta": float(jnp.pi / 2),
    "Phi": float(jnp.pi / 2),
    "Alignment": "center",                  # left, right, center
    # Extended beta grid: 157.5°, 181°, 202.5°, 225°, ..., 360°, 382.5°
    "BetaValues": jnp.concatenate([
        jnp.array([7 * jnp.pi / 8]),              # 157.5° — padding below 180°
        jnp.array([181 * jnp.pi / 180]),           # 181° — just above boundary (original anchor)
        jnp.arange(1.125, 2.125, 0.125) * jnp.pi, # 202.5° … 360° (original range)
        jnp.array([17 * jnp.pi / 8]),             # 382.5° — padding above 360°
    ]),
    "OffsetPoints": 101,
    "OffsetRangeHz": [0, 50_000],   # +-50 kHz (notebooks call this delta-delta = 100 kHz)
    "AmplitudePoints": 5,
    "B1RangePercent": [0, 20],        # +-20%, amplitude 0.8 .. 1.2

    # --- Pulse geometry (all in timesteps) ---
    "MaxPulseSteps": 900,
    "MaxTrainingDuration": 900,
    "MinTrainingDuration": 10,
    "Timestep": 0.5e-6,
    "TrainingDurationGrid": 10,


    # --- Logging parameters ---
    "WandbLogginInterval": STEPS_PER_OLD_EPOCH,            # 312
    "WandbSavingInterval": 5_000 * STEPS_PER_OLD_EPOCH,   # 1,560,000

    # --- Resume training parameters ---
    "StartFromCheckpoint": False,
    }


if __name__ == "__main__":
    start(wandb_config)
