"""Train one network of the hidden-layer benchmark.

    python scripts/train_ur.py --family pos --layers 5 --width 512

`pos` covers rotation angles in [0, pi], `neg` covers (pi, 2 pi].
"""
import argparse
import datetime
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# 312 optimizer steps = one pass over 49,920 tasks at batch 128 (the "epoch" of the published runs).
# All *Interval / *Steps values below are in optimizer steps.
STEPS_PER_OLD_EPOCH = 312

# Seeds of the published runs, read from their W&B configs.
DEFAULT_SEED = 3584976160
SEEDS = {("pos", 7, 2048): 2057805733, ("neg", 7, 2048): 2057805736}


def beta_values(family):
    if family == "pos":
        return jnp.arange(0, 1.125, 0.125) * jnp.pi
    return jnp.concatenate([
        jnp.array([181 * jnp.pi / 180]),            # 181 deg, just above the boundary
        jnp.arange(1.125, 2.125, 0.125) * jnp.pi,
    ])


def build_config(family, layers, width, wandb_mode="online", autodiff=False):
    name = f"{family}_{layers}x{width}"
    return {
        "ReversibleBackprop": 0 if autodiff else 1,
        # --- General experiment parameters ---
        "WandbProject": "half_rotation_space",
        "WandbLogging": wandb_mode,
        "Seed": SEEDS.get((family, layers, width), DEFAULT_SEED),
        "RunName": f'{name}_{datetime.datetime.now().strftime("%Y-%m-%d")}',

        # --- Network parameters ---
        "ModelArchitecture": "FCEMAModel_2",
        "ActivationFunction": "relu",
        "HiddenLayers": [width] * layers,
        "Optimizer": "adan",
        "OptimizerScheduler": "exponential",

        # --- Training parameters ---
        "BatchSize": 128,
        "TestBatchSize": 1024,

        # --- Phase 1: constant learning rate ---
        "MaxTrainingStepsInitial": 4_056_000,
        "LearningRateStartInitialTraining": 0.0002,
        "LearningRateEndInitialTraining": 0.0002,
        "OptimizerDecayRateInitialTraining": 0.95,
        "OptimizerDecayStepsInitial": 6_240,

        # --- Loss curriculum: J -> J**alpha, anchored at MaxTrainingStepsInitial ---
        "FineTuningAlpha": 0.2,
        "AlphaRampSteps": 312,

        # --- Phase 2: fine tuning ---
        "MaxTrainingStepsFineTuning": 8_424_000,
        "LearningRateStartFineTuning": 0.000005,
        "LearningRateEndFineTuning": 0.000005,
        "OptimizerDecayRateFineTuning": 0.95,
        "OptimizerDecayStepsFineTuning": 6_240,

        # --- Physical parameters ---
        "RabiFrequency": float(2 * jnp.pi * 10000),
        "Theta": float(jnp.pi / 2),
        "Phi": float(jnp.pi / 2),
        "Alignment": "center",
        "BetaValues": beta_values(family),
        "OffsetPoints": 101,
        "OffsetRangeHz": [0, 50_000],   # +-50 kHz
        "AmplitudePoints": 5,
        "B1RangePercent": [0, 20],      # +-20%, amplitude 0.8 .. 1.2

        # --- Pulse geometry (all in timesteps) ---
        "MaxPulseSteps": 900,
        "MaxTrainingDuration": 900,
        "MinTrainingDuration": 10,
        "Timestep": 0.5e-6,
        "TrainingDurationGrid": 10,

        # --- Logging parameters ---
        "WandbLogginInterval": STEPS_PER_OLD_EPOCH,
        "WandbSavingInterval": 5_000 * STEPS_PER_OLD_EPOCH,

        "StartFromCheckpoint": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["pos", "neg"], required=True)
    parser.add_argument("--layers", type=int, choices=[5, 7], default=7)
    parser.add_argument("--width", type=int, choices=[512, 1024, 2048], default=2048)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--autodiff", action="store_true",
                        help="gradient by autodiff as for the published networks (default: reversible backward pass)")
    args, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest      # main.start() parses its own --time_limit

    from qucombrl.main import start
    start(build_config(args.family, args.layers, args.width, args.wandb_mode, args.autodiff))
