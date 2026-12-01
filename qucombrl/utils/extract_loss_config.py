import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import flax
from dataclasses import dataclass

@flax.struct.dataclass
class LossConfig:
    """Immutable, JAX-friendly configuration for loss functions."""
    MinimumInputValues: jnp.ndarray
    MaximumInputValues: jnp.ndarray
    RabiFrequency: jnp.ndarray
    Theta: jnp.ndarray
    Phi: jnp.ndarray
    MaxPulseSteps: int
    Timestep: jnp.ndarray
    OffsetPoints: int
    AmplitudePoints: int
    TestBatchSize: int
    BatchSize: int
    Alignment: str
    SymmetricRotationNorm: int
    # --- Alpha curriculum: J -> J**alpha, 1.0 ramping to FineTuningAlpha ---
    FineTuningAlpha: float      # alpha after the ramp; 1.0 = no curriculum
    AlphaRampSteps: int         # ramp length in optimizer steps; 0 = instant
    AlphaRampStart: int         # resolved here, = MaxTrainingStepsInitial
    # --- 1 = analytic reversible backward pass (single_spin_rf.Infidelity_reversible); 0 = autodiff (default) ---
    ReversibleBackprop: int = flax.struct.field(pytree_node=False, default=0)


def _alpha_fields(config: dict) -> dict:
    """Resolve the alpha curriculum. Stored configs of the published runs use the keys
    AlphaCurriculumStart / AlphaCurriculumEnd (alpha 1.0 -> 0.2); these are translated."""
    if "AlphaCurriculumStart" in config and "FineTuningAlpha" not in config:
        start = int(config["AlphaCurriculumStart"])
        end = int(config.get("AlphaCurriculumEnd", start + 1))
        return {"FineTuningAlpha": 0.2,
                "AlphaRampSteps": max(end - start, 0),
                "AlphaRampStart": start}

    return {
        "FineTuningAlpha": float(config.get("FineTuningAlpha", 1.0)),
        "AlphaRampSteps": int(config.get("AlphaRampSteps", 0)),
        # The ramp sits at the phase-1 -> phase-2 boundary.
        "AlphaRampStart": int(config.get(
            "MaxTrainingStepsInitial",
            config.get("MaximumNumberEpochsInitialTraining", 0))),
    }


def extract_loss_config(config: dict) -> LossConfig:
    """Extract and JAX-cast all fields to float64 or int for JIT compatibility."""
    return LossConfig(
        **_alpha_fields(config),
        MinimumInputValues=jnp.array(config["MinimumInputValues"], dtype=jnp.float64),
        MaximumInputValues=jnp.array(config["MaximumInputValues"], dtype=jnp.float64),
        RabiFrequency=jnp.array(config["RabiFrequency"], dtype=jnp.float64),
        Theta=jnp.array(config["Theta"], dtype=jnp.float64),
        Phi=jnp.array(config["Phi"], dtype=jnp.float64),
        MaxPulseSteps=int(config.get("MaxPulseSteps", config.get("MaximalLength"))),
        Timestep=jnp.array(config["Timestep"], dtype=jnp.float64),
        OffsetPoints=int(config["OffsetPoints"]),
        AmplitudePoints=int(config["AmplitudePoints"]),
        TestBatchSize=int(config["TestBatchSize"]),
        BatchSize=int(config["BatchSize"]),
        Alignment=str(config.get("Alignment", "center")),
        SymmetricRotationNorm=int(config.get("SymmetricRotationNorm", 0)),
        ReversibleBackprop=int(config.get("ReversibleBackprop", 0)),
    )
