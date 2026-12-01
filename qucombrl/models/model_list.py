from .fc_ema_model import FCEMAModel_2
from .pulse_symmetry import MirroredPulse
from qucombrl.training.activation_function import get_activation_fn

# Dictionary mapping config keys to model classes
MODEL_REGISTRY = {
    "FCEMAModel_2": FCEMAModel_2,
}


def _cfg_get(config, key, default):
    """Read an optional key off a wandb.config or a SimpleNamespace.

    wandb.config raises KeyError, not AttributeError, on a missing attribute,
    so a plain getattr default would never fire on a live run config.
    """
    try:
        return getattr(config, key)
    except (AttributeError, KeyError):
        return default


def get_model(model_name: str, config: dict):
    """Return the model class based on its name."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model name '{model_name}'. "
            f"Available models: {list(MODEL_REGISTRY.keys())}"
        )

    model = MODEL_REGISTRY[model_name](
        hidden_layers=config.HiddenLayers,
        dropout_rate=config.DropoutRate,
        max_len=config.MaximalLengthNetwork,
        activation_fn=get_activation_fn(config.ActivationFunction),
        ema_alpha=config.EMAAverage,
        ema_zero_phase=config.EMAZeroPhase,
        ema_unroll=config.EMAUnroll,
    )

    symmetry = _cfg_get(config, "NetworkSymmetry", None)
    if symmetry is not None:
        if 2 * int(config.MaximalLengthNetwork) != int(config.MaxPulseSteps):
            raise ValueError(
                f"NetworkSymmetry needs MaximalLengthNetwork ({config.MaximalLengthNetwork}) "
                f"= MaxPulseSteps / 2 ({config.MaxPulseSteps} / 2).")
        model = MirroredPulse(base=model, symmetry=symmetry, anti_center=float(config.Phi))

    return model
