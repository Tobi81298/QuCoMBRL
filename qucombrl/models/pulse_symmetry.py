
import flax.linen as nn
import jax.numpy as jnp

SYMMETRIES = ("symm", "anti")


def mirror_pulse(half, symmetry, anti_center=0.0):
    """(..., n) first half -> (..., 2n) full pulse, mirrored about its centre."""
    tail = half[..., ::-1]
    if symmetry == "anti":
        tail = 2 * anti_center - tail
    elif symmetry != "symm":
        raise ValueError(f"NetworkSymmetry must be one of {SYMMETRIES} or None, got {symmetry!r}")
    return jnp.concatenate([half, tail], axis=-1)


class MirroredPulse(nn.Module):
    """Wraps a phase network emitting MaxPulseSteps // 2 steps; returns all MaxPulseSteps."""
    base: nn.Module
    symmetry: str
    anti_center: float = 0.0

    def __call__(self, x, training: bool):
        return mirror_pulse(self.base(x, training), self.symmetry, self.anti_center)


def validate_network_symmetry(config, durations):
    """Raise unless every training duration is exactly (anti)symmetric after mirroring.

    `durations`: every pulse duration the run trains and tests on, in timesteps.
    """
    symmetry = config.get("NetworkSymmetry")
    if symmetry is None:
        return
    if symmetry not in SYMMETRIES:
        raise ValueError(f"NetworkSymmetry must be one of {SYMMETRIES} or None, got {symmetry!r}")
    if config.get("Alignment", "center") != "center":
        raise ValueError(
            f"NetworkSymmetry needs Alignment 'center', got {config.get('Alignment')!r}: "
            "only centred pulses share the array's mirror axis.")
    max_len = int(config["MaxPulseSteps"])
    odd = [int(d) for d in durations if (max_len - int(d)) % 2]
    if max_len % 2 or odd:
        raise ValueError(
            f"NetworkSymmetry needs MaxPulseSteps ({max_len}) even and MaxPulseSteps - d "
            f"even for every duration d, or the pulse is off the mirror axis by half a "
            f"step. Offending durations: {odd[:5]}")
