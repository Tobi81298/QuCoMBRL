"""Defaults, key aliases and legacy rejection for the one-spin run config.

An init script should say what makes *this run* different and nothing else.
Everything with a sensible universal value lives in `DEFAULTS` here instead of
being copy-pasted into every script.

Naming convention
-----------------
Pulse geometry is measured in *Duration*; the optimizer is measured in *Steps*.
No key means two things:

    MaxPulseSteps         network output length AND simulation array length Nt
    MaxTrainingDuration   longest pulse duration ever sampled during training
    MinTrainingDuration   shortest duration sampled
    TrainingDurationGrid  spacing of the sampled durations

    MaxTrainingStepsInitial / ...FineTuning   optimizer steps
    AlphaRampSteps                           optimizer steps

`MaxTrainingDuration < MaxPulseSteps` is the extrapolation setup: train on 800
slices, ask for up to 900 at inference.

Physical units
--------------
`OffsetRangeHz` and `B1RangePercent` let a script state the robustness ranges in
Hz and percent; `apply_units` converts them into the simulator's internal
Rabi-multiples and fractions. See `UNIT_CONVERSIONS` below.

Aliases are BIDIRECTIONAL and ADDITIVE
--------------------------------------
`canonicalize` never renames a key -- it fills in the counterpart. Every stored
wandb run config uses the old names, and `extract_loss_config_2spin` plus the
notebook helpers in `qucombrl/utils/utils.py` read them directly. A destructive rename
would break `get_wandb_model` for every published run. Filling both directions
means old configs gain the new names, new configs gain the old ones, and nothing
that reads either spelling breaks.
"""

import math

# (old name, new name). Both spellings always end up present.
ALIASES = [
    ("MaximalLength", "MaxPulseSteps"),
    ("MaximalTime", "MaxTrainingDuration"),
    ("MinimalTime", "MinTrainingDuration"),
    ("TimestepData", "TrainingDurationGrid"),
    ("MaximumNumberEpochsInitialTraining", "MaxTrainingStepsInitial"),
    ("MaximumNumberEpochsFineTuning", "MaxTrainingStepsFineTuning"),
    ("OptimizerDecayStepsInitialTraining", "OptimizerDecayStepsInitial"),
]

# Omit these from an init script unless the run needs something else.
DEFAULTS = {
    # Gradient of the infidelity: 1 = analytic reversible backward pass (faster, same values up to rounding),
    # 0 = autodiff through the propagation scan (used for the published networks).
    "ReversibleBackprop": 1,
    # Duration sampling is uniform unless a ramp is explicitly requested.
    "LongShortRatioStart": 1.0,
    "LongShortRatioEnd": 1.0,
    "LongShortRatioSteps": 1,
    # Rotation angles normalize to [0, 1].
    "SymmetricRotationNorm": 0,
    "DropoutRate": 0.0,
    # Fixed EMA smoother on the network's phase output (FCEMAModel*).
    # ZeroPhase runs the filter forward then backward, which cancels the phase
    # response: a causal pass would delay the pulse by (1-alpha)/alpha = 4
    # timesteps (2 us at Timestep=0.5e-6) and slide it out of the window the
    # mask carved for it. The cost is 2 scans per smoother instead of 1.
    "EMAAverage": 0.2,
    "EMAZeroPhase": True,
    "EMAUnroll": 32,
    # "symm" / "anti": pulses mirrored in time by construction, None = free.
    # See qucombrl/models/pulse_symmetry.py.
    "NetworkSymmetry": None,
    "Alignment": "center",
    "WandbLogging": "online",
    "StartFromCheckpoint": False,
    # Evaluate/log and save intervals in optimizer steps (312 steps = one pass over 49,920 tasks at batch 128).
    "WandbLogginInterval": 312,
    "WandbSavingInterval": 1_560_000,
    # Fine-tuning alpha curriculum: J -> J**alpha (1.0 = off), ramp starts at MaxTrainingStepsInitial.
    "FineTuningAlpha": 1.0,
    "AlphaRampSteps": 0,
}

# Removed keys and the reason; `reject_legacy` raises on these.
REMOVED = {
    "SampleNumber": "there is no fixed sample pool any more -- every training "
                    "step draws a fresh random batch of BatchSize",
    "DataSplitRatio": "there is no train/test split any more -- the test batch is "
                      "drawn once from a fixed seed, sized by TestBatchSize",
    "ChangeTestSet": "the test batch is always fixed now, so it can never change",
    "GTol": "nothing ever read it (the logged 'g_tol' metric is the gradient "
            "inf-norm, unrelated)",
    "ChangeLossFineTuning": "it never did anything -- it set ChangeToFineTuningLoss, "
                            "which only the commented-out block in one_spin_loss "
                            "ever read. Use FineTuningAlpha instead",
    "ChangeToFineTuningLoss": "see ChangeLossFineTuning; use FineTuningAlpha",
    "AlphaCurriculumStart": "the curriculum is now anchored at the phase-1 -> "
                            "phase-2 boundary. Replace with FineTuningAlpha "
                            "(the final alpha, e.g. 0.2) and AlphaRampSteps "
                            "(the ramp length, e.g. 312)",
    "AlphaCurriculumEnd": "see AlphaCurriculumStart; use AlphaRampSteps",
}


def canonicalize(cfg):
    """Fill both spellings of every aliased key. Never renames, never overwrites."""
    out = dict(cfg)
    for old, new in ALIASES:
        if old in out and new not in out:
            out[new] = out[old]
        elif new in out and old not in out:
            out[old] = out[new]
    return out


# --------------------------------------------------------------------------
#  Physical units for the robustness ranges
# --------------------------------------------------------------------------
# The simulator wants the offset as a multiple of the Rabi frequency and the B1
# spread as a fraction, neither of which says anything to a reader. These let an
# init script state the physics instead; `apply_units` converts on the way in and
# leaves every internal consumer -- and every value logged to wandb as
# MinimumInputValues / MaximumInputValues -- exactly as it was.
#
# Both are HALF-widths: the simulator sweeps -X..+X (single_spin_rf line 34) and
# 1-X..1+X (line 35).
#
#   OffsetRangeHz  [0, 50_000] -> +-0 Hz .. +-50 kHz   == OffsetRange [0, 5]
#   B1RangePercent [0, 20]     -> +-0% .. +-20%        == FieldInhomegenity [0, 0.2]
#
# Careful when cross-reading the paper notebooks: they quote the TOTAL bandwidth
# (`Delta-delta = 20 * offset` kHz), so `OffsetRangeHz: [0, 50_000]` here is the
# panel labelled `Delta-delta = 100 kHz` there. Same physics, twice the number.
def _rabi_hz(cfg):
    """RabiFrequency (rad/s) as an ordinary frequency in Hz."""
    return float(cfg["RabiFrequency"]) / (2.0 * math.pi)


# Divide by the Rabi frequency in Hz rather than multiplying by 2*pi and
# dividing by rad/s: the former is exact for the values in use (50_000 Hz ->
# 5.0), the latter lands a ulp low (4.999999999999999) and would perturb the
# MinimumInputValues/MaximumInputValues logged to wandb in their last digit.
UNIT_CONVERSIONS = [
    # (user-facing key, internal key, to_internal, to_user)
    ("OffsetRangeHz", "OffsetRange",
     lambda v, c: v / _rabi_hz(c),
     lambda v, c: v * _rabi_hz(c)),
    ("B1RangePercent", "FieldInhomegenityRange",
     lambda v, c: v / 100.0,
     lambda v, c: v * 100.0),
]


def apply_units(cfg):
    """Convert Hz / percent inputs into the simulator's internal units.

    Unlike the plain aliases, the two spellings hold *different numbers*, so a
    config carrying both is a contradiction rather than a redundancy -- silently
    preferring one would be a factor-of-5000 error on the offset. That raises.
    """
    out = dict(cfg)
    for user_key, internal_key, to_internal, to_user in UNIT_CONVERSIONS:
        has_user, has_internal = user_key in out, internal_key in out

        if has_user and has_internal:
            raise ValueError(
                f"Config sets both '{user_key}' ({out[user_key]}) and "
                f"'{internal_key}' ({out[internal_key]}). These are the same "
                f"quantity in different units, not two settings -- keep only "
                f"'{user_key}'."
            )
        if has_user:
            if "RabiFrequency" not in out and user_key == "OffsetRangeHz":
                raise ValueError(
                    f"'{user_key}' needs 'RabiFrequency' to convert to the "
                    f"simulator's units, and the config does not set it."
                )
            out[internal_key] = [to_internal(float(v), out) for v in out[user_key]]
        elif has_internal and "RabiFrequency" in out:
            # Old-style config: back-fill the physical value for readability so
            # the wandb run page shows Hz / percent either way.
            out[user_key] = [to_user(float(v), out) for v in out[internal_key]]
    return out


def reject_legacy(cfg):
    """Raise on removed keys, with the rescale a config of this shape needs.

    An init script that still carries `SampleNumber` was written when an epoch
    meant a whole pass over a pool. An epoch is now a single batch, so its
    epoch-denominated numbers are too small by the old batches-per-epoch factor.
    Silently running 312x short looks like a training failure rather than a
    misconfiguration, so this fails loudly before any GPU time is spent.
    """
    present = [k for k in REMOVED if k in cfg]
    if not present:
        return

    lines = ["Config uses keys that no longer exist:"]
    for k in present:
        lines.append(f"  - {k}: {REMOVED[k]}")

    try:
        factor = int(cfg["SampleNumber"] * cfg["DataSplitRatio"] / cfg["BatchSize"])
    except (KeyError, TypeError, ZeroDivisionError):
        factor = None

    if factor and factor > 1:
        lines += [
            "",
            f"An epoch is now ONE batch. This config's old batches/epoch = "
            f"{cfg['SampleNumber']} * {cfg['DataSplitRatio']} / {cfg['BatchSize']}"
            f" = {factor}.",
            f"Multiply the step-denominated keys by {factor}:",
        ]
        for key, new_name in (
            ("MaximumNumberEpochsInitialTraining", "MaxTrainingStepsInitial"),
            ("MaximumNumberEpochsFineTuning", "MaxTrainingStepsFineTuning"),
            ("MaximumNumberEpochs", "MaxTrainingStepsInitial"),
            ("AlphaCurriculumStart", "AlphaCurriculumStart"),
            ("AlphaCurriculumEnd", "AlphaCurriculumEnd"),
            ("OptimizerDecayStepsInitialTraining", "OptimizerDecayStepsInitial"),
            ("OptimizerDecayStepsFineTuning", "OptimizerDecayStepsFineTuning"),
            ("OptimizerDecaySteps", "OptimizerDecayStepsInitial"),
        ):
            if key in cfg and isinstance(cfg[key], (int, float)):
                lines.append(f"    {key} {cfg[key]:g} -> {new_name} "
                             f"{int(cfg[key] * factor)}")

    lines += ["", "Then delete: " + ", ".join(present) + "."]
    raise ValueError("\n".join(lines))


def apply_defaults(cfg):
    """Reject removed keys, fill aliases, convert units, then fill defaults."""
    reject_legacy(cfg)
    out = apply_units(canonicalize(cfg))
    for key, value in DEFAULTS.items():
        out.setdefault(key, value)
    # Defaults may have introduced one half of an alias pair.
    return canonicalize(out)
