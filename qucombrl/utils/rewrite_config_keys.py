from qucombrl.utils.config_defaults import canonicalize


def rewrite_config_keys(cfg: dict) -> dict:
    """
    Rewrite known configuration keys according to a mapping.
    Keeps values unchanged.

    Finishes by filling both spellings of every renamed key (see
    `config_defaults.ALIASES`), so a stored wandb run config -- which uses the
    old names -- gains the new ones and vice versa. This is additive on purpose:
    `extract_loss_config_2spin` and the notebook helpers in `qucombrl/utils/utils.py`
    read the old names directly, so a destructive rename would break
    `get_wandb_model` for every published run.
    """

    key_map = {
        "gtol": "GTol",
        "seed": "Seed",
        "theta": "Theta",
        "timestep": "Timestep",
        "alignment": "Alignment",
        "batch_size": "BatchSize",
        "optimizer": "Optimizer",
        "dropout_rate": "DropoutRate",
        "max_time": "MaximalTime",
        "min_time": "MinimalTime",
        "offset_range": "OffsetRange",
        "weight_decay": "WeightDecay",
        "hidden_layers": "HiddenLayers",
        "offset_points": "OffsetPoints",
        "n_samples": "SampleNumber",
        "change_test_set": "ChangeTestSet",
        "max_len": "MaximalLength",
        "rabi_freq": "RabiFrequency",
        "test_batch_size": "TestBatchSize",
        "split_ratio": "DataSplitRatio",
        "amplitude_points": "AmplitudePoints",
        "learning_rate_start": "LearningRateStart",
        "learning_rate_end": "LearningRateEnd",
        "prob_ratio_start": "LongShortRatioStart",
        "prob_ratio_end": "LongShortRatioEnd",
        "prob_ratio_steps": "LongShortRatioSteps",
        "activation_fn": "ActivationFunction",
        "max_vals": "MaximumInputValues",
        "min_vals": "MinimumInputValues",
        "opt_decay_rate": "OptimizerDecayRate",
        "opt_decay_steps": "OptimizerDecaySteps",
        "max_num_epochs": "MaximumNumberEpochs",
        "wdb_logging_interval": "WandbLogginInterval",
        "wdb_saving_interval": "WandbSavingInterval",
        "max_len_network": "MaximalLengthNetwork",
        "b_amplitude": "FieldInhomegenityRange",
        "beta_vals": "BetaValues",
        "symm": "NetworkSymmetry",
        "time_step_network": "TimestepData",
        "wdb_project": "WandbProject",
        "wandb_logging": "WandbLogging",
    }

    new_cfg = {}
    for key, value in cfg.items():
        # make key lowercase for consistent lookup
        key_lower = key.lower()
        new_key = key_map.get(key_lower, key)  # fallback: keep as-is
        new_cfg[new_key] = value

    return canonicalize(new_cfg)