# --- Set up environment ---
import os, sys

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.9"   # JAX reserviert nur 85% des GPU-RAMs

import time

import jax
jax.config.update("jax_enable_x64", True)

# --- JAX & numerical computing ---
import jax.numpy as jnp
import jax.random
import jax.scipy.linalg as linalg
from   jax import lax, grad, jit, vmap
from   jax.tree_util import tree_flatten
from   jax.flatten_util import ravel_pytree


# --- Flax / model definition ---
import flax
import flax.linen as nn
from flax import nnx, struct

# --- Optax / optimization ---
import optax
from optax import chain, clip_by_global_norm, linear_schedule, cosine_decay_schedule

# --- External libraries ---
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
import wandb, tempfile, datetime, time, argparse

# --- Local imports ---
from qucombrl.models.model_list import get_model
from qucombrl.models.pulse_symmetry import validate_network_symmetry
from qucombrl.training.activation_function import get_activation_fn
from qucombrl.tasks.sample_single_spin_rotations import (sample_tasks, denormalize_task,
                                                    duration_grid)
from qucombrl.utils.config_defaults import apply_defaults
from qucombrl.utils.run_summary import print_run_summary, eval_header, eval_row
from qucombrl.training.alpha_curriculum import alpha_at
from qucombrl.training.optimizers import get_optimizer
from qucombrl.training.optimizer_schedulers import get_scheduler
from qucombrl.training.test_step import make_test_step
from qucombrl.training.train_step import make_train_step
from qucombrl.utils.extract_loss_config import extract_loss_config
from qucombrl.training.train_state_utils import save_train_state, restore_train_state, TrainState
from qucombrl.utils.wandb_utils import log_params_to_wandb, get_wandb_model



def start(config):

    devices = jax.devices()

    parser = argparse.ArgumentParser()
    parser.add_argument("--time_limit", type=float, default=7*24, help="max wall time in seconds")
    args = parser.parse_args()

    # SLURM job requested time in seconds
    slurm_time_seconds = args.time_limit * 3600

    # Compute cutoff time (current time + job duration - grace period)
    cutoff_time = time.time() + slurm_time_seconds - 5 * 60

    start_time = time.time()

    # Reject removed keys, fill aliases and defaults.
    config = apply_defaults(config)




    wandb_kwargs = {"project": config["WandbProject"], "config": config, "mode": config["WandbLogging"], "resume": False}

    # only include name if it exists and is not empty
    if "RunName" in config and config["RunName"]:
        wandb_kwargs["name"] = config["RunName"]

    wandb.init(**wandb_kwargs)
    wdb_config = wandb.config

    if wdb_config["TrainingDurationGrid"] % 2 != 0:
        raise ValueError("TrainingDurationGrid must be divisible by two due to symm arguments!")
    if wdb_config.MaxTrainingDuration > wdb_config.MaxPulseSteps:
        raise ValueError(
            f"MaxTrainingDuration ({wdb_config.MaxTrainingDuration}) exceeds "
            f"MaxPulseSteps ({wdb_config.MaxPulseSteps}): the network cannot emit "
            f"a pulse longer than its own output."
        )

    # With NetworkSymmetry the network emits half the pulse and the model mirrors
    # it back to MaxPulseSteps (qucombrl/models/pulse_symmetry.py).
    validate_network_symmetry(config, duration_grid(config))
    if wdb_config.NetworkSymmetry == None:
        max_len_network = wdb_config.MaxPulseSteps
    elif wdb_config.NetworkSymmetry in ("anti", "symm"):
        max_len_network = wdb_config.MaxPulseSteps // 2

    # Fixed test batch, drawn once from a fixed seed. Uniform over durations so
    # the metric is not shaped by the LongShortRatio ramp, and identical at every
    # evaluation so loss curves are comparable within and across runs.
    test_config = dict(config)
    test_config["LongShortRatio"] = 1.0
    test_data, min_vals, max_vals = sample_tasks(
        test_config, key=jax.random.key(seed=42), n=int(config["TestBatchSize"])
    )

    wandb.config.update({"MinimumInputValues": min_vals.tolist(), "MaximumInputValues": max_vals.tolist(), "MaximalLengthNetwork": max_len_network})

    model = get_model(model_name=wdb_config.ModelArchitecture, config=wdb_config)                  


    root_key = jax.random.PRNGKey(wdb_config.Seed)
    root_key, params_key, dropout_key = jax.random.split(root_key, 3)
    np.random.seed(wdb_config.Seed)

    # Dummy input: 4 task inputs.
    dummy_input = jnp.ones((wdb_config.BatchSize, 4))

    variables = model.init({"params": params_key, "dropout": dropout_key}, dummy_input, training=True)
    params = variables['params']
    params = jax.device_put(params, devices[0])  # Put params on the first available device (GPU)
    

    print_run_summary(dict(wdb_config), model, params, cutoff_time=cutoff_time)

    # numpy array: read with float() every step without a GPU sync
    prob_ratio_values = np.logspace(np.log10(float(wdb_config.LongShortRatioStart)),
                                    np.log10(float(wdb_config.LongShortRatioEnd)),
                                    int(wdb_config.LongShortRatioSteps))

    # Jitted task sampler, retraced only when LongShortRatio or the batch size changes
    _sampler = {"ratio": None, "n": None, "fn": None}

    def sample_batch(cfg, key, n):
        if _sampler["ratio"] != cfg["LongShortRatio"] or _sampler["n"] != n:
            frozen = dict(cfg)
            _sampler["fn"] = jax.jit(lambda k: sample_tasks(frozen, k, n))
            _sampler["ratio"] = cfg["LongShortRatio"]
            _sampler["n"] = n
        return _sampler["fn"](key)

    epoch_start = 1 # if we start new training
    grad_inf_norm=1.0
    
    timed_out = False  # track if we hit the SLURM cutoff
    if wdb_config.StartFromCheckpoint == True:
            model, variables, _ = get_wandb_model(wdb_config.RunPath, wdb_config.ArtifactName)
            params = variables['params']
            print(f"Resumed from checkpoint at artifact {wdb_config.ArtifactName.split(':v')[-1]}")
    # =========================================================================
    #  PHASE 1: INITIAL TRAINING
    # =========================================================================
    print("\n--- PHASE 1: INITIAL TRAINING " + "-"*49)
 
    # Optimizer steps between decay applications, read directly -- one training
    # step is one batch, so there is no batches-per-epoch factor any more.
    decay_steps_total = getattr(wdb_config, 'OptimizerDecayStepsInitial', getattr(wdb_config, 'OptimizerDecaySteps', 6240))
    schedule = get_scheduler(name=wdb_config.OptimizerScheduler, LearningRateStart=getattr(wdb_config, 'LearningRateStartInitialTraining', getattr(wdb_config, 'LearningRateStart', 0.0002)), LearningRateEnd=getattr(wdb_config, 'LearningRateEndInitialTraining', getattr(wdb_config, 'LearningRateEnd', 0.0002)), OptimizerDecayRate=getattr(wdb_config, 'OptimizerDecayRateInitialTraining', getattr(wdb_config, 'OptimizerDecayRate', 0.95)), total_steps=decay_steps_total)
 
    opt = get_optimizer(
        optimizer_name=wdb_config.Optimizer, 
        lr=schedule, 
        beta1=getattr(wdb_config, "Beta1", None), 
        beta2=getattr(wdb_config, "Beta2", None),
        weight_decay=getattr(wdb_config, "WeightDecay", 0.0)
    )
    
    state = TrainState.create(apply_fn=model.apply, params=params, tx=opt, rng=root_key, epoch=jnp.int32(0))
    opt_state = opt.init(state.params)

    loss_config = extract_loss_config(wdb_config)
    train_step = make_train_step(model, loss_config, state)
    test_step = make_test_step(model, loss_config, state)
 
    start_time = time.time()
    test_loss = test_step(state, test_data, alignment=wdb_config.Alignment)
    print(f"test loss before training: {float(test_loss):.6f}")
    print(eval_header())
 
    global_epoch = 0  # continuous optimizer-step counter for prob_ratio and logging
    log_interval = int(wdb_config.WandbLogginInterval)

    # train_loss: mean over all batches since the last log point
    loss_accum, loss_count = 0.0, 0

    # One training step = one freshly sampled random batch. `epoch` counts
    # optimizer steps; evaluation and logging happen every WandbLogginInterval.
    _max_steps_initial = getattr(wdb_config, 'MaxTrainingStepsInitial', getattr(wdb_config, 'MaximumNumberEpochs', 10000))
    for epoch in range(epoch_start, _max_steps_initial + 1):
        if _max_steps_initial == 0:
            print("MaxTrainingStepsInitial is set to 0, skipping initial training loop.")
            break  # skip training loop if max steps is set to 0

        global_epoch += 1
        state_rng, data_key = jax.random.split(state.rng)
        state = state.replace(rng=state_rng)
        state = state.replace(epoch=jnp.int32(epoch))

        config["LongShortRatio"] = float(prob_ratio_values[global_epoch]) if global_epoch < len(prob_ratio_values) else float(prob_ratio_values[-1])

        train_time = time.time()

        # --- One fresh random batch ---
        batch_data, _, _ = sample_batch(config, data_key, int(wdb_config.BatchSize))
        state, mean_loss, grads = train_step(state, batch_data, alignment=wdb_config.Alignment,
                                             use_lbfgs=False)
        loss_accum = loss_accum + mean_loss
        loss_count += 1

        is_log_step = (epoch % log_interval == 0)
        if not is_log_step:
            if time.time() >= cutoff_time:
                print("Reached time limit during initial training, saving checkpoint...")
                timed_out = True
                break
            continue

        mean_loss = loss_accum / loss_count      # mean over the logging interval
        loss_accum, loss_count = 0.0, 0

        # wandb x-axis in logged points; optimizer_step is logged separately
        log_step = epoch // log_interval - 1

        # Evaluation on the fixed test batch: one call gives both the test loss
        # and the per-sample infidelities behind the val_pct_* metrics.
        test_loss, val_infidelities = test_step(state, test_data, alignment=wdb_config.Alignment, return_raw=True)

        current_alpha = float(alpha_at(epoch, loss_config.AlphaRampStart,
                                       loss_config.AlphaRampSteps,
                                       loss_config.FineTuningAlpha))

        flat_array, _ = ravel_pytree(grads)
        grad_inf_norm = jnp.max(jnp.abs(flat_array))

        wandb.log({
                "train_loss": mean_loss,
                "test_loss": test_loss,
                "g_tol": grad_inf_norm,
                "alpha": current_alpha,
                # val_pct from the fixed test batch (TestBatchSize samples)
                "val_pct_below_1e-2": float((val_infidelities < 1e-2).mean()) * 100,
                "val_pct_below_1e-3": float((val_infidelities < 1e-3).mean()) * 100,
                "val_pct_below_1e-4": float((val_infidelities < 1e-4).mean()) * 100,
                "val_pct_below_1e-5": float((val_infidelities < 1e-5).mean()) * 100,
                "val_pct_below_1e-6": float((val_infidelities < 1e-6).mean()) * 100,
                "optimizer_step": epoch,
            }, step=log_step)

        # 1. Check if the interval exists and is not None
        # 2. Only if it exists, check the math for the interval
        if (getattr(wdb_config, 'WandbSavingInterval', None) is not None and 
            epoch > 0 and 
            epoch % wdb_config.WandbSavingInterval == 0 and 
            epoch != epoch_start):
            
            log_params_to_wandb(state.params)
 

        print(eval_row(epoch, mean_loss, test_loss, schedule(state.step),
                       current_alpha, val_infidelities, time.time() - train_time))

        if time.time() >= cutoff_time:
            print("Reached time limit during initial training, saving checkpoint...")
            timed_out = True
            break

    print(f"initial training done, test loss "
          f"{float(test_step(state, test_data, alignment=wdb_config.Alignment)):.6f}")
    if _max_steps_initial != 0:
        log_params_to_wandb(state.params)

 
    # =========================================================================
    #  PHASE 2: FINE TUNING (optimizer reset, keep params)
    # =========================================================================
    if not timed_out:
        print("\n--- PHASE 2: FINE TUNING " + "-"*54)
 
        if hasattr(wdb_config, 'OptimizerFineTuning'):
            wandb.config.update({"OptimizerFineTuning": wdb_config.OptimizerFineTuning}, allow_val_change=True)
        else:
            wandb.config.update({"OptimizerFineTuning": wdb_config.Optimizer}, allow_val_change=True)

        if hasattr(wdb_config, 'BatchSizeFineTuning'):
            wandb.config.update({"BatchSizeFineTuning": wdb_config.BatchSizeFineTuning}, allow_val_change=True)
        else:
            wandb.config.update({"BatchSizeFineTuning": wdb_config.BatchSize}, allow_val_change=True)


        # Rebuild scheduler & optimizer (RESET)
        decay_steps_total = getattr(wdb_config, 'OptimizerDecayStepsFineTuning', getattr(wdb_config, 'OptimizerDecaySteps', 6240))
        schedule = get_scheduler(name=wdb_config.OptimizerScheduler, LearningRateStart=getattr(wdb_config, 'LearningRateStartFineTuning', 5e-6), LearningRateEnd=getattr(wdb_config, 'LearningRateEndFineTuning', 5e-6), OptimizerDecayRate=getattr(wdb_config, 'OptimizerDecayRateFineTuning', getattr(wdb_config, 'OptimizerDecayRate', 0.95)), total_steps=decay_steps_total)
 
        opt = get_optimizer(
            optimizer_name=wdb_config.OptimizerFineTuning,
            lr=schedule,
            beta1=getattr(wdb_config, "Beta1", None),
            beta2=getattr(wdb_config, "Beta2", None),
            **({"weight_decay": wdb_config.WeightDecay} if hasattr(wdb_config, "WeightDecay") else {})
        )
 
        # Create fresh TrainState: keeps params from phase 1, resets optimizer + step counter
        state = TrainState.create(
            apply_fn=model.apply,
            params=state.params,   # <-- carry over trained params
            tx=opt,                # <-- fresh optimizer
            rng=state.rng,
            epoch=jnp.int32(0),
        )
        # opt_state = opt.init(state.params)
        # Rebuild loss config & JIT-compiled steps (picks up new ChangeLogToLossLog)

        loss_config = extract_loss_config(wdb_config)

        use_lbfgs = False
        if wdb_config.OptimizerFineTuning == "lbfgs":
            use_lbfgs = True

        train_step = make_train_step(model, loss_config, state, use_lbfgs=use_lbfgs)
        test_step = make_test_step(model, loss_config, state)
 
        test_loss = test_step(state, test_data, alignment=wdb_config.Alignment)

         

        print(f"test loss before fine tuning: {float(test_loss):.6f}")
        print(eval_header())

        # phase 1 may have ended mid-interval; don't carry its batches into the
        # first fine-tuning average
        loss_accum, loss_count = 0.0, 0

        for epoch in range(1, wdb_config.MaxTrainingStepsFineTuning + 1):
            global_epoch += 1
            state_rng, data_key = jax.random.split(state.rng)
            state = state.replace(rng=state_rng)
            state = state.replace(epoch=jnp.int32(global_epoch))

            config["LongShortRatio"] = float(prob_ratio_values[global_epoch]) if global_epoch < len(prob_ratio_values) else float(prob_ratio_values[-1])

            train_time = time.time()

            # --- One fresh random batch ---
            batch_data, _, _ = sample_batch(config, data_key, int(wdb_config.BatchSizeFineTuning))
            state, mean_loss, grads = train_step(state, batch_data, alignment=wdb_config.Alignment,
                                                 use_lbfgs=use_lbfgs)
            loss_accum = loss_accum + mean_loss
            loss_count += 1

            if (epoch % log_interval != 0) and epoch != 1:
                if time.time() >= cutoff_time:
                    print("Reached time limit during fine tuning, saving checkpoint...")
                    break
                continue

            mean_loss = loss_accum / loss_count      # mean over the logging interval
            loss_accum, loss_count = 0.0, 0
            log_step = global_epoch // log_interval - 1   # see the phase-1 note

            test_loss, val_infidelities = test_step(state, test_data, alignment=wdb_config.Alignment, return_raw=True)

            current_alpha = float(alpha_at(global_epoch, loss_config.AlphaRampStart,
                                           loss_config.AlphaRampSteps,
                                           loss_config.FineTuningAlpha))

            flat_array, _ = ravel_pytree(grads)
            grad_inf_norm = jnp.max(jnp.abs(flat_array))

            # wandb.log({"train_loss": mean_loss, "test_loss": test_loss, "g_tol": grad_inf_norm})
            wandb.log({
                "train_loss": mean_loss,
                "test_loss": test_loss,
                "g_tol": grad_inf_norm,
                "alpha": current_alpha,
                # --- NEW: val_pct from fixed 1000-sample validation set ---
                "val_pct_below_1e-2": float((val_infidelities < 1e-2).mean()) * 100,
                "val_pct_below_1e-3": float((val_infidelities < 1e-3).mean()) * 100,
                "val_pct_below_1e-4": float((val_infidelities < 1e-4).mean()) * 100,
                "val_pct_below_1e-5": float((val_infidelities < 1e-5).mean()) * 100,
                "val_pct_below_1e-6": float((val_infidelities < 1e-6).mean()) * 100,
                "optimizer_step": global_epoch,
            }, step=log_step)

            if (getattr(wdb_config, 'WandbSavingInterval', None) is not None and
                epoch > 0 and
                epoch % wdb_config.WandbSavingInterval == 0 and
                epoch != epoch_start):

                log_params_to_wandb(state.params)

            print(eval_row(global_epoch, mean_loss, test_loss, schedule(state.step),
                           current_alpha, val_infidelities, time.time() - train_time))

            if time.time() >= cutoff_time:
                print("Reached time limit during fine tuning, saving checkpoint...")
                break
    
    print(f"\nfinal test loss {float(test_step(state, test_data, alignment=wdb_config.Alignment)):.6f}")

    print(f"training completed in {time.time() - start_time:.1f} s")
    log_params_to_wandb(state.params)

    wandb.finish()