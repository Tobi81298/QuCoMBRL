import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from typing import Callable, Any

import optax
    
def constant_factory(lr):
    return optax.constant_schedule(lr)

def exponential_factory(lr_max, lr_min, decay_rate, decay_steps):
    raw_schedule = optax.exponential_decay(
        init_value=lr_max,
        transition_steps=decay_steps,
        decay_rate=decay_rate,
        staircase=False
    )
    return lambda step: jnp.maximum(raw_schedule(step), lr_min)

def cosine_factory(lr_max, lr_min, total_steps):
    return optax.schedules.cosine_decay_schedule(
        init_value=lr_max,
        decay_steps=total_steps,
        alpha=lr_min / lr_max
    )

# Note: optax.cosine_restarts_schedule is not a standard function in recent Optax versions.
# The standard way to implement restarts is via optax.sgdr_schedule.
def sgdr_factory(lr_max, lr_min, first_cycle_steps, cycle_mult, total_steps):
    schedule_config = []
    cur_step = 0
    cycle_len = first_cycle_steps
    
    # Build cycles until total_steps is reached
    while cur_step < total_steps:
        schedule_config.append({
            "init_value": lr_max,   # Start of cycle
            "peak_value": lr_max,   # Max value (after warmup)
            "warmup_steps": 0,             # No warmup for standard restarts
            "decay_steps": int(cycle_len), # Duration of decay
            "end_value": lr_min     # Target at end of cycle
        })
        cur_step += cycle_len
        cycle_len *= cycle_mult
        
    # This returns the chained schedule directly
    return optax.sgdr_schedule(schedule_config)

def warmup_cosine_factory(lr_max, lr_min, warmup_steps, total_steps):
    return optax.warmup_cosine_decay_schedule(
        init_value=lr_min,
        peak_value=lr_max,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=lr_min
    )



def get_scheduler(name: str, LearningRateStart, LearningRateEnd, OptimizerDecayRate, total_steps) -> Callable:
    """
    Returns a factory function for an optax scheduler.
    
    Args:
        name (str): The name of the scheduling strategy.
        
    Returns:
        Callable: A function that takes scheduling parameters and returns the optax schedule.
    """
    if name == "constant":
        # LearningRateStart for the whole phase; End, DecayRate and DecaySteps are ignored.
        return constant_factory(lr=LearningRateStart)
    elif name == "exponential":
        return exponential_factory(lr_max=LearningRateStart, lr_min=LearningRateEnd, decay_rate=OptimizerDecayRate, decay_steps=total_steps)
    elif name == "cosine":
        return cosine_factory(lr_max=LearningRateStart, lr_min=LearningRateEnd, total_steps=total_steps)
    elif name == "sgdr":
        return sgdr_factory(lr_max=LearningRateStart, lr_min=LearningRateEnd, first_cycle_steps=OptimizerFirstCycleSteps, cycle_mult=OptimizerCycleMult, total_steps=total_steps)
    elif name == "warmup_cosine":
        return warmup_cosine_factory(lr_max=LearningRateStart, lr_min=LearningRateEnd, warmup_steps=LearningRateWarmUpSteps, total_steps=total_steps)
    else:
        raise ValueError(f"Scheduler '{name}' not found.")
