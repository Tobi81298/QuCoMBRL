import jax 
jax.config.update("jax_enable_x64", True)
import optax 

import optax

def get_optimizer(optimizer_name, lr, beta1=None, beta2=None, **kwargs):
    """
    Dynamically create an Optax optimizer.
    Includes beta1/beta2 if the optimizer supports them.
    """
    optimizer_name = optimizer_name.lower()


    # Define partials to avoid repetition
    if optimizer_name in ["adam", "adamw", "adamax", "adamaxw", "radam", "yogi", "amsgrad", "adan", "nadam", "nadamw", "novograd"]:
        # Optimizers that support b1/b2 (Adam-style)
        if beta1 is not None and beta2 is not None:
            opt = getattr(optax, optimizer_name)(learning_rate=lr, b1=beta1, b2=beta2, **kwargs)
        else:
            opt = getattr(optax, optimizer_name)(learning_rate=lr, **kwargs)

    elif optimizer_name in ["rmsprop", "lamb", "lars", "fromage", "lion"]:
        # These don't use b1/b2
        opt = getattr(optax, optimizer_name)(learning_rate=lr, **kwargs)

    elif optimizer_name == "polyak_sgd":
        opt = optax.polyak_sgd(max_learning_rate=lr, **kwargs)

    elif optimizer_name == "lbfgs":
        # opt = optax.lbfgs(**kwargs)  # lbfgs doesn’t use lr in optax
        opt = optax.lbfgs(memory_size=50, **kwargs)  # lbfgs doesn't use lr in optax

    else:
        # Fallback for other optimizers
        try:
            opt = getattr(optax, optimizer_name)(learning_rate=lr, **kwargs)
        except Exception as e:
            raise ValueError(f"Unsupported optimizer or bad arguments for {optimizer_name}: {e}")

    return opt
