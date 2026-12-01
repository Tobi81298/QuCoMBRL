from flax import linen as nn
import jax 
jax.config.update("jax_enable_x64", True)

def get_activation_fn(name):
    """
    Returns the specified activation function from flax.linen.

    Args:
        name (str): The name of the activation function.

    Returns:
        Callable: The requested activation function.
    """

    activation_dict = {
        "relu": nn.relu,
        "swish": nn.swish,              # aka SiLU
        "silu": nn.silu,                # alias of swish
        "gelu": nn.gelu,
        "sigmoid": nn.sigmoid,
        "tanh": nn.tanh,
        "softplus": nn.softplus,
        "log_sigmoid": nn.log_sigmoid,
        "elu": nn.elu,
        "selu": nn.selu,
        "leaky_relu": nn.leaky_relu,
        "hard_sigmoid": nn.hard_sigmoid,
        "hard_swish": nn.hard_swish,
        "hard_tanh": nn.hard_tanh,
    }

    if name in activation_dict:
        return activation_dict[name]
    else:
        raise ValueError(f"Activation function '{name}' not found in flax.linen.")