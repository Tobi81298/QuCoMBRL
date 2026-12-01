import jax 
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial
from qucombrl.losses.one_spin_loss import make_loss 

def make_batched_train_loss(model, config, state):
    """Returns a mean batch loss function (vectorized across batch dimension)."""
    loss_fn = make_loss(model, config, state)

    @partial(jax.vmap, in_axes=(None, 0, None, None, None, None))
    def vectorized_loss(params, batch, key, training, alignment, epoch):
        return loss_fn(params, batch, key, training, alignment, epoch)

    def mean_loss(params, batch, key, training, alignment, epoch):
        return jnp.mean(vectorized_loss(params, batch, key, training, alignment, epoch))

    return mean_loss

def make_train_step(model, config, state, use_lbfgs=False):
    """Creates a training step function that processes a SINGLE BATCH."""
    mean_loss_fn = make_batched_train_loss(model, config, state)
    
    # We JIT compile the step for ONE batch.
    @partial(jax.jit, static_argnames=["alignment", "use_lbfgs"])
    def train_step(state, batch, alignment, use_lbfgs):
        """Compute gradients and update params for one batch."""
        rng, dropout_key = jax.random.split(state.rng)
        state = state.replace(rng=rng)

        def loss_fn_scalar(params):
            return mean_loss_fn(params, batch, dropout_key, True, alignment, state.epoch)

        def loss_fn(params):
            return loss_fn_scalar(params), None

        # Compute gradients
        loss_val, grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)

        # # Gradient clipping (skip for LBFGS — clipping distorts curvature estimates)
        # if not use_lbfgs:
        #     grads = jax.tree.map(lambda g: jnp.clip(g, -1.0, 1.0), grads)

        if use_lbfgs:
            # Calculate additional arguments for scale_by_zoom_linesearch optimizer
            value = loss_val[0]
            grad = grads
            value_fn = loss_fn_scalar  # must return scalar, not tuple
        else:
            # Set additional arguments to None when not using LBFGS
            value = None
            grad = None
            value_fn = None
        
        # Update optimizer state and parameters
        new_state = state.apply_gradients(
            grads=grads,
            value=value,
            grad=grad,
            value_fn=value_fn
        )
        
        return new_state, loss_val[0], grads
    
    return train_step
