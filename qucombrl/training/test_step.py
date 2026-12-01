import jax 
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial
from qucombrl.losses.one_spin_loss import make_loss


def make_batched_test_loss(model, config, state):
    """Return a vmap'd test loss function that knows about epoch."""

    test_loss = make_loss(model, config, state)

    # Vmap over the batch dimension
    @partial(jax.vmap, in_axes=(None, 0, None, None, None, None))
    def batched_test_loss(params, batch, dropout_key, training, alignment, epoch):
        return test_loss(params, batch, dropout_key, training, alignment, epoch)

    # Aggregate mean loss across batch
    def mean_batched_loss(params, batch, dropout_key, training, alignment, epoch):
        return jnp.mean(batched_test_loss(params, batch, dropout_key, training, alignment, epoch))

    return mean_batched_loss

def make_test_step(model, config, state):
    batched_test_loss = make_batched_test_loss(model, config, state)

    # This one returns per-sample losses, not the mean
    @partial(jax.jit, static_argnames=['alignment'])
    def batch_test_step_raw(state, batch, alignment):
        dropout_key = jax.random.PRNGKey(0)
        loss_fn = make_loss(model, config, state)
        vmapped = jax.vmap(lambda x: loss_fn(state.params, x, dropout_key, False, alignment, state.epoch))
        return vmapped(batch)

    @partial(jax.jit, static_argnames=['alignment'])
    def batch_test_step(state, batch, alignment):
        dropout_key = jax.random.PRNGKey(0)
        return batched_test_loss(state.params, batch, dropout_key, False, alignment, state.epoch)

    def test_step(state, test_data, alignment, return_raw=False):
        batch_size = config.TestBatchSize
        n = int(test_data.shape[0])
        all_infidelities = []

        for i in range(0, n, batch_size):
            batch = test_data[i : i + batch_size]
            batch_infidelities = batch_test_step_raw(state, batch, alignment)
            all_infidelities.append(batch_infidelities)

        all_infidelities = jnp.concatenate(all_infidelities)
        mean_loss = jnp.mean(all_infidelities)

        if return_raw:
            return mean_loss, all_infidelities
        return mean_loss

    return test_step