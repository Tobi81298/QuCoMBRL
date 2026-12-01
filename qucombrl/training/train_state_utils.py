import os
import jax
jax.config.update("jax_enable_x64", True)
import optax
from flax.training import train_state, checkpoints


class TrainState(train_state.TrainState):
    rng: jax.Array  # master RNG key
    epoch: jax.Array
    value: jax.Array = None
    grad: jax.Array = None
    value_fn: callable = None

    def apply_gradients(self, *, grads, value=None, grad=None, value_fn=None, **kwargs):
        if value_fn is not None:
            # LBFGS path: optimizer needs value/grad/value_fn for line search
            updates, new_opt_state = self.tx.update(
                grads, self.opt_state, self.params,
                value=value, grad=grad, value_fn=value_fn,
            )
        else:
            updates, new_opt_state = self.tx.update(grads, self.opt_state, self.params)
        new_params = optax.apply_updates(self.params, updates)
        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )
    
def save_train_state(state, save_dir, step):
    """Save full TrainState (params + optimizer + RNG)"""
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = checkpoints.save_checkpoint(
        ckpt_dir=save_dir,
        target=state,
        step=step,
        prefix="checkpoint_",
        keep=4,
        overwrite=False,
        
    )
    print(f"Checkpoint saved at {ckpt_path}")
    return ckpt_path



def restore_train_state(save_dir, state):
    """Restore TrainState from checkpoint if available"""
    restored_state = checkpoints.restore_checkpoint(
        ckpt_dir=save_dir,
        target=state   # initialized state with the same structure
    )
    epoch = int(restored_state.epoch)
    print(f"Resumed from checkpoint at step {epoch}")
    return restored_state, epoch
