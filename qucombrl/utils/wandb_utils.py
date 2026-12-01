import os, sys, tempfile, jax, wandb

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import flax.linen as nn
import flax

# from qucombrl.models.simple_nn_model import SimpleControlNet
# from qucombrl.models.hybrid_fc_convnet import HybridFCConvNet
from qucombrl.training.activation_function import get_activation_fn
from qucombrl.utils.rewrite_config_keys import rewrite_config_keys
from qucombrl.models.model_list import get_model
from types import SimpleNamespace


def get_wandb_config(run_path):
    """
    Fetches the configuration of a specific Weights & Biases run.

    Args:
        run_path (str): The path to the run in the format "entity/project/run_id".

    Returns:
        dict: The configuration parameters of the run.
    """
    # Log in if not already
    wandb.login()

    # Get the run using the API
    api = wandb.Api()
    run = api.run(run_path)

    # Return the config as a dictionary
    return run.config


_API = None


def _get_api():
    """Reuse one wandb.Api() client. Constructing it costs a ~2.5 s viewer query,
    so a fresh one per model load doubles that for no reason."""
    global _API
    if _API is None:
        _API = wandb.Api()
    return _API


# Example usage
# Local model store: models/<run_id>_v<version>/{model_params.msgpack, config.json}. If a model is there it is
# loaded without any wandb access (GPU nodes have no internet; public users have no access to the wandb project).
# Fill it with save_local_model(...) on a machine with wandb access. Override the location with QUCOMBRL_MODEL_DIR.
MODEL_DIR = os.environ.get("QUCOMBRL_MODEL_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models"))


def _local_model_dir(run_path, artifact_name):
    run_id = run_path.rstrip("/").split("/")[-1]
    version = artifact_name.split(":")[-1]            # "v137"
    return os.path.join(MODEL_DIR, f"{run_id}_{version}")


def save_local_model(run_path, artifact_name):
    """Download weights + run config from wandb into the local model store (needs wandb access)."""
    import json, shutil
    api = _get_api()
    artifact = api.artifact(artifact_name, type="model")
    artifact_dir = artifact.download()
    config = dict(api.run(run_path).config)
    out = _local_model_dir(run_path, artifact_name)
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(artifact_dir, "model_params.msgpack"), os.path.join(out, "model_params.msgpack"))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=1, default=float)
    return out


def get_wandb_model(run_path, artifact_name, device_put=True):
    """(model, {"params": ...}, config) of a trained network. Uses the local model store if the model is there,
    otherwise wandb (run_path = entity/project/run_id, artifact_name = entity/project/final_model_params:vN)."""
    import json
    local = _local_model_dir(run_path, artifact_name)
    if os.path.exists(os.path.join(local, "model_params.msgpack")):
        with open(os.path.join(local, "config.json")) as fh:
            config = json.load(fh)
        param_file = os.path.join(local, "model_params.msgpack")
    else:
        # API client (no run started!)
        api = _get_api()
        artifact = api.artifact(artifact_name, type="model")
        artifact_dir = artifact.download()
        # Fetch config from the original run
        config = dict(api.run(run_path).config)
        param_file = f"{artifact_dir}/model_params.msgpack"

    config = rewrite_config_keys(config)

    wdb_config = SimpleNamespace(**config)

    # config = get_wandb_config(run_path)
    model = get_model(wdb_config.ModelArchitecture, wdb_config)

    # Load the serialized bytes
    with open(param_file, "rb") as f:
        param_bytes = f.read()

    # 6. Initialize model variables.
    #    from_bytes only needs the *structure* (tree layout + shapes) of the
    #    params, and every value init produces is immediately overwritten by the
    #    checkpoint. So run init abstractly: eval_shape traces it without
    #    executing or compiling anything -- no RNG draw for the ~19 M weights and,
    #    more importantly, no XLA compile of the 4 unrolled 900-step EMA scans.
    #    A batch of 1 is enough; BatchSize only widened the discarded work.
    dummy_input = jnp.ones((1, len(config["MinimumInputValues"])))
    variables = jax.eval_shape(
        lambda: model.init(jax.random.PRNGKey(0), dummy_input, False)
    )

    # 7. Deserialize the parameters correctly into the model structure
    restored_params = flax.serialization.from_bytes(variables['params'], param_bytes)

    # from_bytes hands back host numpy arrays. Left as-is, every model.apply()
    # re-uploads them to the GPU; commit them to the device once instead.
    if device_put:
        restored_params = jax.device_put(restored_params)

    # wrap under "params"
    variables = {"params": restored_params}

    return model, variables, config




def log_params_to_wandb(params, filename="model_params.msgpack"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".msgpack") as f:
        f.write(flax.serialization.to_bytes(params))
        f.flush()
        artifact = wandb.Artifact(name="final_model_params", type="model")
        artifact.add_file(f.name, name=filename)
        wandb.log_artifact(artifact)
                    