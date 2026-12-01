import os, sys

import jax
jax.config.update("jax_enable_x64", True)


import jax.numpy as jnp
from flax import struct
from functools import partial

from qucombrl.utils.utils import normalize_value 
from qucombrl.utils.utils import centered_mask, right_mask, left_mask
from functools import partial



mask_fns = {
    "center": centered_mask,
    "right": right_mask,
    "left": left_mask,
}

# --- Constants and grids ---
def prepare_constants(config):
    """
    Extracts all static configuration values and precomputes grids 
    to avoid overhead during the JIT execution.
    """
    # Physics constants
    Rabi = config["RabiFrequency"]
    Theta = config["Theta"]
    Phi = config["Phi"]
    Nt = config["MaximalLength"]
    T = Nt * config["Timestep"]
    dt = T / Nt

    # Grid sizes
    NOff = config["OffsetPoints"]
    NAmp = config["AmplitudePoints"]
    Dim = NOff * NAmp

    # Unit grids on [-1, 1], scaled per task
    off_grid_unit = jnp.linspace(-1.0, 1.0, NOff)
    amp_grid_unit = jnp.linspace(-1.0, 1.0, NAmp)

    # Pre-broadcast grids to shape (Dim, 1)
    OffTab_unit = jnp.repeat(off_grid_unit, NAmp).reshape(-1, 1)
    AmpTab_unit = jnp.tile(amp_grid_unit, NOff).reshape(-1, 1)

    # Target Gate Constants (Scalar)
    sin_theta = jnp.sin(Theta)
    nx = sin_theta * jnp.cos(Phi)
    ny = sin_theta * jnp.sin(Phi)
    nz = jnp.cos(Theta)

    # Denormalization vectors
    min_vals = jnp.array(config["MinimumInputValues"], dtype=jnp.float64)
    max_vals = jnp.array(config["MaximumInputValues"], dtype=jnp.float64)
    scale_vals = max_vals - min_vals

    return {
        "Rabi": Rabi,
        "dt": dt,
        "OffTab_unit": OffTab_unit,
        "AmpTab_unit": AmpTab_unit,
        "Dim": Dim,
        "nx": nx, "ny": ny, "nz": nz,
        "min_vals": min_vals,
        "scale_vals": scale_vals,
        "alignment": config["Alignment"],
        "max_len": Nt,
    }


# --- Infidelity ---
def fast_infidelity(phase, idx_tocut, offset_max, ampdev_max, rot_angle, c):
    """
    Infidelity of one pulse on the robustness grid, using the precomputed constants 'c'.
    """
    # 1. Reconstruct Grids from Unit Grids (Vectorized)
    # Scale: OffTab = unit * OffsetMax * Rabi
    # Scale: AmpTab = (1 + unit * AmpDevMax) * Rabi
    rabi_offset_scale = c["Rabi"] * offset_max
    rabi_amp_scale = c["Rabi"]
    
    OffTab = c["OffTab_unit"] * rabi_offset_scale
    AmpTab = (1.0 + c["AmpTab_unit"] * ampdev_max) * rabi_amp_scale
    
    # 2. Target Gate Setup (Scalar)
    half_a = rot_angle * 0.5
    cos_a = jnp.cos(half_a)
    sin_a = jnp.sin(half_a)
    
    nx, ny, nz = c["nx"], c["ny"], c["nz"]

    AT = cos_a - 1j * sin_a * nz
    BT = -1j * sin_a * (nx + 1j * ny)

    # 3. Physics Precomputation
    omega_sq = jnp.square(OffTab) + jnp.square(AmpTab)
    omega = jnp.sqrt(omega_sq)
    
    arg = omega * (c["dt"] * 0.5)
    
    # Sinc approximation (Vectorized)
    sinc_term = jnp.where(arg == 0, 1.0, jnp.sin(arg) / arg)
    
    # Alpha / Beta calculation
    factor = -1j * (c["dt"] * 0.5) * sinc_term
    alpha = (jnp.cos(arg) + factor * OffTab).ravel()
    betaSb = (factor * AmpTab).ravel()

    # 4. Inputs & Masking
    L = c["max_len"]
    
    # Alignment shift
    shift = 0
    if c["alignment"] == "center":
        shift = -(L - idx_tocut) // 2
    elif c["alignment"] == "right":
        shift = -(L - idx_tocut)
    
    # Roll and Mask
    expphi = jnp.exp(1j * jnp.roll(phase, shift))
    step_indices = jnp.arange(L)
    active_mask = (step_indices < idx_tocut).astype(jnp.float64)

    # 5. Propagation
    A0 = jnp.ones((c["Dim"],), dtype=jnp.complex128)
    B0 = jnp.zeros((c["Dim"],), dtype=jnp.complex128)
    
    def step(carry, inputs):
        A, B = carry
        expphi_n, active = inputs
        
        term = expphi_n * betaSb
        
        # Complex update
        conj_term = jnp.conj(term)
        conj_alpha = jnp.conj(alpha)
        
        A_next = alpha * A - conj_term * B
        B_next = term * A + conj_alpha * B
        
        # Inactive slices (active = 0) leave A, B unchanged
        dA = (A_next - A) * active
        dB = (B_next - B) * active
        
        return (A + dA, B + dB), None
    
    (Af, Bf), _ = jax.lax.scan(step, (A0, B0), (expphi, active_mask), unroll=4)

    # 6. Final Overlap
    overlap = jnp.sum(jnp.real(jnp.conj(Af) * AT + jnp.conj(Bf) * BT))
    J = 1.0 - (1.0 / c["Dim"]) * overlap
    
    return J


# --- Input builders ---
def normalize_value(val, min_v, max_v):
    return (val - min_v) / (max_v - min_v)

def build_params_array(grape_time_params, config):
    # Extract values
    Nt = jnp.array([p.Nt for p in grape_time_params])
    OffsetMax = jnp.array([p.OffsetMax for p in grape_time_params])
    RotAngle = jnp.array([p.RotAngle for p in grape_time_params])
    AmpDevMax = jnp.array([p.AmpDevMax for p in grape_time_params])
    
    # Normalize
    normed_time      = normalize_value(Nt, config["MinimumInputValues"][0], config["MaximumInputValues"][0])
    normed_offset    = normalize_value(OffsetMax, config["MinimumInputValues"][1], config["MaximumInputValues"][1])
    if bool(config.get("SymmetricRotationNorm", 0) == 1):
        beta_min = config["MinimumInputValues"][2]
        beta_max = config["MaximumInputValues"][2]
        beta_mid = (beta_max + beta_min) / 2
        beta_half_range = (beta_max - beta_min) / 2
        normed_rotangle = (RotAngle - beta_mid) / beta_half_range
    else:
        normed_rotangle = normalize_value(RotAngle, config["MinimumInputValues"][2], config["MaximumInputValues"][2])
    normed_ampdevmax = normalize_value(AmpDevMax, config["MinimumInputValues"][3], config["MaximumInputValues"][3])

    cols = [normed_time, normed_offset, normed_rotangle, normed_ampdevmax]
    return jnp.stack(cols, axis=1)

class GrapeFastCost:
    def __init__(self, config, model):
        """
        Initializes constants and JIT-compiles the loss function ONCE.
        """
        self.config = config
        self.model = model
        self.constants = self._prepare_constants(config)
        self.mask_fn = mask_fns.get(config.get("Alignment", "center"), centered_mask)
        
        self._batched_func = jax.jit(self._process_batch)
        
        print("JIT Compilation initialized. (First run might still trigger compile)")

    def _prepare_constants(self, config):
        Rabi = config["RabiFrequency"]
        Theta = config["Theta"]
        Phi = config["Phi"]
        Nt = config["MaximalLength"]
        T = Nt * config["Timestep"]
        dt = T / Nt

        NOff = config["OffsetPoints"]
        NAmp = config["AmplitudePoints"]
        
        # Pre-compute Unit Grids
        off_grid_unit = jnp.linspace(-1.0, 1.0, NOff)
        amp_grid_unit = jnp.linspace(-1.0, 1.0, NAmp)
        
        return {
            "Rabi": Rabi, "dt": dt,
            "OffTab_unit": jnp.repeat(off_grid_unit, NAmp).reshape(-1, 1),
            "AmpTab_unit": jnp.tile(amp_grid_unit, NOff).reshape(-1, 1),
            "Dim": NOff * NAmp,
            "nx": jnp.sin(Theta) * jnp.cos(Phi),
            "ny": jnp.sin(Theta) * jnp.sin(Phi),
            "nz": jnp.cos(Theta),
            "Phi": Phi,
            "min_vals": jnp.array(config["MinimumInputValues"], dtype=jnp.float64),
            "scale_vals": jnp.array(config["MaximumInputValues"], dtype=jnp.float64) -
                          jnp.array(config["MinimumInputValues"], dtype=jnp.float64),
            "symmetric_rotation": bool(config.get("SymmetricRotationNorm", 0) == 1),
            "alignment": config["Alignment"],
            "max_len": Nt,
        }

    def _single_loss(self, params, input_val, rng_key):
        c = self.constants
        
        # 1. Denormalize
        phys_vals = input_val * c["scale_vals"] + c["min_vals"]
        offset_max = phys_vals[1]
        if c["symmetric_rotation"]:
            beta_min = c["min_vals"][2]
            beta_max = beta_min + c["scale_vals"][2]
            beta_mid = (beta_max + beta_min) / 2
            beta_half_range = (beta_max - beta_min) / 2
            rot_angle = input_val[2] * beta_half_range + beta_mid
        else:
            rot_angle = phys_vals[2]
        ampdev_max = phys_vals[3]
        
        # 2. Model
        output = self.model.apply({"params": params}, input_val, training=False, rngs={"dropout": rng_key})
        
        # 3. Masking
        idx_tocut = jnp.round(phys_vals[0]).astype(int)
        mask = self.mask_fn(c["max_len"], idx_tocut)
        masked_output = output * mask
        
        # 4. Infidelity
        return fast_infidelity(masked_output, idx_tocut, offset_max, ampdev_max, rot_angle, c)

    def _process_batch(self, batch_inputs, params, rng_key):
        return jax.vmap(lambda x: self._single_loss(params, x, rng_key))(batch_inputs)

    def compute(self, params_array, params, batch_size=1000):
        n = params_array.shape[0]
        dropout_key = jax.random.key(0)
        losses = []
        
        # Process in chunks
        for i in range(0, n, batch_size):
            batch_inputs = params_array[i:i+batch_size]
            # Call the cached JIT function
            batch_losses = self._batched_func(batch_inputs, params, dropout_key)
            losses.append(batch_losses)
            
        final_loss = jnp.concatenate(losses, axis=0)
        
        return final_loss.block_until_ready()