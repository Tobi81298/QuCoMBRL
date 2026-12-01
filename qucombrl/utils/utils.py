import os, sys

import math, datetime
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp


import qucombrl.utils.math_utils as math_utils
import qucombrl.utils.plot_utils as plot_utils
from qucombrl.simulation.single_spin_rf import Infidelity


sigx, sigy, sigz = jnp.array([[0, 1], [1, 0]]), jnp.array([[0, -1j], [1j, 0]]), jnp.array([[1, 0], [0, -1]])
I = jnp.eye(2, dtype=jnp.complex128)


def normalize_value(data, min_val, max_val):
    # Convert everything to JAX arrays
    data = jnp.array(data)
    min_val = jnp.array(min_val)
    max_val = jnp.array(max_val)

    # Avoid division by zero
    denom = max_val - min_val
    denom_safe = jnp.where(denom == 0, 1.0, denom)

    normalized = (data - min_val) / denom_safe

    # Set normalized to 0 where max == min
    normalized = jnp.where(denom == 0, 0.0, normalized)

    return normalized

def denormalize_value(input_value, min_vals, max_vals):
    """
    Denormalizes the input value based on the provided min and max values.
    """
    return input_value * (max_vals - min_vals) + min_vals


def normalize_rotation_value(value, min_val, max_val, symmetric_rotation=False):
    if symmetric_rotation:
        mid = (max_val + min_val) / 2
        half_range = (max_val - min_val) / 2
        half_range = jnp.where(half_range == 0, 1.0, half_range)
        return (value - mid) / half_range
    return normalize_value(value, min_val, max_val)


def denormalize_rotation_value(value, min_val, max_val, symmetric_rotation=False):
    if symmetric_rotation:
        mid = (max_val + min_val) / 2
        half_range = (max_val - min_val) / 2
        return value * half_range + mid
    return value * (max_val - min_val) + min_val

def load_xyfile_from(path, max_amp=10000):

    xy_file=np.loadtxt(path)

    npoints=len(xy_file)

    ux=xy_file[:,0]
    uy=xy_file[:,1]    

    amp=math_utils.get_amplitude(xy_file[:,0],xy_file[:,1])
    phase=math_utils.get_phase(xy_file[:,0],xy_file[:,1])

    ## return amplitude in [0,1]
    amp /= max_amp
    # amp[amp>1s.] = 1
    
    # with open(path, 'r') as file:
    #     for i, line in enumerate(file):
    #         if i == 7: 
    #             fidelity = float(line.strip().split()[-1])
    #             break

    with open(path, 'r') as file:
        for line in file:
            if line.startswith("#fidelity"):
                # Split the line and extract the float after 'fidelity:'
                parts = line.split(":")
                if len(parts) > 1:
                    fidelity = float(parts[1].strip())
                    
        return npoints, amp, phase, ux, uy, fidelity
    

def load_brukerfile_from(path, max_amp=10000):

    bruker_file=np.loadtxt(path, delimiter=",", dtype=np.float64)

    npoints=len(bruker_file)

    ux=bruker_file[:,0] * np.cos(bruker_file[:,1])
    uy=bruker_file[:,0] * np.sin(bruker_file[:,1])    

    amp=bruker_file[:,0]
    amp /= 100

    with open(path, 'r') as file:
        for line in file:
            if line.startswith("#fidelity"):
                # Split the line and extract the float after 'fidelity:'
                parts = line.split(":")
                if len(parts) > 1:
                    fidelity = float(parts[1].strip())

    # amp[amp>1.] = 1
    phase=bruker_file[:,1]*np.pi/180
    ux, uy = math_utils.get_ux_uy(amp, phase)
    # assert max(ux)<=1.0 and max(uy)<=1.0 and min(ux)>=-1.0 and min(ux)>=-1.0 
    phase = math_utils.get_phase(ux,uy)
    ## return amplitude in [0,1]



    return npoints, amp, phase, ux, uy, fidelity


        
def get_data_from_folder_xy(folder):

    xy_files=[file for file in os.listdir(folder) if file.endswith('.xy')]

    last_numbers=[re.search(r'(\d+)\.xy$', file).group(1) for file in os.listdir(folder) if file.endswith('.xy')]
    last_numbers=np.array(last_numbers, dtype=float)

    MAX_LENGTH=int(last_numbers.max())
    NUM_PULSES=len(xy_files)
    sorted_by_pulse_length = np.argsort(last_numbers)
    xy_files = [xy_files[i] for i in sorted_by_pulse_length]

    target_pulses=np.zeros((NUM_PULSES, MAX_LENGTH, 2), dtype=np.double)
    target_phases=np.zeros((NUM_PULSES, MAX_LENGTH), dtype=np.double)
    target_amps=np.zeros((NUM_PULSES, MAX_LENGTH), dtype=np.double)
    target_plengths=np.zeros(NUM_PULSES, dtype=np.int32)
    target_fidelity=np.zeros(NUM_PULSES, dtype=np.double)
    # print(NUM_PULSES)
    for index, file in enumerate(xy_files):
        path=os.path.join(folder,file)
        npoints, amp, phase, ux, uy, fidelity = load_xyfile_from(path)
        target_plengths[index] = npoints
        target_amps[index, :npoints] = amp
        target_phases[index, :len(phase)] = phase
        target_pulses[index, :npoints, 0] = ux
        target_pulses[index, :npoints, 1] = uy
        target_fidelity[index] = fidelity

        # assert min(amp)>=0.0000000000 and max(amp)<=1.0000000000
        assert min(phase)>=-np.pi and max(phase)<=np.pi
        # assert min(ux)>=-1.00000000000000 and min(uy)>=-1.00000000000000
    return MAX_LENGTH, target_pulses, target_phases, target_amps, target_plengths, target_fidelity

def get_data_from_folder_bruker(folder):

    bruker_files=[file for file in os.listdir(folder) if file.endswith('.bruker')]

    # last_numbers=[re.search(r'(\d+)\.xy$', file).group(1) for file in os.listdir(folder) if file.endswith('.bruker')]
    # last_numbers=np.array(last_numbers, dtype=float)
    bruker_files = sorted(
        [file for file in bruker_files if file.endswith('.bruker')],  # Filter for .bruker files
        key=lambda x: int(x[-11:-7])  # Extract and sort by the last 4 digits
    )

    MAX_LENGTH=int(bruker_files[-1][5:9])
    # MAX_LENGTH=int(last_numbers.max())
    NUM_PULSES=len(bruker_files)

    target_pulses=np.zeros((NUM_PULSES, MAX_LENGTH, 2), dtype=np.double)
    target_phases=np.zeros((NUM_PULSES, MAX_LENGTH), dtype=np.double)
    target_amps=np.zeros((NUM_PULSES, MAX_LENGTH), dtype=np.double)
    target_plengths=np.zeros(NUM_PULSES, dtype=np.int32)
    target_fidelity=np.zeros(NUM_PULSES, dtype=np.double)
    # print(NUM_PULSES)
    for index, file in enumerate(bruker_files):
        path=os.path.join(folder,file)
        npoints, amp, phase, ux, uy, fidelity = load_brukerfile_from(path)
        # print(phase.max())
        target_plengths[index] = npoints
        target_amps[index, :npoints] = amp
        target_phases[index, :len(phase)] = phase
        target_pulses[index, :npoints, 0] = ux
        target_pulses[index, :npoints, 1] = uy
        target_fidelity[index] = fidelity

        # assert min(amp)>=0.0000000000 and max(amp)<=1.0000000000
        assert min(phase)>=-np.pi and max(phase)<=np.pi
        # assert min(ux)>=-1.00000000000000 and min(uy)>=-1.00000000000000

    return MAX_LENGTH, target_pulses, target_phases, target_amps, target_plengths, target_fidelity

 
def bruker_to_xy_file(input_file, output_file, amplitude=10000):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    metadata = {}
    data_points = []
    
    for line in lines:
        if line.startswith("##DATE AND TIME="):
            metadata["date_time"] = line.split("=", 1)[1].strip()
        elif line.startswith("##SHAPE_PARAMETERS="):
            if "Nominal RF (Hz):" in line:
                metadata["amplitude"] = float(line.split("Nominal RF (Hz):")[-1].strip())  # Ensure double precision here
            elif "timestep:" in line:
                metadata["timestep"] = float(line.split("timestep:")[-1].strip())  # Ensure double precision here
        elif line.startswith("#fidelity:"):
            metadata["fidelity"] = float(line.split(":", 1)[1].strip())  # Ensure double precision here
        elif re.match(r'^[0-9]', line.strip()):
            amp_percent, phase = map(float, line.strip().split(",\t"))
            data_points.append((amp_percent, phase))
    metadata["amplitude"]=amplitude
    with open(output_file, 'w') as f:
        f.write(f"#Date and Time: {metadata.get('date_time', 'Unknown')}\n")
        f.write("#title=pulse0030_seed6_longer.input\n")
        f.write(f"#amplitude (Hz): {metadata.get('amplitude', 'Unknown')}\n")
        f.write(f"#timestep: {metadata.get('timestep', 'Unknown')}\n")
        f.write(f"#fidelity: {metadata.get('fidelity', 'Unknown')}\n")
        for amp_percent, phase in data_points:
            new_x, new_y = math_utils.get_ux_uy(
                amp=float(metadata["amplitude"]) * amp_percent / 100,
                phase=float(format(math.radians(phase), ".15f"))  # Ensure phase is in double precision (radians)
            )
            f.write(f"{new_x:.15f}\t{new_y:.15f}\n")

def get_symmetry_uxuy(path):
    x=0
    y=0
    if np.all(data[:len(data[:,0])//2,0] == data[len(data[:,0])//2:,0][::-1]):
        x="gerade"
    elif np.all(data[:len(data[:,0])//2,0] == -data[len(data[:,0])//2:,0][::-1]):
        x="ungerade"
    else:
        x="none"

    if np.all(data[:len(data[:,1])//2,1] == data[len(data[:,1])//2:,1][::-1]):
        y="gerade"
    elif np.all(data[:len(data[:,1])//2,1] == -data[len(data[:,1])//2:,1][::-1]):
        y="ungerade"
    else:
        y="none"

    return f"{x}_{y}"



def write_xy_file(data, title, amplitude, timestep, fid, filename="output.xy"):
    """
    Write XY data to a file with a formatted header.

    Args:
        title (str): Title of the dataset or pulse
        amplitude (float): Amplitude in Hz
        timestep (float): Timestep value
        fidelity (float): Fidelity value
        data (array-like): Iterable of (x, y) pairs
        filename (str): Name of the output file (default: 'output.xy')
    """
    # Get current date and time
    current_time = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")

    with open(filename, 'w') as f:
        # Write header
        f.write(f"#Date and Time: {current_time}\n")
        f.write(f"#title={title}\n")
        f.write(f"#amplitude (Hz): {amplitude}\n")
        f.write(f"#timestep: {timestep}\n")
        f.write(f"#fidelity: {fid}\n")

        # Write data rows
        for x, y in data:
            f.write(f"{x:.15f}\t{y:.15f}\n")


def get_phase(params, input_value, config, model):
    symmetric_rotation = bool(config.get("SymmetricRotationNorm", 0) == 1)
    control = input_value[0] * (config["MaximumInputValues"][0] - config["MinimumInputValues"][0]) + config["MinimumInputValues"][0]
    offset = input_value[1] * (config["MaximumInputValues"][1] - config["MinimumInputValues"][1]) + config["MinimumInputValues"][1]
    RotationAngle = denormalize_rotation_value(
        input_value[2],
        config["MinimumInputValues"][2],
        config["MaximumInputValues"][2],
        symmetric_rotation=symmetric_rotation,
    )
    AmpDevMax = input_value[3] * (config["MaximumInputValues"][3]- config["MinimumInputValues"][3]) + config["MinimumInputValues"][3]
    idx_tocut = jnp.round(control).astype(int)

    output = model.apply({'params': params}, input_value, False, rngs={'dropout': jax.random.key(0)})
    if config["Alignment"] == "center":
        start = (config["MaximalLength"] - idx_tocut) // 2
        output = output[start:start+idx_tocut]
    elif config["Alignment"] == "right":
        output = output[-idx_tocut:]
    else:  # default "left"
        output = output[:idx_tocut]

    # 5. wrap to [-π, π)
    # return wrap_phase(output)
    return output


def wrap_phase(phase):
    phase = jnp.asarray(phase)     # Stelle sicher, dass es ein jnp.ndarray ist
    mask = phase != 0
    wrapped = phase
    wrapped = wrapped.at[mask].set((phase[mask] % (2 * jnp.pi)) - jnp.pi)
    return wrapped

def center_mask(max_len, idx_tocut):
    """Mask centered around the middle, covering idx_tocut elements."""
    start = (max_len - idx_tocut) // 2
    end = start + idx_tocut
    idxs = jnp.arange(max_len)
    return ((idxs >= start) & (idxs < end)).astype(jnp.float64)


def loss(params, input_value, config, dropout_key, training, model):
    symmetric_rotation = bool(config.get("SymmetricRotationNorm", 0) == 1)
    control = input_value[0] * (config["MaximumInputValues"][0] - config["MinimumInputValues"][0]) + config["MinimumInputValues"][0]
    offset = input_value[1] * (config["MaximumInputValues"][1] - config["MinimumInputValues"][1]) + config["MinimumInputValues"][1]
    rotationangle = denormalize_rotation_value(
        input_value[2],
        config["MinimumInputValues"][2],
        config["MaximumInputValues"][2],
        symmetric_rotation=symmetric_rotation,
    )
    ampdevmax = input_value[3] * (config["MaximumInputValues"][3] - config["MinimumInputValues"][3]) + config["MinimumInputValues"][3]

    # ----- Model forward pass -----
    control = jnp.round(control)
    idx_tocut = control.astype(int)

    output = model.apply({"params": params}, input_value, training, rngs={"dropout": dropout_key})

    # ----- Masking -----
    mask_fn = mask_fns.get(config["Alignment"], center_mask)
    mask = mask_fn(config["MaximalLength"], idx_tocut)
    masked_output = output * mask

    J = Infidelity(
        phase=masked_output,
        idx_tocut=idx_tocut,
        Rabi=config["RabiFrequency"],
        T=config["MaximalLength"] * config["Timestep"],
        Nt=config["MaximalLength"],
        OffsetMax=offset,
        AmpDevMax=ampdevmax,
        NOff=config["OffsetPoints"],
        NAmp=config["AmplitudePoints"],
        RotAngle=rotationangle,
        Theta=config["Theta"],
        Phi=config["Phi"],
        alignment=config["Alignment"],
    )

    return J


def centered_mask(max_len, length):
    start = (max_len - length) // 2
    end   = start + length
    idxs  = jnp.arange(max_len)
    return ((idxs >= start) & (idxs < end)).astype(jnp.float64)


def left_mask(max_len, idx_tocut):
    return jnp.arange(max_len) < idx_tocut


def right_mask(max_len, idx_tocut):
    start = max_len - idx_tocut
    idxs = jnp.arange(max_len)
    return (idxs >= start).astype(jnp.float64)


mask_fns = {
    "center": centered_mask,
    "right": right_mask,
    "left": left_mask,
}
    

def symmetric_mirror(a, symm="symm"):
    n = a.shape[0]
    
    # Compute mask of leading consecutive nonzero elements
    def count_leading_nonzeros(x):
        def f(carry, val):
            count, stopped = carry
            stopped = jnp.logical_or(stopped, val == 0)
            count = jnp.where(stopped, count, count + 1)
            return (count, stopped), count
        (length, _), _ = jax.lax.scan(f, (0, False), x)
        return length
    length = count_leading_nonzeros(a)
    prefix_mask = jnp.arange(n) < length
    b = jnp.zeros(2 * n, dtype=a.dtype)
    prefix_values = jnp.where(prefix_mask, a, 0)
    b = b.at[:n].set(prefix_values)  
    flipped_b = jnp.flip(b)
    if symm == "anti":
        flipped_b = -flipped_b  # Flip sign for antisymmetric
    shift = jnp.count_nonzero(flipped_b)
    shifted_flipped_b = jnp.roll(flipped_b, 2 * shift)
    return b + shifted_flipped_b


def symmetric_mirror(pulse):
    N = pulse.shape[0]
    zero_vals = jnp.sum(pulse == 0)
    flipped_pulse = jnp.flip(pulse)

    pulse = jnp.roll(pulse, zero_vals)

    flipped_pulse = jnp.roll(flipped_pulse, -zero_vals)

    final_pulse = jnp.concatenate([pulse, flipped_pulse])
    final_pulse = jnp.roll(final_pulse, -zero_vals)
    return final_pulse

def _build_inputs(sweep_axis, sweep_values, fixed_time, fixed_offset, fixed_rotangle, fixed_ampdevmax, config):
    # raw (unnormalized) values for each axis, shaped (N,)
    if sweep_axis == "time":
        t   = sweep_values
        off = jnp.full_like(sweep_values, fixed_offset, dtype=jnp.float64)
        rot = jnp.full_like(sweep_values, fixed_rotangle, dtype=jnp.float64)
        amp_dev = jnp.full_like(sweep_values, fixed_ampdevmax, dtype=jnp.float64)
    elif sweep_axis == "offset":
        t   = jnp.full_like(sweep_values, fixed_time, dtype=jnp.float64)
        off = sweep_values
        rot = jnp.full_like(sweep_values, fixed_rotangle, dtype=jnp.float64)
        amp_dev = jnp.full_like(sweep_values, fixed_ampdevmax, dtype=jnp.float64)
    elif sweep_axis == "rotangle":
        t   = jnp.full_like(sweep_values, fixed_time, dtype=jnp.float64)
        off = jnp.full_like(sweep_values, fixed_offset, dtype=jnp.float64)
        rot = sweep_values
        amp_dev = jnp.full_like(sweep_values, fixed_ampdevmax, dtype=jnp.float64)
    elif sweep_axis == "ampdevmax":
        t   = jnp.full_like(sweep_values, fixed_time, dtype=jnp.float64)
        off = jnp.full_like(sweep_values, fixed_offset, dtype=jnp.float64)
        rot = jnp.full_like(sweep_values, fixed_rotangle, dtype=jnp.float64)
        amp_dev = sweep_values
    else:
        raise ValueError(f"Unknown sweep_axis: {sweep_axis}")
    symmetric_rotation = bool(config.get("SymmetricRotationNorm", 0) == 1)

    # normalize to [0,1] except rotation when symmetric normalization is enabled
    t_n   = normalize_value(t,   config["MinimumInputValues"][0], config["MaximumInputValues"][0])
    off_n = normalize_value(off, config["MinimumInputValues"][1], config["MaximumInputValues"][1])
    rot_n = normalize_rotation_value(
        rot,
        config["MinimumInputValues"][2],
        config["MaximumInputValues"][2],
        symmetric_rotation=symmetric_rotation,
    )
    amp_dev_n = normalize_value(amp_dev, config["MinimumInputValues"][3], config["MaximumInputValues"][3])

    return jnp.stack([t_n, off_n, rot_n, amp_dev_n], axis=1)  # (N, 4)

# ---------- model wrapper ----------
def _phases_from_model(params, input_value, config, model, key):
    control   = input_value[0] * (config["MaximumInputValues"][0] - config["MinimumInputValues"][0]) + config["MinimumInputValues"][0]
    idx_tocut = jnp.round(control).astype(jnp.int32)

    output_full = model.apply({'params': params}, input_value, False, rngs={'dropout': key})
    max_len = config["MaximalLength"]

    # --- masking ---
    mask = mask_fns[config["Alignment"]](max_len, idx_tocut)

    masked = output_full * mask

    # roll so the nonzeros are left-oriented
    first_idx = jnp.argmax(mask.astype(jnp.int32))  # index of first True
    result = jnp.roll(masked, -first_idx)

    return result  # (max_len,)

def _one_eval(params, input_value, config, model, key):
    phases = _phases_from_model(params, input_value, config, model, key)
    # rebuild mask for this input
    control   = input_value[0] * (config["MaximumInputValues"][0] - config["MinimumInputValues"][0]) + config["MinimumInputValues"][0]
    idx_tocut = jnp.round(control).astype(jnp.int32)
    mask      = mask_fns[config["Alignment"]](config["MaximalLength"], idx_tocut)
    # amplitude: constant only where mask=1, zero elsewhere
    amps = mask * config["RabiFrequency"]

    current_loss = loss(params, input_value, config, key, False, model)
    return phases, amps, current_loss

def sweep_phases_and_losses(
    params,
    config,
    model,
    sweep_axis="time",
    sweep_values=jnp.arange(10, 410, 10),
    fixed_time=100.0,
    fixed_offset=1.5,
    fixed_rotangle=2 * jnp.pi,
    fixed_ampdevmax=0.0,
    base_key=jax.random.PRNGKey(0),
):
    """
    Vectorized sweep over one axis at a time. sweep_axis can be one of:
      "time", "offset", "rotangle", "ampdevmax"
    Returns:
      phases: (N, max_len)
      amps:   (N, max_len)
      losses: (N,)
    """
    sweep_values = jnp.asarray(sweep_values)
    inputs = _build_inputs(sweep_axis, sweep_values, fixed_time, fixed_offset, fixed_rotangle, fixed_ampdevmax, config)
    keys = jax.random.split(base_key, inputs.shape[0])

    batched = jax.vmap(lambda inp, key: _one_eval(params["params"], inp, config, model, key))
    phases, amps, losses = batched(inputs, keys)

    return phases, amps, losses
