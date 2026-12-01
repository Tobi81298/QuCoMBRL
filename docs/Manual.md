# QuCoMBRL Init File Manual
Version 0.2  
Author: Tobias Kiermeyer

---

## Formatting
All options are defined as key–value pairs using Python-style syntax.  
Arrays must be converted to lists to avoid parsing errors.  
Ordering is arbitrary; grouping is for readability only.

---

# Options

---

## 1. Global Experiment Settings

### WandbProject
Specifies the WandB project name used for logging runs.  
- **Type:** string  
- **Default:** `"testing"`

### WandbLogging
Controls whether WandB logs online or is disabled.  
- **Type:** string (`"online"` | `"disabled"`)  
- **Default:** `"online"`

### Seed
Random seed for reproducibility. Automatically derived from system time if not specified.  
- **Type:** integer  
- **Default:** `int(time.time() * 1e6) % (2**32)`

### RunName
Human-readable label for this experiment.  
- **Type:** string  
- **Default:** `B1_inhomo<YYYY-MM-DD>`

---

## 2. Network Architecture Parameters

### ModelArchitecture
Defines the neural network model used for training.  
- **Type:** string (`"FCEMAModel_2"`)  
- **Default:** none (required)

### ActivationFunction
Activation function used between layers.  
- **Type:** string (`"relu"`, `"tanh"`, `"swish"`, etc.)  
- **Default:** `"relu"`

### HiddenLayers
List specifying number of units in each hidden layer.  
- **Type:** list[int]  
- **Default:** `[128, 256, 512, 512, 1024, 1024, 2048]`

### DropoutRate
Fraction of units randomly dropped during training.  
- **Type:** float (0–1)  
- **Default:** `0.0`

---

## 3. Optimization Settings

### Optimizer
Optimizer algorithm.  
- **Type:** string (`"adan"`, `"adam"`, `"sgd"`, etc.)  
- **Default:** `"adan"`

### LearningRateStart / LearningRateEnd
Initial and final learning rates for scheduling.  
- **Type:** float  
- **Default:** `0.003` / `0.0007651`

### WeightDecay
L2-regularization coefficient.  
- **Type:** float  
- **Default:** `0.0`

### Beta1 / Beta2
Momentum and variance parameters for Adam-style optimizers.  
- **Type:** float  
- **Default:** `0.95` / `0.99`

---

## 4. Optimizer Scheduling

### OptimizerDecayRate
Multiplicative factor for exponential learning-rate decay.  
- **Type:** float  
- **Default:** `0.1`

### OptimizerDecaySteps
Number of steps before applying decay.  
- **Type:** integer  
- **Default:** `5000`

---

## 5. Training Parameters

### BatchSize / TestBatchSize
Mini-batch sizes for training and evaluation.  
- **Type:** integer  
- **Default:** `128`

### MaximumNumberEpochs
Maximum number of epochs for training.  
- **Type:** integer  
- **Default:** `2000`

### ChangeLogToLossLog
Epoch after which loss changes to log-infidelity.  
- **Type:** integer  
- **Default:** `200000`

---

## 6. Physical System Parameters

### RabiFrequency
Rabi frequency in radians per second.  
- **Type:** float  
- **Default:** `2 * π * 10000`

### Theta
Target rotation angle in radians.  
- **Type:** float  
- **Default:** `π / 2`

### Alignment
Pulse alignment strategy.  
- **Type:** string (`"left"`, `"right"`, `"center"`)  
- **Default:** `"center"`

### NetworkSymmetry
Makes every pulse symmetric or antisymmetric in time by construction. The network
emits the first `MaxPulseSteps / 2` phases and the model appends the mirrored
second half (`src/models/pulse_symmetry.py`):
- `"symm"`: φ(T − t) = φ(t)
- `"anti"`: φ(T − t) = 2·`Phi` − φ(t), antisymmetric about the target axis phase.
  About phase 0 instead, the rotation axis would always lie in the xz plane and
  a `Phi = π/2` target would be unreachable.

The mirror axis is the array centre, so this needs `Alignment: "center"`, an even
`MaxPulseSteps` and an even `MaxPulseSteps − d` for every training duration d
(for inference too, or the pulse sits half a step off the axis).

- **Type:** string (`"symm"`, `"anti"`) or None  
- **Default:** `None`

### BetaValues
List of phase offsets (multiples of π).  
- **Type:** list[float]  
- **Default:** `[0, 0.5π, 1π, 1.5π, 2π]`

### OffsetPoints
Number of frequency offset samples.  
- **Type:** integer  
- **Default:** `201`

### OffsetRange
Frequency offset range used for sampling.  
- **Type:** list[float, float]  
- **Default:** `[0, 5]`

### AmplitudePoints
Number of amplitude points sampled.  
- **Type:** integer  
- **Default:** `11`

### FieldInhomegenityRange
Range of amplitude variations (B₁ inhomogeneity).  
- **Type:** list[float, float]  
- **Default:** `[0.0, 0.2]`

---

## 7. Time Parameters

### MaximalLength
Maximum pulse length (number of time steps) the network supports.  
- **Type:** integer  
- **Default:** `400`

### MaximalTime
Maximum pulse length used in data generation.  
- **Type:** integer  
- **Default:** `400`

### MinimalTime
Shortest pulse length considered.  
- **Type:** integer  
- **Default:** `10`

### Timestep
Base simulation time step in seconds.  
- **Type:** float  
- **Default:** `1e-6`

### TimestepData
Interval in steps for data generation (e.g., 10 → generate 10, 20, …).  
- **Type:** integer  
- **Default:** `10`

---

## 8. Probability Ratio Parameters

### LongShortRatioStart
Initial probability ratio of long to short pulses.  
- **Type:** float  
- **Default:** `1.0`

### LongShortRatioEnd
Final ratio after scheduling.  
- **Type:** float  
- **Default:** `5.0`

### LongShortRatioSteps
Number of steps required to reach final ratio.  
- **Type:** integer  
- **Default:** `2000`

---

## 9. Logging and Checkpointing

### WandbLogginInterval
Number of training iterations between WandB log updates.  
- **Type:** integer  
- **Default:** `1`

### WandbSavingInterval
Number of training iterations between checkpoint saves.  
- **Type:** integer  
- **Default:** `2000`

### SaveNetworkParameters
Number of epochs between saving network weights.  
- **Type:** integer  
- **Default:** `1000`

### CheckpointName
Base directory where checkpoints are stored.  
- **Type:** string (path)  
- **Default:** `./checkpoints/`

---

## 10. Resume Training

### StartFromCheckpoint
If True, training resumes from an existing checkpoint.  
- **Type:** bool  
- **Default:** `False`

### CheckpointPath
Path to checkpoint file or folder to resume from.  
- **Type:** string (path)  
- **Default:** `./checkpoints/`

---

## Notes
- Configuration is parsed directly by the `start()` function in `main.py`.  
- Missing parameters fall back to their default values.  
- Numeric values can use standard Python notation.  
- Arrays and lists must use Python list syntax (e.g., `[0.1, 0.5, 1.0]`).  
- WandB directories and checkpoints are automatically created if missing.
