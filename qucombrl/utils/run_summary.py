"""Plain-text run summary and per-evaluation rows for the one-spin trainer.

No dependencies: this lands in SLURM log files, where box-drawing libraries buy
nothing and add an environment to keep working.

Everything here is formatting only -- it reads the config and the built model,
and returns strings. Nothing it does affects training.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

WIDTH = 78

# Recognisable Bloch directions, for labelling a state the reader already knows.
_NAMED_DIRECTIONS = [
    ((0.0, 0.0, 1.0), "+z  Iz"),
    ((0.0, 0.0, -1.0), "-z  -Iz"),
    ((1.0, 0.0, 0.0), "+x  Ix"),
    ((-1.0, 0.0, 0.0), "-x  -Ix"),
    ((0.0, 1.0, 0.0), "+y  Iy"),
    ((0.0, -1.0, 0.0), "-y  -Iy"),
]


def _rule(title=""):
    if not title:
        return "-" * WIDTH
    return f"-- {title} " + "-" * (WIDTH - len(title) - 4)


def _name_direction(vec, tol=1e-9):
    """Label a Bloch vector when it is one of the six cardinal directions."""
    for ref, name in _NAMED_DIRECTIONS:
        if all(abs(float(v) - r) < tol for v, r in zip(vec, ref)):
            return name
    return ""


def _fmt_vec(vec):
    # Snap -0.0 to 0.0: a Bloch component printed as "-0.000" reads like a bug.
    vals = [0.0 if abs(float(v)) < 5e-4 else float(v) for v in vec]
    return "(" + ", ".join(f"{v:+.3f}" for v in vals) + ")"


def _angles_deg(theta, phi):
    return math.degrees(float(theta)), math.degrees(float(phi))


def _si(n):
    """18600000 -> '18.6 M'."""
    for cut, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= cut:
            return f"{n / cut:.1f} {suffix}"
    return str(int(n))


def _objective_lines(config):
    """The optimized objective and the target rotation axis."""
    theta_ax, phi_ax = float(config["Theta"]), float(config["Phi"])
    axis_vec = (math.sin(theta_ax) * math.cos(phi_ax),
                math.sin(theta_ax) * math.sin(phi_ax), math.cos(theta_ax))
    t_deg, p_deg = _angles_deg(theta_ax, phi_ax)
    axis_tag = f" = {_name_direction(axis_vec)}" if _name_direction(axis_vec) else ""
    return ["  universal rotation, phase sensitive  (F = Re tr(V^dag U) / 2)",
            f"  {'rotation axis':<14s}theta={t_deg:7.2f} deg  phi={p_deg:7.2f} deg   "
            f"{_fmt_vec(axis_vec)}{axis_tag}"]


def _network_lines(config, model, params):
    n = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    nbytes = sum(int(x.size) * int(x.dtype.itemsize)
                 for x in jax.tree_util.tree_leaves(params))
    hidden = list(config.get("HiddenLayers", []))
    shape = (f"{len(hidden)} x {hidden[0]}" if hidden and len(set(hidden)) == 1
             else " x ".join(str(h) for h in hidden))
    lines = [
        f"  {config['ModelArchitecture']}   {shape}   "
        f"{config.get('ActivationFunction', '?')}   "
        f"dropout {float(config.get('DropoutRate', 0.0)):g}",
        f"  parameters      {_si(n)}  ({nbytes / 1024**2:.1f} MiB)",
        f"  output          {config['MaxPulseSteps']} slices"
        + (f"  (network emits {config['MaximalLengthNetwork']})"
           if config.get("MaximalLengthNetwork") not in (None, config["MaxPulseSteps"])
           else "")
        + (f"  mirrored {config['NetworkSymmetry']}" if config.get("NetworkSymmetry") else "")
    ]
    arch = str(config["ModelArchitecture"])
    if "EMA" in arch:
        lines.append(
            f"  EMA smoother    alpha={float(config['EMAAverage']):g}   "
            f"{'zero-phase (fwd+bwd)' if config['EMAZeroPhase'] else 'causal (fwd only)'}"
            f"   unroll={int(config['EMAUnroll'])}"
        )
    return lines


def _task_space_lines(config):
    dt_us = float(config["Timestep"]) * 1e6
    lo, hi = int(config["MinTrainingDuration"]), int(config["MaxTrainingDuration"])
    ceil = int(config["MaxPulseSteps"])
    grid = int(config["TrainingDurationGrid"])
    n_dur = (hi - lo) // grid + 1
    betas = np.asarray(config["BetaValues"], dtype=float)

    def row(name, span, extra):
        # 42 fits the widest real span, "   10 ..   900 steps  (5.0 .. 450.0 us)".
        return f"  {name:<11s}{span:<42s}{extra}"

    lines = [
        row("duration",
            f"{lo:5d} .. {hi:5d} steps  "
            f"({lo * dt_us:.1f} .. {hi * dt_us:.1f} us)",
            f"grid {grid}, {n_dur} values"),
        row("beta",
            f"{math.degrees(betas.min()):6.1f} .. {math.degrees(betas.max()):6.1f} deg",
            f"{len(betas)} values"),
    ]
    off = config.get("OffsetRangeHz")
    if off is not None:
        lines.append(row("offset",
                         f"+-{float(off[0]) / 1e3:5.1f} .. +-{float(off[1]) / 1e3:5.1f} kHz",
                         f"{int(config['OffsetPoints'])} grid points"))
    b1 = config.get("B1RangePercent")
    if b1 is not None:
        lines.append(row("B1",
                         f"+-{float(b1[0]):5.1f} .. +-{float(b1[1]):5.1f} %",
                         f"{int(config['AmplitudePoints'])} grid points"))
    if hi < ceil:
        lines.append(f"  extrapolation headroom: trained to {hi}, network can emit "
                     f"{ceil} ({(ceil - hi) * dt_us:.1f} us beyond)")
    return lines


def _schedule_lines(config, cutoff_time=None):
    import time as _time

    def phase(tag, steps_key, lr_start, lr_end, decay_rate, decay_steps, opt_key):
        steps = config.get(steps_key)
        if not steps:
            return [f"  {tag:8s} skipped ({steps_key} = 0)"]
        if config['OptimizerScheduler'] == "constant":
            return [
                f"  {tag:8s} {config.get(opt_key, config['Optimizer'])}   "
                f"lr {float(config.get(lr_start, 2e-4)):.1e} constant",
                f"           {int(steps):,} optimizer steps",
            ]
        return [
            # .get throughout: every one of these has a getattr default in
            # main.start, so a config may legitimately omit them.
            f"  {tag:8s} {config.get(opt_key, config['Optimizer'])}   "
            f"lr {float(config.get(lr_start, 2e-4)):.1e} -> "
            f"{float(config.get(lr_end, 2e-4)):.1e}   "
            f"{config['OptimizerScheduler']} decay "
            f"{float(config.get(decay_rate, 0.95)):g} / "
            f"{int(config.get(decay_steps, 6240)):,} steps",
            f"           {int(steps):,} optimizer steps",
        ]

    lines = [
        f"  batch {int(config['BatchSize'])}   "
        f"test batch {int(config['TestBatchSize'])} (fixed, seed 42)",
    ]
    lines += phase("phase 1", "MaxTrainingStepsInitial",
                   "LearningRateStartInitialTraining", "LearningRateEndInitialTraining",
                   "OptimizerDecayRateInitialTraining", "OptimizerDecayStepsInitial",
                   "Optimizer")
    lines += phase("phase 2", "MaxTrainingStepsFineTuning",
                   "LearningRateStartFineTuning", "LearningRateEndFineTuning",
                   "OptimizerDecayRateFineTuning", "OptimizerDecayStepsFineTuning",
                   "OptimizerFineTuning")

    final_alpha = float(config.get("FineTuningAlpha", 1.0))
    if final_alpha >= 1.0:
        lines.append("  alpha    off (linear loss throughout)")
    else:
        anchor = int(config.get("MaxTrainingStepsInitial", 0))
        ramp = int(config.get("AlphaRampSteps", 0))
        span = (f"over {ramp:,} steps from step {anchor:,}" if ramp
                else f"switching at step {anchor:,}")
        lines.append(f"  alpha    1.0 -> {final_alpha:g} {span} "
                     f"(the phase-2 boundary)")
    lines.append(f"  eval/log every {int(config['WandbLogginInterval']):,} steps   "
                 f"wandb artifact every {int(config['WandbSavingInterval']):,}")
    if cutoff_time is not None:
        lines.append(f"  wall clock stops before {_time.ctime(cutoff_time)}")
    return lines


def print_run_summary(config, model, params, cutoff_time=None, stream=None):
    """One block, printed once, covering what this run actually is."""
    p = print if stream is None else (lambda s="": print(s, file=stream))

    dev = jax.devices()[0]
    objective = "universal rotation"

    p("=" * WIDTH)
    p(f"  QuCoMBRL  1-spin  {objective}")
    p("=" * WIDTH)
    p(f"  run       {config.get('RunName', '(unnamed)')}")
    p(f"  project   {config.get('WandbProject', '?')}   "
      f"logging {config.get('WandbLogging', '?')}   seed {config.get('Seed', '?')}")
    p(f"  device    {dev.platform}:{dev.id} {getattr(dev, 'device_kind', '')}   "
      f"x64 {'on' if jax.config.jax_enable_x64 else 'OFF'}")

    for title, lines in (
        ("objective", _objective_lines(config)),
        ("network", _network_lines(config, model, params)),
        ("task space", _task_space_lines(config)),
        ("schedule", _schedule_lines(config, cutoff_time)),
    ):
        p(_rule(title))
        for line in lines:
            p(line)
    p("=" * WIDTH)


# --------------------------------------------------------------------------
#  Per-evaluation rows
# --------------------------------------------------------------------------
_COLUMNS = ("      step", "  train loss", "   test loss", "      lr",
            " alpha", "  <1e-2", "  <1e-3", "  <1e-4", "   s/step")


def eval_header():
    return "\n".join([
        " ".join(_COLUMNS),
        " ".join("-" * len(c) for c in _COLUMNS),
    ])


def eval_row(step, train_loss, test_loss, lr, alpha, infidelities, seconds_per_step):
    inf = np.asarray(infidelities)
    pct = [float((inf < t).mean()) * 100 for t in (1e-2, 1e-3, 1e-4)]
    return (f"{int(step):>10,} {float(train_loss):>12.6f} {float(test_loss):>12.6f} "
            f"{float(lr):>8.1e} {float(alpha):>6.3f} "
            f"{pct[0]:>7.1f} {pct[1]:>7.1f} {pct[2]:>7.1f} "
            f"{float(seconds_per_step):>9.3f}")
