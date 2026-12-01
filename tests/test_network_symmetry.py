"""Validation of NetworkSymmetry ("symm" / "anti" pulses by construction).

Runnable script (the repo has no pytest harness); exits non-zero on failure.

    python tests/test_network_symmetry.py

1. mirror_pulse gives phi[L-1-k] = phi[k] ("symm") or 2*Phi - phi[k] ("anti"),
   unbatched and batched.
2. Through get_model, for FCEMAModel_2: the model emits all
   MaxPulseSteps, and every grid duration, placed as the simulator places a
   centred pulse, is exactly (anti)symmetric about its own midpoint.
3. Physics: antisymmetric about Phi keeps the rotation axis in the plane of z and
   the Phi direction at every offset and B1 scale; about 0 it would be the xz
   plane, which excludes the y target axis.
4. Checkpoint round trip as in get_wandb_model (eval_shape init + from_bytes).
5. Bad configs are refused.
6. main.start end to end with "symm" and "anti".
"""
import os
import sys
from types import SimpleNamespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import flax

from qucombrl.models.model_list import get_model
from qucombrl.models.pulse_symmetry import mirror_pulse, validate_network_symmetry
from qucombrl.tasks.sample_single_spin_rotations import duration_grid, task_bounds
from qucombrl.utils.config_defaults import apply_defaults

FAILURES = []
PHI = float(np.pi / 2)


def check(name, value, tol, fmt="{:.3e}"):
    ok = bool(np.isfinite(value) and value <= tol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<72} {fmt.format(value)}  (tol {fmt.format(tol)})")
    if not ok:
        FAILURES.append(name)
    return ok


def check_true(name, cond):
    ok = bool(cond)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        FAILURES.append(name)
    return ok


def check_raises(name, fn):
    try:
        fn()
    except ValueError as e:
        return check_true(f"{name} raises ({str(e)[:60]}...)", True)
    return check_true(f"{name} raises", False)


def mirror_error(p, symmetry, center=PHI):
    """max |phi[k] - phi[n-1-k]| ("symm") or |phi[k] + phi[n-1-k] - 2c| ("anti")."""
    p = np.asarray(p)
    r = p[..., ::-1]
    return float(np.max(np.abs(p - r) if symmetry == "symm" else np.abs(p + r - 2 * center)))


def raw_config(**over):
    cfg = {
        "WandbProject": "test_network_symmetry", "WandbLogging": "disabled", "Seed": 0,
        "ModelArchitecture": "FCEMAModel_2", "ActivationFunction": "relu", "HiddenLayers": [32, 32],
        "Optimizer": "adan", "OptimizerScheduler": "exponential",
        "BatchSize": 8, "TestBatchSize": 16,
        "MaxTrainingStepsInitial": 100, "LearningRateStartInitialTraining": 2e-4,
        "LearningRateEndInitialTraining": 2e-4, "OptimizerDecayRateInitialTraining": 0.95,
        "OptimizerDecayStepsInitial": 1000, "FineTuningAlpha": 0.2, "AlphaRampSteps": 10,
        "MaxTrainingStepsFineTuning": 0,
        "RabiFrequency": float(2 * np.pi * 10000), "Theta": float(np.pi / 2), "Phi": PHI,
        "Alignment": "center", "BetaValues": [float(b) for b in np.arange(0, 1.125, 0.125) * np.pi],
        "OffsetPoints": 7, "OffsetRangeHz": [0, 50_000], "AmplitudePoints": 3, "B1RangePercent": [0, 20],
        "MaxPulseSteps": 900, "MaxTrainingDuration": 900, "MinTrainingDuration": 10,
        "Timestep": 0.5e-6, "TrainingDurationGrid": 10,
        "NetworkSymmetry": "symm",
    }
    cfg.update(over)
    return cfg


def make_config(**over):
    cfg = apply_defaults(raw_config(**over))
    mn, mx = task_bounds(cfg)
    cfg["MinimumInputValues"], cfg["MaximumInputValues"] = mn.tolist(), mx.tolist()
    sym = cfg.get("NetworkSymmetry")
    cfg["MaximalLengthNetwork"] = cfg["MaxPulseSteps"] // 2 if sym else cfg["MaxPulseSteps"]
    return cfg


def init(model, x):
    return model.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}, x, False)["params"]


print("1. mirror_pulse")
half = jax.random.uniform(jax.random.PRNGKey(0), (3, 450), minval=-np.pi, maxval=np.pi)
for sym in ("symm", "anti"):
    full = mirror_pulse(half, sym, PHI)
    check_true(f"{sym}: (3, 450) -> {full.shape}", full.shape == (3, 900))
    check(f"{sym}: batched mirror error", mirror_error(full, sym), 1e-12)
    check(f"{sym}: first half kept", float(jnp.max(jnp.abs(full[:, :450] - half))), 0.0)
    check(f"{sym}: unbatched matches batched row",
          float(jnp.max(jnp.abs(mirror_pulse(half[1], sym, PHI) - full[1]))), 0.0)

print("\n2. Model output and every centred duration")
x = jax.random.uniform(jax.random.PRNGKey(3), (4, 4))
for arch in ("FCEMAModel_2",):
    for sym in ("symm", "anti"):
        cfg = make_config(ModelArchitecture=arch, NetworkSymmetry=sym)
        model = get_model(arch, SimpleNamespace(**cfg))
        params = init(model, x)
        out = np.asarray(model.apply({"params": params}, x, False))
        out1 = np.asarray(model.apply({"params": params}, x[0], False))
        L = cfg["MaxPulseSteps"]
        # A centred pulse of duration d is what the simulator rolls to the front:
        # indices (L - d) // 2 ... (L - d) // 2 + d - 1 of the model output.
        worst = max(mirror_error(out[:, (L - d) // 2:(L - d) // 2 + d], sym)
                    for d in duration_grid(cfg))
        ok_shape = out.shape == (4, L) and out1.shape == (L,)
        check_true(f"{arch} {sym}: output {out.shape} / {out1.shape}", ok_shape)
        check(f"{arch} {sym}: worst mirror error over all {len(duration_grid(cfg))} durations", worst, 1e-12)
        check_true(f"{arch} {sym}: pulse is not trivially constant (std {out.std():.2e})", out.std() > 1e-6)

print("\n3. Physics of the antisymmetry reference")
from qucombrl.simulation.single_spin_rf import sx, sy, sz


def rotation_axis(phase, offset, amp, dt):
    """Unit rotation axis of the exact piecewise-constant propagator."""
    U = np.eye(2, dtype=complex)
    for p in phase:
        h = offset * np.asarray(sz) / 2 + amp * (np.cos(p) * np.asarray(sx) + np.sin(p) * np.asarray(sy)) / 2
        w, v = np.linalg.eigh(h)
        U = (v @ np.diag(np.exp(-1j * w * dt)) @ v.conj().T) @ U
    # U = cos(a/2) - i sin(a/2) n.sigma
    n = np.array([np.trace(U @ s).imag for s in (sx, sy, sz)]) * -0.5
    return n / np.linalg.norm(n)


rabi, dt = 2 * np.pi * 10000, 0.5e-6
rng = np.random.default_rng(0)
first = np.cumsum(rng.normal(0, 0.3, 40))
for center, name, idx in ((PHI, "about Phi = pi/2: axis x-component", 0),
                          (0.0, "about 0: axis y-component", 1)):
    pulse = np.asarray(mirror_pulse(jnp.asarray(first), "anti", center))
    worst = max(abs(rotation_axis(pulse, off * rabi, a * rabi, dt)[idx])
                for off in (-5, -1.3, 0, 2.2, 5) for a in (0.8, 1.0, 1.2))
    check(f"anti {name}, max over offsets and B1", worst, 1e-10)
generic = max(abs(rotation_axis(first, off * rabi, rabi, dt)[0]) for off in (-1.3, 2.2))
check_true(f"a non-mirrored pulse has no such constraint (|n_x| = {generic:.2f})", generic > 1e-3)

print("\n4. Checkpoint round trip (get_wandb_model path)")
cfg = make_config(NetworkSymmetry="anti")
model = get_model("FCEMAModel_2", SimpleNamespace(**cfg))
params = init(model, x)
check_true(f"params nest under the wrapped network: {list(params)}", list(params) == ["base"])
k = params["base"]["SimpleControlNet_0"]["Dense_2"]["kernel"].shape
check_true(f"last layer emits MaxPulseSteps / 2: kernel {k}", k[-1] == 450)
blob = flax.serialization.to_bytes(params)
model2 = get_model("FCEMAModel_2", SimpleNamespace(**cfg))
shape = jax.eval_shape(lambda: model2.init(jax.random.PRNGKey(0), jnp.ones((1, 4)), False))
restored = flax.serialization.from_bytes(shape["params"], blob)
check("restored model reproduces the output",
      float(jnp.max(jnp.abs(model.apply({"params": params}, x, False)
                            - model2.apply({"params": restored}, x, False)))), 0.0)
cfg_free = make_config(NetworkSymmetry=None)
check_true("NetworkSymmetry None: plain model, as before",
           type(get_model("FCEMAModel_2", SimpleNamespace(**cfg_free))).__name__ == "FCEMAModel_2")

print("\n5. Refused configs")
check_raises("unknown symmetry 'even'",
             lambda: validate_network_symmetry(make_config(NetworkSymmetry="even"), [10]))
check_raises("Alignment left",
             lambda: validate_network_symmetry(make_config(Alignment="left"), [10]))
bad = make_config(MinTrainingDuration=15, MaxTrainingDuration=895)
check_raises("odd gaps (durations 15, 25, ...)",
             lambda: validate_network_symmetry(bad, duration_grid(bad)))
check_raises("odd MaxPulseSteps",
             lambda: validate_network_symmetry(make_config(MaxPulseSteps=901), [11]))
check_raises("MultiChannelFC",
             lambda: get_model("MultiChannelFC", SimpleNamespace(**make_config(NChannels=2))))
check_raises("MaximalLengthNetwork != MaxPulseSteps / 2",
             lambda: get_model("FCEMAModel_2", SimpleNamespace(**dict(make_config(), MaximalLengthNetwork=900))))
validate_network_symmetry(make_config(), duration_grid(make_config()))
check_true("default grid 10..900 step 10, 900 steps: accepted", True)

print("\n6. main.start end to end")
import qucombrl.main as main_module

sys.argv = sys.argv[:1]
for sym in ("symm", "anti"):
    try:
        main_module.start(raw_config(
            NetworkSymmetry=sym, HiddenLayers=[16], MaxPulseSteps=100, MaxTrainingDuration=100,
            MaxTrainingStepsInitial=20, MaxTrainingStepsFineTuning=5, AlphaRampSteps=5,
            WandbLogginInterval=10, WandbSavingInterval=10_000, OffsetPoints=5))
        check_true(f"main.start {sym}: phase 1 and fine tuning ran", True)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check_true(f"main.start {sym} ran ({type(e).__name__}: {e})", False)

print()
if FAILURES:
    print(f"{len(FAILURES)} check(s) failed:")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("All checks passed.")
