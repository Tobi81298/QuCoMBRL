import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial

# Pauli matrices
sx = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
sy = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
sz = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)

SCAN_UNROLL = 4 

def Infidelity(
    phase,
    idx_tocut,
    Rabi,
    T,
    Nt,           # Now a dynamic argument!
    OffsetMax,
    AmpDevMax,
    NOff,
    NAmp,
    RotAngle,
    Theta,
    Phi,
    alignment="center",
):
    # Calculate dt dynamically
    dt = T / Nt

    # --- 1. Grid Construction ---
    offset_vals = jnp.linspace(-OffsetMax, OffsetMax, NOff) * Rabi
    amp_vals = jnp.linspace(1 - AmpDevMax, 1 + AmpDevMax, NAmp) * Rabi
    
    # Reshape for broadcasting (Dim, 1)
    # Using reshape directly is safe for JIT
    OffTab = jnp.repeat(offset_vals, NAmp).reshape(-1, 1)
    AmpTab = jnp.tile(amp_vals, NOff).reshape(-1, 1)
    Dim = NOff * NAmp

    # --- 2. Target Gate ---
    sin_theta = jnp.sin(Theta)
    nx = sin_theta * jnp.cos(Phi)
    ny = sin_theta * jnp.sin(Phi)
    nz = jnp.cos(Theta)

    half_a = RotAngle / 2
    cos_a = jnp.cos(half_a)
    sin_a = jnp.sin(half_a)

    AT = cos_a - 1j * sin_a * nz
    BT = -1j * sin_a * (nx + 1j * ny) 

    # --- 3. Precompute Physics (L2 Cache Friendly) ---
    omega = jnp.sqrt(OffTab**2 + AmpTab**2)
    arg = omega * dt / 2
    
    # Sinc approximation
    # Note: For very small dt, we can sometimes skip the check, but keeping it is safer.
    sinc_term = jnp.where(arg == 0, 1.0, jnp.sin(arg) / arg)
    
    alpha = (jnp.cos(arg) - 1j * dt / 2 * OffTab * sinc_term).ravel()
    betaSb = (-1j * dt / 2 * AmpTab * sinc_term).ravel()

    # --- 4. Inputs & Masking ---
    shift = 0
    # Phase shape drives the loop length, not Nt
    L = phase.shape[0] 
    
    if alignment == "center":
        shift = -(L - idx_tocut) // 2
    elif alignment == "right":
        shift = -(L - idx_tocut)
    
    expphi = jnp.exp(1j * jnp.roll(phase, shift))
    
    # Create mask dynamically
    # This works even if Nt varies
    step_indices = jnp.arange(L)
    active_mask = jnp.where(step_indices < idx_tocut, 1.0, 0.0)

    # --- 5. Scan Loop ---
    A0 = jnp.ones((Dim,), dtype=jnp.complex128)
    B0 = jnp.zeros((Dim,), dtype=jnp.complex128)
    
    scan_inputs = (expphi, active_mask)

    def step(carry, inputs):
        A, B = carry
        expphi_n, active = inputs
        
        term = expphi_n * betaSb
        A_next = alpha * A - jnp.conj(term) * B
        B_next = term * A + jnp.conj(alpha) * B
        
        # Branchless update
        dA = (A_next - A) * active
        dB = (B_next - B) * active
        
        return (A + dA, B + dB), None
    
    # Recompute instead of storing the intermediate states (less memory)
    step = jax.checkpoint(step)
    # Unroll set to 4 to reduce compile time overhead
    (Af, Bf), _ = jax.lax.scan(step, (A0, B0), scan_inputs, unroll=SCAN_UNROLL)

    # --- 6. Final Overlap ---
    overlap = jnp.sum(jnp.real(jnp.conj(Af) * AT + jnp.conj(Bf) * BT))
    J = 1 - (1 / Dim) * overlap
    
    return J


@jax.custom_vjp
def _overlap_reversible(theta, alpha, betaSb, active, AT, BT):
    (A, B), _ = _forward_sweep(theta, alpha, betaSb, active)
    return jnp.sum(jnp.real(jnp.conj(A) * AT + jnp.conj(B) * BT))


def _forward_sweep(theta, alpha, betaSb, active):
    Dim = alpha.shape[0]

    def step(c, x):
        A, B = c
        th, act = x
        t = jnp.exp(1j * th) * betaSb
        An, Bn = alpha * A - jnp.conj(t) * B, t * A + jnp.conj(alpha) * B
        return (A + (An - A) * act, B + (Bn - B) * act), None

    return jax.lax.scan(step, (jnp.ones((Dim,), jnp.complex128), jnp.zeros((Dim,), jnp.complex128)),
                        (theta, active), unroll=SCAN_UNROLL)


def _overlap_reversible_fwd(theta, alpha, betaSb, active, AT, BT):
    (A, B), _ = _forward_sweep(theta, alpha, betaSb, active)
    O = jnp.sum(jnp.real(jnp.conj(A) * AT + jnp.conj(B) * BT))
    return O, (theta, alpha, betaSb, active, AT, BT, A, B)


def _overlap_reversible_bwd(res, g):
    theta, alpha, betaSb, active, AT, BT, A, B = res
    lA = jnp.broadcast_to(AT, A.shape).astype(jnp.complex128)
    lB = jnp.broadcast_to(BT, B.shape).astype(jnp.complex128)

    def step(c, x):                     # runs n = L ... 1
        A, B, lA, lB = c                # psi_n, lambda_n
        th, act = x
        t = jnp.exp(1j * th) * betaSb
        ca, ct = jnp.conj(alpha), jnp.conj(t)
        # psi_{n-1} = U_n^dagger psi_n ; U^dagger = [[conj(a), conj(t)], [-t, a]]
        Ap, Bp = ca * A + ct * B, -t * A + alpha * B
        Ap, Bp = A + (Ap - A) * act, B + (Bp - B) * act
        grad = act * jnp.sum(jnp.real(-1j * t * jnp.conj(Bp) * lA - 1j * ct * jnp.conj(Ap) * lB))
        # lambda_{n-1} = U_n^dagger lambda_n
        lAp, lBp = ca * lA + ct * lB, -t * lA + alpha * lB
        lAp, lBp = lA + (lAp - lA) * act, lB + (lBp - lB) * act
        return (Ap, Bp, lAp, lBp), grad

    _, grads = jax.lax.scan(step, (A, B, lA, lB), (theta, active), reverse=True, unroll=SCAN_UNROLL)
    z = lambda x: jnp.zeros_like(x)
    return (g * grads, z(alpha), z(betaSb), z(active), z(AT), z(BT))


_overlap_reversible.defvjp(_overlap_reversible_fwd, _overlap_reversible_bwd)


def Infidelity_reversible(phase, idx_tocut, Rabi, T, Nt, OffsetMax, AmpDevMax, NOff, NAmp, RotAngle, Theta, Phi,
                          alignment="center"):
    """Drop-in replacement for Infidelity (same arguments, same value) with the reversible backward pass."""
    dt = T / Nt
    offset_vals = jnp.linspace(-OffsetMax, OffsetMax, NOff) * Rabi
    amp_vals = jnp.linspace(1 - AmpDevMax, 1 + AmpDevMax, NAmp) * Rabi
    OffTab = jnp.repeat(offset_vals, NAmp)
    AmpTab = jnp.tile(amp_vals, NOff)
    Dim = NOff * NAmp

    sin_theta = jnp.sin(Theta)
    nx, ny, nz = sin_theta * jnp.cos(Phi), sin_theta * jnp.sin(Phi), jnp.cos(Theta)
    cos_a, sin_a = jnp.cos(RotAngle / 2), jnp.sin(RotAngle / 2)
    AT = cos_a - 1j * sin_a * nz
    BT = -1j * sin_a * (nx + 1j * ny)

    arg = jnp.sqrt(OffTab ** 2 + AmpTab ** 2) * dt / 2
    sinc_term = jnp.where(arg == 0, 1.0, jnp.sin(arg) / arg)
    alpha = jnp.cos(arg) - 1j * dt / 2 * OffTab * sinc_term
    betaSb = -1j * dt / 2 * AmpTab * sinc_term

    L = phase.shape[0]
    shift = 0
    if alignment == "center":
        shift = -(L - idx_tocut) // 2
    elif alignment == "right":
        shift = -(L - idx_tocut)
    theta = jnp.roll(phase, shift)
    active = jnp.where(jnp.arange(L) < idx_tocut, 1.0, 0.0)

    overlap = _overlap_reversible(theta, alpha, betaSb, active, jnp.asarray(AT, jnp.complex128),
                                  jnp.asarray(BT, jnp.complex128))
    return 1 - (1 / Dim) * overlap
