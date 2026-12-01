import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

# -------------------------------------------------------
# Helper: Sinc Function & Pauli Matrices
# -------------------------------------------------------
def Sinc(x):
    return np.where(x == 0, 1.0, np.sin(x) / x)

sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)

def robust_fidelity(amp_list, phi_list, dt,
                    Omega_max, deltas, dOmegas, 
                    phi_target, Theta_target, RotAngle_target,
                    deltas_in_rads=False, n_jobs=None, fidelity_measures = "phase_sensitive"):

    NOff = len(deltas)
    NAmp = len(dOmegas)
    Dim = NOff * NAmp

    # 1. Target Gate
    nx = np.sin(Theta_target) * np.cos(phi_target)
    ny = np.sin(Theta_target) * np.sin(phi_target)
    nz = np.cos(Theta_target)
    UT = expm(-1j * (nx*sx + ny*sy + nz*sz) / 2 * RotAngle_target)
    AT = UT[0, 0]
    BT = UT[1, 0]

    # 2. Grid — match GRAPE/JAX exactly
    if deltas_in_rads:
        OffsetTab = deltas
    else:
        OffsetTab = 2 * np.pi * deltas

    AmpTab_line = np.linspace(1 + dOmegas[0], 1 + dOmegas[-1], NAmp) * Omega_max

    OffGrid, AmpGrid = np.meshgrid(OffsetTab, AmpTab_line, indexing='ij')
    OffTab = OffGrid.ravel()
    AmpTab = AmpGrid.ravel()

    # Spinor init
    A = np.ones(Dim, dtype=complex)
    B = np.zeros(Dim, dtype=complex)
    expphi = np.exp(1j * phi_list)

    # 3. Propagation
    for n in range(len(phi_list)):
        Omega = np.sqrt(OffTab**2 + AmpTab**2)
        alpha = np.cos(Omega * dt / 2) - 1j * (dt / 2) * OffTab * Sinc(Omega * dt / 2)
        betaSb = -1j * (dt / 2) * AmpTab * Sinc(Omega * dt / 2)
        An = alpha * A - np.conj(expphi[n] * betaSb) * B
        Bn = (expphi[n] * betaSb) * A + np.conj(alpha) * B
        A, B = An, Bn

    if fidelity_measures == "phase_sensitive":
        F_array = np.real(np.conj(A) * AT + np.conj(B) * BT)  # global phase sensitive
        J = 1 - (1 / Dim) * np.sum(F_array)
        Favg = 1 - J
        Fmap = F_array.reshape(NOff, NAmp)
        return Favg, Fmap
    
    elif fidelity_measures == "phase_insensitive":
        F_array = np.real(np.conj(A) * AT + np.conj(B) * BT)**2
        J = 1 - (1 / Dim) * np.sum(F_array)
        Favg = 1 - J
        Fmap = F_array.reshape(NOff, NAmp)
        return Favg, Fmap
    
    elif fidelity_measures == "rot":
        F_array = np.real(np.conj(A) * AT + np.conj(B) * BT)
        F_array = 1/3*(4*F_array**2-1)
        J = 1 - (1 / Dim) * np.sum(F_array)
        Favg = 1 - J
        Fmap = F_array.reshape(NOff, NAmp)
        return Favg, Fmap


def plot_robustness_2d(phases, amps, dt, Omega_max, RotAngle, OffsetMax, AmpDevMax,
                       NOff=201, NAmp=51, Phi=np.pi/2, Theta=np.pi/2,
                       title=None, ax=None, vmin=None, vmax=None,
                       cmap='inferno_r', log_plot=False):

    # Build grids in rad/s directly — no Hz round-trip
    deltas = np.linspace(-OffsetMax, OffsetMax, NOff) * Omega_max
    dOmegas = np.linspace(-AmpDevMax, AmpDevMax, NAmp)

    Favg, Fmap = robust_fidelity(
        amp_list=amps / Omega_max * 100,    # ← uses function argument
        phi_list=phases,                     # ← uses function argument
        dt=dt,
        Omega_max=Omega_max,
        deltas=deltas,
        dOmegas=dOmegas,
        phi_target=Phi,
        Theta_target=Theta,
        RotAngle_target=RotAngle,
        deltas_in_rads=True,                 # ← already in rad/s
    )

    if log_plot:
        infidelity = np.log10(np.clip(1 - Fmap, 1e-10, None))
    else:
        infidelity = 1 - Fmap
    

    if ax is None:
        fig, ax = plt.subplots(figsize=(3.375, 3.375 * 0.8))

    im = ax.imshow(
        infidelity.T,
        aspect='auto', origin='lower',
        extent=[-(OffsetMax * Omega_max)/(2*np.pi*1e3),
                 (OffsetMax * Omega_max)/(2*np.pi*1e3),
                dOmegas[0] * 100, dOmegas[-1] * 100],
        cmap=cmap, vmin=vmin, vmax=vmax,
    )
    ax.set_xlabel('Offset (kHz)')
    ax.set_ylabel('Amplitude error (%)')
    if title:
        ax.set_title(title, fontsize=9)
    if log_plot:
        plt.colorbar(im, ax=ax, label=r'$\log_{10}(1 - F)$')
    else:
        plt.colorbar(im, ax=ax, label=r'$(1 - F)$')

    return Favg, Fmap, ax