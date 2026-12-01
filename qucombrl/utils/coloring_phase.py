import numpy as np

" This colorplot has been taken from Thomas Heydenreich! "


def phase_to_rgb(phase: np.ndarray, periodicity: float = 2*np.pi) -> np.ndarray:
    phase = np.mod(phase, periodicity)
    run = phase / periodicity

    R = np.zeros_like(run)
    G = np.zeros_like(run)
    B = np.zeros_like(run)

    mask = (0 <= run) & (run <= 0.10)
    R[mask] = 1
    G[mask] = 2*run[mask] + 0.1

    mask = (0.10 < run) & (run <= 0.20)
    R[mask] = 1
    G[mask] = 6*run[mask] - 0.3

    mask = (0.20 < run) & (run <= 0.25)
    R[mask] = 1
    G[mask] = 2*run[mask] + 0.5

    mask = (0.25 < run) & (run <= 0.30)
    R[mask] = -2*run[mask] + 1.5
    G[mask] = 1

    mask = (0.30 < run) & (run <= 0.40)
    R[mask] = -6*run[mask] + 2.7
    G[mask] = -3*run[mask] + 1.9

    mask = (0.40 < run) & (run <= 0.45)
    R[mask] = -4*run[mask] + 1.9
    G[mask] = 0.7

    mask = (0.45 < run) & (run <= 0.50)
    R[mask] = -2*run[mask] + 1
    G[mask] = run[mask] + 0.25

    mask = (0.50 < run) & (run <= 0.55)
    G[mask] = -run[mask] + 1.25
    B[mask] = 2*run[mask] - 1

    mask = (0.55 < run) & (run <= 0.70)
    G[mask] = -8*run[mask]/3 + 13/6
    B[mask] = 17*run[mask]/3 - 181/60

    mask = (0.70 < run) & (run <= 0.75)
    G[mask] = 0.3
    B[mask] = run[mask] + 0.25

    mask = (0.75 < run) & (run <= 0.80)
    R[mask] = 2*run[mask] - 1.5
    G[mask] = -2*run[mask] + 1.8
    B[mask] = -run[mask] + 1.75

    mask = (0.80 < run) & (run <= 0.95)
    R[mask] = 16*run[mask]/3 - 25/6
    G[mask] = -2*run[mask]/3 + 11/15
    B[mask] = -17*run[mask]/3 + 329/60

    mask = (0.95 < run) & (run <= 1.00)
    R[mask] = 2*run[mask] - 1
    G[mask] = 0.1
    B[mask] = -2*run[mask] + 2

    c = np.stack([R, G, B], axis=-1)
    return np.clip(c, 0, 1)

