"""B - cascade features.  OWNER: B.  Nobody else edits this file.

Task 1 asks for pinned windows, resets and branch energies from experiment and theory side by
side; task 2 wants the same numbers as a matching vector that is robust to the distortions A
cannot fully remove. One implementation serves both - that is why this is one person's job.

The output vector must have fixed length and order across every call (C indexes it positionally).
Features must be computable on a real STM map too, not only on a rendered theory cascade, or
task 3 cannot use them.
"""
import numpy as np
from .interfaces import Features


def band_energy_per_column(didv, bias, method="track", reset_cost=0.5, slide_cost=0.03,
                           up_cost=0.1, up_tol=3.0):
    """For each column (one filling nu), the energy in mV of the band. (n_gate,) array.

    didv (n_bias, n_gate), bias (n_bias,) in mV.

    method="argmax": v1 (log B-3), the brightest row per column. Flips between two equally
    bright bands where an old branch fades out while a new one comes in.

    method="track" (default, log B-4): follow ONE band through the columns with dynamic
    programming (Viterbi). The path collects each column's brightness (scaled so every
    column's max is 1) and pays for moving between columns:
      * sliding down by x mV costs slide_cost * x          (the normal sawtooth slope)
      * moving up by x <= up_tol mV costs up_cost * x       (small wiggles / noise)
      * moving up by more than up_tol costs reset_cost      (one reset, any size)
    A flip between two bands needs two expensive moves, a real reset only one, so the path
    switches once instead of flickering.
    """
    didv, bias = np.asarray(didv, float), np.asarray(bias, float)
    if method == "argmax":
        return bias[np.argmax(didv, axis=0)]
    if method != "track":
        raise ValueError(f"unknown method {method!r}")

    # brightness per column, scaled to [0, 1] so dim and bright columns count equally
    b = np.clip(didv, 0, None)
    b = b / np.maximum(b.max(axis=0, keepdims=True), 1e-300)

    # cost[i, k] = price of going from energy bias[i] in one column to bias[k] in the next
    step = bias[None, :] - bias[:, None]                 # >0 means moving up
    cost = np.where(step <= 0, slide_cost * -step,
                    np.where(step <= up_tol, up_cost * step, reset_cost))

    n_bias, n_col = b.shape
    score = b[:, 0].copy()                               # best total ending at each energy
    came_from = np.zeros((n_bias, n_col), dtype=int)
    for j in range(1, n_col):
        options = score[:, None] - cost                  # [from, to]
        came_from[:, j] = np.argmax(options, axis=0)
        score = options[came_from[:, j], np.arange(n_bias)] + b[:, j]

    # walk back from the best end point to recover the path
    rows = np.empty(n_col, dtype=int)
    rows[-1] = np.argmax(score)
    for j in range(n_col - 1, 0, -1):
        rows[j - 1] = came_from[rows[j], j]
    return bias[rows]


def features(didv, bias, nu) -> Features:
    """didv (n_bias, n_gate), bias (n_bias,) in mV, nu (n_gate,) from AxisFit.nu(gate)."""
    raise NotImplementedError("B: extract pinned windows, resets, branch energies")


def from_pseudo(pe, axes=None) -> Features:
    """Convenience: features of a loaded pseudo-experiment under a given AxisFit."""
    from .interfaces import AxisFit
    axes = AxisFit() if axes is None else axes
    return features(pe["didv"], pe["bias"], axes.nu(pe["gate"]))


def from_theory(name, axes=None) -> Features:
    """Features of a grid cascade, rendered through the forward model with no distortion."""
    raise NotImplementedError("B: render a theory cascade and extract the same vector")
