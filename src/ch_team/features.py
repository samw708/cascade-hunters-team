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


def band_energy_per_column(didv, bias):
    """For each column (one filling nu), the energy in mV where the map is brightest.

    didv (n_bias, n_gate), bias (n_bias,) -> (n_gate,). First draft: takes the single brightest
    row, so a column holding two bands reports only the brighter one.
    """
    didv = np.asarray(didv)
    brightest_row = np.argmax(didv, axis=0)      # row index of the max in every column
    return np.asarray(bias)[brightest_row]       # row index -> energy in mV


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
