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


def _peaks(column, rel_height=0.15, prominence=0.1):
    """Row indices of the visible bands in one column (brightness scaled to max 1)."""
    from scipy.signal import find_peaks
    c = np.clip(column, 0, None)
    c = c / max(c.max(), 1e-300)
    rows, _ = find_peaks(c, height=rel_height, prominence=prominence)
    return rows


def _follow(didv, bias, col, energy, step, lo, hi):
    """Follow a branch column by column (col += step) while a peak exists in [energy+lo, energy+hi].
    Returns the last column where the branch was still visible."""
    last = col
    while 0 <= col + step < didv.shape[1]:
        rows = _peaks(didv[:, col + step])
        e = bias[rows]
        ok = (e >= energy + lo) & (e <= energy + hi)
        if not ok.any():
            break
        col += step
        energy = e[ok][np.argmin(np.abs(e[ok] - energy))]
        last = col
    return last


def find_resets(didv, bias, nu, min_jump=15.0, max_slide=10.0, up_tol=3.0):
    """Resets: where the band jumps back up. Rule chosen in log B-5.

    1. Track the band (band_energy_per_column, method="track").
    2. Every upward step > min_jump mV between columns j and j+1 is one reset.
    3. Branches can overlap (old one fading below while the new one enters above), so the
       switch column is ambiguous. Measure both ends instead:
         onset = first column where the NEW branch is visible (followed backwards from j+1)
         fade  = last column where the OLD branch is visible (followed forwards from j)
       and place the reset at the midpoint of onset and fade.
    With no overlap, onset = j+1 and fade = j, so the reset sits between the two columns.

    Returns a list of dicts: nu, onset_nu, fade_nu, width (fade - onset, >= 0 when overlapping),
    jump_mV (new minus old energy at the switch), switch_nu (where the tracker switched).
    """
    didv, bias, nu = np.asarray(didv, float), np.asarray(bias, float), np.asarray(nu, float)
    e = band_energy_per_column(didv, bias)
    out = []
    for j in np.where(np.diff(e) > min_jump)[0]:
        # new branch, walking left: energy goes UP by 0..max_slide per column (small dips allowed)
        onset = _follow(didv, bias, j + 1, e[j + 1], -1, -up_tol, max_slide)
        # old branch, walking right: energy goes DOWN by 0..max_slide per column
        fade = _follow(didv, bias, j, e[j], +1, -max_slide, up_tol)
        out.append(dict(nu=(nu[onset] + nu[fade]) / 2, onset_nu=nu[onset], fade_nu=nu[fade],
                        width=nu[fade] - nu[onset], jump_mV=e[j + 1] - e[j],
                        switch_nu=(nu[j] + nu[j + 1]) / 2))   # B-4 rule, kept for comparison
    return out


def find_pinned_windows(didv, bias, nu, tol=5.0, min_cols=2, min_jump=15.0):
    """Pinned windows: runs of >= min_cols columns where the tracked band is within +-tol mV of 0.

    A window never spans a reset (an upward step > min_jump mV). Rule and tol=5 chosen in log B-6.
    Returns a list of dicts: start_nu, end_nu, width, center_nu, slope (mV per unit nu, from a
    straight-line fit; pinned bands are flatter than sliding ones), n_cols.
    """
    bias, nu = np.asarray(bias, float), np.asarray(nu, float)
    e = band_energy_per_column(didv, bias)
    near = np.abs(e) <= tol
    breaks = set(np.where(np.diff(e) > min_jump)[0] + 1)   # a new run must start after a reset

    out, start = [], None
    for j in range(len(e) + 1):
        inside = j < len(e) and near[j] and not (start is not None and j in breaks)
        if inside and start is None:
            start = j
        elif not inside and start is not None:
            idx = np.arange(start, j)
            if len(idx) >= min_cols:
                slope = np.polyfit(nu[idx], e[idx], 1)[0]
                out.append(dict(start_nu=nu[start], end_nu=nu[j - 1], width=nu[j - 1] - nu[start],
                                center_nu=(nu[start] + nu[j - 1]) / 2, slope=slope, n_cols=len(idx)))
            start = j if (j < len(e) and near[j]) else None
    return out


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
