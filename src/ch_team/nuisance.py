"""A - axis / nuisance fitting.  OWNER: A.  Nobody else edits this file.

Why this module is the whole game: the baseline hardcodes nu = V_g / 9.5 with no CNP offset
(cascade_hunters.baseline.DV), while the generator draws
    V_g = V_cnp + nu*dV_per_nu + c_nl*nu^2 ,   spectrum sampled at V - dE0 - gamma_tip*nu
and the generator's own docstring says random noise barely matters while the axis distortions
are what make the task hard. Recover those five numbers per item and the hard tier opens up.

Target: return an AxisFit whose .nu(gate) matches truth['nu_true'] on dev items of the
'miscalibrated' and 'mixed' profiles at level 'hard'.

Suggested order of attack (cheapest first):
  1. V_cnp alone, from the symmetry of the map about charge neutrality - the cascade is
     particle-hole mirrored by construction, so the CNP is where the map is most symmetric.
  2. dV_per_nu from the nu = +-4 band edges (the gate range is built to span nu = -4..4).
  3. dE0 from the bias symmetry at fixed nu; c_nl and gamma_tip last, they are second order.
Fit on the data alone - the nominal calibration in meta.json is the *reported* one, i.e. wrong.
"""
import numpy as np
from .interfaces import AxisFit, NOMINAL_DV


def fit_axes(pe) -> AxisFit:
    """pe: dict(bias, gate, didv, current, meta) -> AxisFit.

    Must stay cheap: C calls it once per item over 240 items, and the forward model renders in
    3.5 ms, so anything up to a few hundred ms per item is fine.
    """
    raise NotImplementedError("A: fit the gate map and bias offset")


def baseline_axes(pe) -> AxisFit:
    """The null: what the baseline assumes. Use as the control in every A/B comparison."""
    return AxisFit(v_cnp=0.0, dv_per_nu=NOMINAL_DV)


# ----------------------------------------------------------------------------- scoring A
def axis_error(fit: AxisFit, item):
    """Error of a fit against a ch_team.simulate.Labelled item.

    `nu_rms` / `nu_max` are the numbers that matter: the theory grid has steps of 0.1 in nu and
    was rendered with max_nu_gap = 0.151, so an error much past ~0.05 puts a column nearer the
    wrong theory point than the right one and the match is lost regardless of how good the
    matcher is. The per-parameter errors are for diagnosing *which* term is off.
    """
    nu = fit.nu(item.pe["gate"])
    d = nu - item.nu_true
    out = dict(nu_rms=float(np.sqrt(np.mean(d ** 2))), nu_max=float(np.max(np.abs(d))))
    for k in ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip"):
        out["d_" + k] = float(getattr(fit, k) - getattr(item.axes, k))
    return out


def axis_report(fit_fn, items):
    """Median nu error of a fitting function over labelled items, against the baseline null."""
    rows = {"fit": [axis_error(fit_fn(i.pe), i) for i in items],
            "baseline": [axis_error(baseline_axes(i.pe), i) for i in items]}
    return {k: dict(nu_rms=float(np.median([r["nu_rms"] for r in v])),
                    nu_max=float(np.median([r["nu_max"] for r in v]))) for k, v in rows.items()}
