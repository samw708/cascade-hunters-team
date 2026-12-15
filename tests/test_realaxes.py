"""realaxes: the nu = +-4 band-insulator dips give the gate map without templates.

The organisers' pseudo-experiments are clipped at nu = +-4, so they cannot exercise this path; these
tests build toy maps with zero-bias gaps at known gate voltages instead.
"""
import numpy as np
from ch_team.realaxes import fit_gate_axis


def toy(v_cnp=1.0, dv=9.5, c_nl=0.0, gate=(-50, 50), n_gate=201, gap_nu=0.12, cnp_depth=0.3):
    bias = np.linspace(-75, 75, 151)
    g = np.linspace(*gate, n_gate)
    # invert V_g = v_cnp + nu dv + c_nl nu^2 for nu
    if c_nl:
        nu = (-dv + np.sqrt(dv * dv + 4 * c_nl * (g - v_cnp))) / (2 * c_nl)
    else:
        nu = (g - v_cnp) / dv
    D = np.ones((len(bias), len(g)))
    zb = np.abs(bias) <= 3
    for edge in (-4.0, 4.0):                                    # band-insulator gaps
        D[np.ix_(zb, np.abs(nu - edge) < gap_nu)] = 0.01
    D[np.ix_(zb, np.abs(nu) < 0.15)] = cnp_depth                # semimetallic CNP
    return dict(bias=bias, gate=g, didv=D)


def test_recovers_lever_arm_and_cnp():
    a = fit_gate_axis(toy(v_cnp=1.0, dv=9.5))
    assert a.verdict == "supported"
    assert abs(a.dv_per_nu - 9.5) < 0.05 and abs(a.v_cnp - 1.0) < 0.3


def test_quadratic_term_cancels_in_lever_arm():
    a = fit_gate_axis(toy(v_cnp=0.0, dv=9.5, c_nl=0.1))
    assert abs(a.dv_per_nu - 9.5) < 0.05                       # dv exact despite c_nl
    assert abs(a.v_cnp - 1.6) < 0.3                            # v_cnp absorbs 16 c_nl, as documented


def test_descending_gate_axis():
    m = toy()
    m["gate"], m["didv"] = m["gate"][::-1], m["didv"][:, ::-1]
    assert abs(fit_gate_axis(m).dv_per_nu - 9.5) < 0.05


def test_refuses_one_sided_scan():
    a = fit_gate_axis(toy(gate=(-50, 2)))
    assert a.verdict == "refused" and a.dv_per_nu is None


def test_refuses_map_without_contrast():
    m = toy()
    m["didv"] = m["didv"] * 0 + 1e-4
    m["didv"][np.abs(m["bias"]) > 3] = 1.0                     # gapped everywhere at zero bias
    assert fit_gate_axis(m).verdict == "refused"
