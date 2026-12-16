"""Unit and contract tests for Role C inference and submission utilities."""
import csv
import numpy as np
import pytest

from cascade_hunters.io import theory_index, load_theory, load_experiment
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from ch_team.interfaces import Prediction
from ch_team.inference import infer, predict, tolerance_point_estimate, write_submission


def test_tolerance_point_estimate_bridges_bimodal():
    idx = theory_index()
    p = np.zeros(len(idx), dtype=float)
    hits = 0
    for i, r in enumerate(idx):
        if abs(r["theta"] - 1.02) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6:
            p[i] = 0.5
            hits += 1
        elif abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6:
            p[i] = 0.5
            hits += 1
    assert hits == 2
    theta_hat, eps_hat, w_hat = tolerance_point_estimate(p, idx)
    assert theta_hat == pytest.approx(1.04)
    assert eps_hat == pytest.approx(6.0)
    assert w_hat == pytest.approx(0.8)


def test_tolerance_point_estimate_stays_on_confident_mode():
    idx = theory_index()
    p = np.zeros(len(idx), dtype=float)
    i_mode = next(
        i for i, r in enumerate(idx)
        if abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 4.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6
    )
    i_nbr = next(
        i for i, r in enumerate(idx)
        if abs(r["theta"] - 1.06) < 1e-6 and abs(r["eps"] - 6.0) < 1e-6 and abs(r["w0w1"] - 0.8) < 1e-6
    )
    p[i_mode] = 0.992
    p[i_nbr] = 0.008
    theta_hat, eps_hat, w_hat = tolerance_point_estimate(p, idx)
    assert theta_hat == pytest.approx(1.06)
    assert eps_hat == pytest.approx(4.0)
    assert w_hat == pytest.approx(0.8)


def test_predict_contract_and_hard_miscalibrated():
    idx = theory_index()
    r = next(row for row in idx if row["name"] == "th1.06_xi10_eps6")
    rng = np.random.default_rng(12345)
    params = params_for(PROFILES["miscalibrated"], LEVELS["hard"], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(r["name"]), params, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)

    pred = predict(pe)
    assert isinstance(pred, Prediction)
    assert pred.posterior is not None
    assert len(pred.posterior) == len(idx) == 86
    assert sum(pred.posterior.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(np.isfinite(v) and v > 0 for v in (pred.theta_sigma, pred.eps_sigma, pred.w0w1_sigma))

    row = pred.row("pe_0001")
    assert set(row) == {"id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"}

    # Should achieve a near-hit on this hard miscalibrated item
    assert abs(pred.theta - r["theta"]) <= 0.021
    assert abs(pred.eps - r["eps"]) <= 1.0001
    assert pred.w0w1 == pytest.approx(r["w0w1"])


def test_write_submission_columns(tmp_path):
    rows = [
        Prediction(1.06, 6.0, 0.8, 0.01, 0.4, 0.01).row("pe_0001"),
        Prediction(1.04, 7.0, 0.9, 0.01, 0.5, 0.01).row("pe_0002"),
    ]
    out = write_submission(rows, tmp_path / "sub.csv")
    with open(out, newline="") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 2
    assert list(reader[0].keys()) == ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]


def test_predict_handles_narrow_real_experiment():
    exp = load_experiment("oh2021", "fig1c")
    pred = predict(exp)
    assert isinstance(pred, Prediction)
    assert pred.posterior is not None
    assert len(pred.posterior) == 86
    assert sum(pred.posterior.values()) == pytest.approx(1.0, abs=1e-6)
    assert np.isfinite(pred.theta) and np.isfinite(pred.eps) and np.isfinite(pred.w0w1)


def test_predict_handles_hard_warm_broad_th110():
    idx = theory_index()
    r = next(row for row in idx if row["name"] == "th1.10_xi10_eps10")
    rng = np.random.default_rng(777)
    params = params_for(PROFILES["warm-broad"], LEVELS["hard"], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(r["name"]), params, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)

    pred = predict(pe)
    assert abs(pred.theta - r["theta"]) <= 0.021
    assert abs(pred.eps - r["eps"]) <= 1.0001
    assert pred.w0w1 == pytest.approx(r["w0w1"])


def test_infer_pinned_axes_respects_bounds_on_real_data():
    exp = load_experiment("wong2020", "fig1c_low_res")
    cal = exp["panel_meta"]["gate_to_filling"]
    dv0, vc0 = cal["V_per_nu"], cal["V_g_cnp"]
    pred, ax = infer(exp, dv_rel_tol=0.01, vcnp_tol=0.5)
    assert isinstance(pred, Prediction)
    assert abs(ax.dv_per_nu - dv0) <= 0.01 * dv0 + 1e-6
    assert abs(ax.v_cnp - vc0) <= 0.5 + 1e-6


def test_no_fit_raises_instead_of_fake_answer():
    from ch_team.inference import NoFitError
    rng = np.random.default_rng(5)
    r = theory_index()[0]
    pe = make_pseudo(load_theory(r["name"]), params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
                     Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
    keep = np.abs(np.asarray(pe["gate"])) < 4.0                # ~0.8 nu of gate: too narrow to score
    narrow = dict(pe, gate=np.asarray(pe["gate"])[keep], didv=np.asarray(pe["didv"])[:, keep])
    one_col = dict(pe, gate=np.asarray(pe["gate"])[:1], didv=np.asarray(pe["didv"])[:, :1])
    for bad in (narrow, one_col):
        with pytest.raises(NoFitError):
            predict(bad)


def test_infer_diagnostics_contract():
    from ch_team.inference import infer_diagnostics
    rng = np.random.default_rng(11)
    rows = theory_index()
    for theta, edge in ((1.04, False), (1.10, True)):
        r = next(r for r in rows if abs(r["theta"] - theta) < 1e-6 and r["eps"] == 7)
        pe = make_pseudo(load_theory(r["name"]), params_for(PROFILES["noisy-tip"], LEVELS["easy"], rng),
                         Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
        pred, ax, diag = infer_diagnostics(pe)
        assert pred == infer(pe)[0]
        assert 0.9 < diag["r_star"] <= 1.0                     # clean synthetic: near-perfect template match
        assert ("theta" in diag["at_bound"]) == edge            # grid-edge answer is flagged, interior is not
