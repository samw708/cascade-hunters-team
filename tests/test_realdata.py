"""Guards on D's real-data module (realdata.py). Owner: D."""
import numpy as np
import pytest
from ch_team import realdata as rd
from ch_team.interfaces import Prediction


def test_eps_correction_sign_convention():
    """If an IPT fit reads eps = 8 on a sample whose true eps is 6, eps_bias = +2 and the
    correction must bring it back: eps_corrected = eps_fit - eps_bias = 6."""
    bias = {"eps_bias": 8.0 - 6.0}
    assert rd.correct_eps(8.0, bias) == pytest.approx(6.0)
    assert rd.correct_eps(5.0, {"eps_bias": -1.5}) == pytest.approx(6.5)
    assert rd.correct_eps(8.0, {"eps_bias": None}) is None      # censored: no finite correction


def test_pinned_windows_toy_spectrum():
    """Peak at w = 0 for nu = 0.3..0.6, at w = 20 meV elsewhere; edges sit halfway between points."""
    nu = np.round(np.arange(0, 1.01, 0.1), 2)
    w = np.linspace(-60, 60, 241)
    A = np.array([np.exp(-((w - (0.0 if 0.3 <= n <= 0.6 else 20.0)) / 2) ** 2) for n in nu])
    (win,) = rd.pinned_windows(nu, w, A)
    assert win["start"] == pytest.approx(0.25) and win["reset"] == pytest.approx(0.65)
    assert win["width"] == pytest.approx(0.4) and not win["censored"]


def test_twist_angle_is_stripped_everywhere():
    meta = {"twist_angle_deg": 1.06, "panels": {"a": {"twist_angle_deg": 1.05, "T": 6}}, "x": [{"twist_angle_deg": 1}]}
    assert "twist_angle_deg" not in str(rd.strip_twist(meta))
    assert meta["twist_angle_deg"] == 1.06                       # original untouched


@pytest.mark.parametrize("name", ["hu2025", "xiao2026", "yu2022"])
def test_different_observables_are_refused(name):
    out = rd.fit_experiment(name)
    assert out["status"] == "refused" and out["panels"] == {}
    assert out["verdict"]["kind"] == "different observable"


def test_censored_bias_refuses_eps_as_biased():
    v = rd.verdicts(Prediction(1.06, 6.0, 0.8), {"censored": True, "eps_bias": None})
    assert v["eps"]["verdict"] == "refused" and v["eps"]["kind"] == "biased"
    v = rd.verdicts(Prediction(1.06, 6.0, 0.8, eps_sigma=2.0), {"censored": False, "eps_bias": 0.2},
                    sigmas_trusted=True)
    assert v["eps"]["kind"] == "imprecise"


def test_real_data_sigmas_are_ignored_by_default():
    """C's real-data sigmas are uncalibrated (D-022): neither a huge nor a tiny sigma may decide a verdict."""
    unbiased = {"censored": False, "eps_bias": 0.2}
    v = rd.verdicts(Prediction(1.06, 6.0, 0.8, theta_sigma=0.5, eps_sigma=2.0), unbiased)
    assert v["eps"]["verdict"] == "provisional" and v["theta"]["verdict"] == "provisional"
    v = rd.verdicts(Prediction(1.06, 6.0, 0.8, theta_sigma=1e-4), unbiased)       # tiny sigma
    assert v["theta"]["verdict"] == "provisional"                                  # not "supported"


def test_qmc_bias_reproduces_the_organisers_claim():
    """IPT windows narrower and resets earlier than CT-QMC #2, by far more than the QMC +/- side gap."""
    b = rd.qmc_bias()
    for k in rd.INTERVALS:
        assert b["delta_width"][k] < 0 and b["delta_reset"][k] < 0
        assert abs(b["delta_width"][k]) > 5 * abs(b["qmc_side_gap_width"][k])
    assert "single-point" in b["scope"] and len(b["not_comparable"]) == 9


# ----------------------------------------------------------------------------- D-022 contract
class _FakeBackend:
    """Stands in for C's inference: records every pe it receives and every infer() kwarg."""
    def __init__(self):
        self.calls = []

    def infer(self, pe, **kw):
        from ch_team.interfaces import AxisFit
        self.calls.append((pe, kw))
        dv = pe["panel_meta"]["gate_to_filling"]["V_per_nu"]
        theta = 1.06 if kw else 1.10                       # pinned vs free differ by 2 tolerance steps
        return Prediction(theta, 6.0, 0.8, theta_sigma=1e-4, eps_sigma=0.1), AxisFit(dv_per_nu=dv)


def test_pe_forwards_stripped_panel_meta():
    pe = rd.build_pe("choi2021natphys", "fig4a")
    assert pe["panel_meta"]["gate_to_filling"]["V_per_nu"] == pytest.approx(1.29, abs=0.01)
    assert "twist_angle_deg" not in str(pe)
    assert {"bias", "gate", "didv", "panel_meta", "meta"} <= set(pe)


def test_default_panels_are_the_validated_ones():
    fake = _FakeBackend()
    out = rd.fit_experiment("wong2020", bias={"censored": True, "eps_bias": None}, backend=fake)
    assert list(out["panels"]) == ["fig1c_low_res", "fig1c_high_res"]
    assert all(r["label"] == "validated" for r in out["panels"].values())
    one = rd.fit_experiment("wong2020", key="fig3a", bias={"censored": True}, backend=fake)
    assert one["panels"]["fig3a"]["label"] == "unvalidated"


def test_free_and_pinned_fits_are_both_reported():
    fake = _FakeBackend()
    r = rd.fit_experiment("oh2021", bias={"censored": True}, backend=fake)["panels"]["fig1c"]
    assert set(r["fits"]) == {"free", "pinned"} and r["primary"] == "pinned"
    assert r["fits"]["free"]["theta"] == 1.10 and r["fits"]["pinned"]["theta"] == 1.06
    assert r["fits"]["pinned"]["axes"]["dv_per_nu"] == pytest.approx(12.12)
    assert r["axis_sensitive"] is True and r["sigmas_trusted"] is False
    assert [kw for _, kw in fake.calls] == [{}, rd.PIN]
    assert all("twist_angle_deg" not in str(pe) for pe, _ in fake.calls)
    assert r["verdicts"]["eps"]["kind"] == "biased"


def test_predict_only_backend_degrades_to_free_fit():
    class PredictOnly:
        def predict(self, pe):
            return Prediction(1.06, 6.0, 0.8)
    r = rd.fit_experiment("zhang2026", bias={"censored": True}, backend=PredictOnly())["panels"]["fig1b"]
    assert r["fits"]["pinned"] is None and r["primary"] == "free" and r["prediction"].theta == 1.06
