"""D - real samples, solver, repo.  OWNER: D.  Nobody else edits this file.

Task 3 is judged on the argument, not the numbers. The four things the organisers say they
look for, so build the writeup around them:
  1. which cascade features drive the fit (B's parts dict);
  2. consistency - Wong 2020 and Oh 2021 are the same device and must land at the same point;
  3. solver bias - IPT narrows the pinned windows and moves the resets earlier, so check
     against theory/qmc before reading eps off any fit;
  4. the fit reproduces from the spectra alone (hence the public repo).

Fit blind. twist_angle_deg in each experiment meta.json is the *check*, never an input.

Datasets: wong2020, oh2021, choi2021natphys, hu2025, zhang2026, xiao2026 (quantum twisting
microscope), yu2022 (local compressibility). The last two are a different observable - say so
rather than forcing them through the same pipeline. hu2025 is too (optical reflectance of a WSe2
sensor; its own meta says "This is NOT dI/dV") - see D-021.

Vocabulary (plain English):
  pinned window  a range of filling nu where the strongest peak of the spectrum sits at zero
                 energy (|w| < thr meV, searched inside |w| <= 60 meV). Rule copied from the
                 organisers' tbg-ipt/checks/lorenzo_compare.py.
  reset          the filling where a pinned window ends and the peak jumps away from zero.
  verdict        studio-kit-spectro: supported / provisional / refused, with refused split into
                 biased (the model is wrong) and imprecise (the data are too noisy).
"""
import copy
import math
from functools import lru_cache

import numpy as np
import cascade_hunters as ch

SAME_DEVICE = ("wong2020", "oh2021")     # consistency check for task 3
DIFFERENT_OBSERVABLE = ("xiao2026", "yu2022", "hu2025")
FITTED = ("wong2020", "oh2021", "choi2021natphys", "zhang2026")

REFUSED = {
    "xiao2026": "quantum twisting microscope: momentum-resolved tunnelling vs rotation angle, "
                "not a local dI/dV(V_b, V_g) map",
    "yu2022": "scanning single-electron transistor: local compressibility dmu/dn, not dI/dV",
    "hu2025": "optical reflectance contrast dR/R0 of a WSe2 exciton sensor vs photon energy; "
              "a compressibility proxy, not dI/dV (its meta.json says so)",
}

# Both papers call their sample "Device A". Values below are read from each panel_meta (checked
# 2026-12-15; Owner C reported the same numbers independently). They differ in every column, so the
# same-device premise is a hypothesis to test, not an assumption. Angles are post-fit checks only.
DEVICE_A = {
    "wong2020": dict(panel="fig1c_high_res", reported_theta_deg=1.06, V_per_nu=9.48, T_K=6.0,
                     heterostrain_percent=None),
    "oh2021": dict(panel="fig1c", reported_theta_deg=1.13, V_per_nu=12.12, T_K=0.25,
                   heterostrain_percent=0.4),
}
# Owner C's real-data list (wong2020, oh2021, choi2021natphys, zhang2026) matches FITTED, and C
# also leaves hu2025 / xiao2026 / yu2022 out - agreed independently (D-021).

CAVEATS = {
    "all": ["IPT grid is at T = 11.6 K; the real STM data were taken at 0.2-6 K (more thermal "
            "smearing in theory than in experiment).",
            "IPT has no strain and only the symmetric (unordered) phase."],
    "wong2020": ["Fig. 1 (Device A, reported 1.06 deg) and Fig. 3 (Device B, 1.05 deg, 0.2 % "
                 "heterostrain) are different devices."],
    "oh2021": ["Reported 1.13 deg is outside the IPT grid (1.00-1.10 deg) and params.py refuses to "
               "build solver inputs there; 0.4 % heterostrain.",
               "Also labelled 'Device A' like wong2020 Fig. 1, but 12.12 vs 9.48 V per nu and 0.25 vs "
               "~6 K: see DEVICE_A.",
               "dI/dV is in arbitrary units (~30x below the paper's nS scale)."],
    "choi2021natphys": [],
    "zhang2026": ["Planar tunnelling through hBN: spatially averaged over the whole sample, not "
                  "an STM point spectrum on an AA site."],
}

# ----------------------------------------------------------------------------- QMC reference
QMC_REF = "cascade_plot_2"
QMC_POINT = dict(theta=1.05, eps=6.0, w0w1=0.8, T_K=11.6, strain=0.0)
IPT_TWINS = ("th1.04_xi10_eps6", "th1.06_xi10_eps6")   # bracket QMC #2's parameters (D-021)
EPS_GRID = (4, 5, 6, 7, 8, 9, 10)
THETAS = ("1.04", "1.06")
INTERVALS = (0, 1, 2)          # windows inside nu in (0,1), (1,2), (2,3); used for the bias
EDGE_INTERVAL = 3              # nu in (3,4): IPT grid stops at nu_max = 3.8-4.0, reset censored
SINGLE_POINT_NOTE = ("eps_bias is a single-point calibration at (theta ~ 1.05 deg, eps = 6, "
                     "w0/w1 = 0.8, T = 11.6 K, no strain). Applying it to other samples assumes "
                     "the IPT-vs-QMC gap is the same there; that is untested.")

NOT_COMPARABLE = {
    "cascade_plot_1": "different model (8-band, Madrid group), T = 5.8 K",
    "cascade_plot_3": "0.15 % strain with relaxation; IPT grid has no strain",
    "cascade_plot_4/aw_tot_G": "momentum-resolved (Gamma point), 0.15 % strain; not local A",
    "cascade_plot_4/aw_tot_K": "momentum-resolved (K point), 0.15 % strain; not local A",
    "cascade_plot_5": "ordered phase (K-IVC / VP) at 5.8 K; IPT is symmetric phase only",
    "cascade_plot_6": "T = 46.4 K, no peak pinning at all; IPT grid is at 11.6 K",
    "temperature_plot_1": "A(w, T) at fixed nu = -2, not a filling sweep",
    "temperature_plot_2": "A(w, T) at fixed nu = -1.5, not a filling sweep",
    "temperature_plot_3": "A(w, T) at fixed nu = 0, not a filling sweep",
}


def pinned_windows(nu, w, A, thr=4.0, wsearch=60.0):
    """Pinned windows of a spectrum A (n_nu, n_w), nu sorted ascending.

    Each window: dict(start, reset, width, censored). Edges are put halfway between the last
    pinned and the first unpinned point, so grids of different spacing compare fairly (IPT has
    steps of 0.1, QMC #2 of 0.025). censored=True when the window runs into the end of the grid,
    so its reset is unknown.
    """
    nu, w, A = np.asarray(nu, float), np.asarray(w, float), np.asarray(A, float)
    sel = np.abs(w) <= wsearch
    pin = np.abs(w[sel][np.argmax(A[:, sel], axis=1)]) < thr
    out, i, n = [], 0, len(nu)
    while i < n:
        if not pin[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and pin[j + 1]:
            j += 1
        start = nu[i] if i == 0 else 0.5 * (nu[i - 1] + nu[i])
        censored = j == n - 1
        reset = nu[j] if censored else 0.5 * (nu[j] + nu[j + 1])
        out.append(dict(start=float(start), reset=float(reset), width=float(reset - start),
                        censored=bool(censored)))
        i = j + 1
    return out


def by_interval(windows):
    """Window per integer interval k (nu in (k, k+1)); fragments in one interval are merged."""
    out = {}
    for win in windows:
        k = int(math.floor(0.5 * (win["start"] + win["reset"])))
        if k in out:
            o = out[k]
            win = dict(start=min(o["start"], win["start"]), reset=max(o["reset"], win["reset"]),
                       censored=o["censored"] or win["censored"])
            win["width"] = win["reset"] - win["start"]
        out[k] = win
    return out


@lru_cache(None)
def _qmc():
    """QMC #2 as (nu, w, A) for nu >= 0, and the nu < 0 side mirrored onto nu >= 0."""
    d = np.loadtxt(ch.data_dir() / "theory/qmc" / QMC_REF / "aw_tot.dat")
    nu, w = np.unique(d[:, 0]), np.unique(d[:, 1])
    A = d[:, 2].reshape(len(nu), len(w))
    nu = nu - 12.0                                     # file stores occupation = nu + 12
    pos, neg = nu >= 0, nu <= 0
    return ((nu[pos], w, A[pos]),
            (-nu[neg][::-1], -w[::-1], A[neg][::-1, ::-1]))   # A(w, -nu) = A(-w, nu)


@lru_cache(None)
def _ipt(name):
    """IPT cascade, nu >= 0, total spectrum = A_f + A_c (the 12 orbitals, as in lorenzo_compare)."""
    c = ch.load_theory(name, mirror=False)
    return c.nu, c.w, c.Af + c.Ac


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _summary(spectra, thr):
    """Mean width / reset per interval over several spectra (e.g. QMC +/- side, or two thetas)."""
    wins = [by_interval(pinned_windows(*s, thr=thr)) for s in spectra]
    res = {}
    for k in INTERVALS + (EDGE_INTERVAL,):
        got = [wi[k] for wi in wins if k in wi]
        res[k] = dict(width=_mean([g["width"] for g in got]),
                      reset=_mean([None if g["censored"] else g["reset"] for g in got]),
                      n=len(got), censored=any(g["censored"] for g in got))
    return res, wins


def _eps_map(target_width, curve):
    """eps whose IPT mean window width matches target_width; censored if outside the grid."""
    eps = np.array(sorted(curve), float)
    W = np.array([curve[e] for e in sorted(curve)])
    if target_width > W.max() or target_width < W.min():
        edge = float(eps[np.argmax(W)] if target_width > W.max() else eps[np.argmin(W)])
        return None, edge
    # nearest crossing by linear interpolation between neighbouring grid eps
    best = None
    for a, b, wa, wb in zip(eps[:-1], eps[1:], W[:-1], W[1:]):
        if min(wa, wb) <= target_width <= max(wa, wb):
            e = a if wa == wb else a + (target_width - wa) * (b - a) / (wb - wa)
            if best is None or abs(e - QMC_POINT["eps"]) < abs(best - QMC_POINT["eps"]):
                best = float(e)
    return best, None


def _bias_at(thr):
    qmc_pos, qmc_neg = _qmc()
    qsum, qwins = _summary([qmc_pos, qmc_neg], thr)
    isum, _ = _summary([_ipt(n) for n in IPT_TWINS], thr)

    def d(key):
        return {k: (None if isum[k][key] is None or qsum[k][key] is None
                    else round(isum[k][key] - qsum[k][key], 4)) for k in INTERVALS}

    # IPT mean window width (intervals 0-2) as a function of eps, averaged over both thetas
    curve, reset_curve = {}, {}
    for e in EPS_GRID:
        s, _ = _summary([_ipt(f"th{t}_xi10_eps{e}") for t in THETAS], thr)
        curve[e] = _mean([s[k]["width"] for k in INTERVALS])
        reset_curve[e] = _mean([s[k]["reset"] for k in INTERVALS])
    q_width = _mean([qsum[k]["width"] for k in INTERVALS])
    eps_equiv, edge = _eps_map(q_width, curve)

    # imprecision: redo the mapping for each QMC side separately
    side_eps = []
    for wi in qwins:
        side_eps.append(_eps_map(_mean([wi[k]["width"] for k in INTERVALS if k in wi]), curve)[0])
    sigma = (float(np.std(side_eps)) if eps_equiv is not None and None not in side_eps else None)

    slope = float(np.polyfit(list(reset_curve), list(reset_curve.values()), 1)[0])
    return dict(
        threshold_meV=thr,
        windows=dict(qmc_pos=qwins[0], qmc_neg=qwins[1],
                     ipt={n: by_interval(pinned_windows(*_ipt(n), thr=thr)) for n in IPT_TWINS}),
        qmc=qsum, ipt=isum,
        delta_width=d("width"), delta_reset=d("reset"),
        qmc_side_gap_width={k: (None if not (k in qwins[0] and k in qwins[1]) else
                                round(qwins[0][k]["width"] - qwins[1][k]["width"], 4))
                            for k in INTERVALS},
        ipt_width_vs_eps={e: round(v, 4) for e, v in curve.items()},
        ipt_reset_vs_eps={e: round(v, 4) for e, v in reset_curve.items()},
        reset_slope_per_eps=round(slope, 5),
        qmc_mean_width=round(q_width, 4),
        eps_equiv=eps_equiv,
        eps_bias=None if eps_equiv is None else round(eps_equiv - QMC_POINT["eps"], 3),
        eps_bias_sigma=sigma,
        censored=eps_equiv is None,
        censored_at_eps=edge,
        eps_bias_lower_bound=None if edge is None else edge - QMC_POINT["eps"],
    )


def qmc_bias(thresholds=(3.0, 4.0, 5.0), primary=4.0):
    """Compare IPT against CT-QMC on the one like-for-like reference (cascade_plot_2).

    What it measures, at the QMC #2 point (theta ~ 1.05, eps = 6, w0/w1 = 0.8, 11.6 K):
      * pinned windows and resets of QMC #2, from the nu > 0 side and the mirrored nu < 0 side
        (the gap between the two sides is our handle on *imprecision*);
      * the same on the two IPT grid neighbours th1.04/th1.06 at eps = 6 (they agree to one grid
        step, so the solver was not re-run: D-021);
      * delta_width, delta_reset = IPT minus QMC, per interval k (nu in (k, k+1)), k = 0, 1, 2.
        The k = 3 window is reported but excluded: the IPT grid ends at nu = 3.8-4.0;
      * eps_equiv: the eps at which IPT's mean window width equals QMC's. eps_bias = eps_equiv - 6
        is how far an IPT fit would misread eps if nature looked like QMC (*biased*, not noisy).
        If QMC's windows are wider than IPT's at every grid eps, the result is censored:
        eps_equiv = None and eps_bias_lower_bound says how far past the grid edge it lies.
      * reset_slope_per_eps: how much IPT's resets move per unit eps. Near zero means no eps can
        reproduce QMC's resets - that part of the bias cannot be absorbed into eps at all.

    Sign convention: eps_corrected = eps_fit - eps_bias (see correct_eps).

    SCOPE: eps_bias is a single-point calibration at (theta ~ 1.05 deg, eps = 6, w0/w1 = 0.8,
    T = 11.6 K, no strain). Applying it to other samples assumes the IPT-vs-QMC gap is the same
    there; that is untested. The returned dict repeats this under 'scope'.

    Returns a plain dict (interfaces.py untouched). Per D-017 it is for real data (task 3) only.
    """
    runs = {float(t): _bias_at(float(t)) for t in thresholds}
    main = runs[float(primary)]
    return dict(
        reference=f"theory/qmc/{QMC_REF}", reference_point=dict(QMC_POINT),
        ipt_points=list(IPT_TWINS), rule="peak of A_f+A_c within |w|<=60 meV lies within thr of 0",
        **{k: main[k] for k in ("threshold_meV", "windows", "delta_width", "delta_reset",
                                "qmc_side_gap_width", "ipt_width_vs_eps", "ipt_reset_vs_eps",
                                "reset_slope_per_eps", "qmc_mean_width", "eps_equiv", "eps_bias",
                                "eps_bias_sigma", "censored", "censored_at_eps",
                                "eps_bias_lower_bound")},
        threshold_sensitivity={t: dict(eps_equiv=r["eps_equiv"], eps_bias=r["eps_bias"],
                                       censored=r["censored"],
                                       eps_bias_lower_bound=r["eps_bias_lower_bound"],
                                       delta_width=r["delta_width"], delta_reset=r["delta_reset"])
                               for t, r in runs.items()},
        not_comparable=dict(NOT_COMPARABLE),
        scope=SINGLE_POINT_NOTE,
    )


def correct_eps(eps_fit, bias):
    """eps_corrected = eps_fit - eps_bias. None if the bias is censored (no finite correction)."""
    if eps_fit is None or bias.get("eps_bias") is None:
        return None
    return eps_fit - bias["eps_bias"]


# ----------------------------------------------------------------------------- verdicts
EPS_TOL, THETA_TOL = 1.0, 0.02    # the organisers' near-hit tolerances: the scored quantities


def verdicts(pred, bias, theta_check=None, sigmas_trusted=False):
    """studio-kit-spectro verdict per parameter. Thresholds are the scored near-hit tolerances.

    eps   : refused/biased if the QMC bias is censored or |eps_bias| >= 1; else refused/imprecise
            if a *trusted* eps_sigma > 1; else provisional (single-point calibration).
    theta : refused/imprecise if a *trusted* theta_sigma > 0.02; supported if the post-fit check
            against the authors' angle is within 0.02; else provisional.
    w0w1  : provisional - there is no QMC reference at another w0/w1 to test its bias.

    sigmas_trusted=False (the default, and always for real data, D-022): C's sigmas come from
    synthetic-only floors with no solver-bias term, so they are ignored - never used to call a
    real-data fit precise, imprecise or supported.
    """
    note = "" if sigmas_trusted else " (C's sigmas ignored: uncalibrated on real data, D-022)"
    out = {}
    if bias.get("censored") or (bias.get("eps_bias") is not None and abs(bias["eps_bias"]) >= EPS_TOL):
        out["eps"] = dict(verdict="refused", kind="biased",
                          why="IPT pinned windows disagree with CT-QMC beyond the eps tolerance")
    elif pred is None:
        out["eps"] = dict(verdict="pending", kind=None, why="no prediction yet (C.predict)")
    elif sigmas_trusted and pred.eps_sigma is not None and pred.eps_sigma > EPS_TOL:
        out["eps"] = dict(verdict="refused", kind="imprecise", why="eps_sigma > 1")
    else:
        out["eps"] = dict(verdict="provisional", kind=None, why=SINGLE_POINT_NOTE + note)

    if pred is None:
        out["theta"] = dict(verdict="pending", kind=None, why="no prediction yet (C.predict)")
    elif sigmas_trusted and pred.theta_sigma is not None and pred.theta_sigma > THETA_TOL:
        out["theta"] = dict(verdict="refused", kind="imprecise", why="theta_sigma > 0.02 deg")
    elif theta_check is not None and theta_check.get("within_tol"):
        out["theta"] = dict(verdict="supported", kind=None,
                            why="matches authors' angle post-fit" + note)
    else:
        out["theta"] = dict(verdict="provisional", kind=None, why="no independent confirmation" + note)

    out["w0w1"] = (dict(verdict="pending", kind=None, why="no prediction yet (C.predict)")
                   if pred is None else
                   dict(verdict="provisional", kind=None, why="no QMC reference to test w0/w1"))
    return out


# ----------------------------------------------------------------------------- real-data fits
# Panels C's inference has been run on (origin/c/inference d6e6046). Others are opt-in via key=.
VALIDATED_PANELS = {
    "wong2020": ("fig1c_low_res", "fig1c_high_res"),
    "oh2021": ("fig1c",),
    "choi2021natphys": ("fig4a",),
    "zhang2026": ("fig1b",),
}
UNVALIDATED_PANELS = {
    "wong2020": ("fig3a", "fig3b"),    # Device B, 0.2 % heterostrain
    "oh2021": ("fig1d",),
}
# Pinned axes: centred on the authors' gate calibration (panel_meta.gate_to_filling), never on
# twist_angle_deg. Wong's calibration was read off figure ticks (~ +-0.5 V), so pinned is not truth.
PIN = dict(dv_rel_tol=0.01, vcnp_tol=0.5)


def strip_twist(meta):
    """Deep copy of meta with every twist_angle_deg removed - what the fit is allowed to see."""
    if isinstance(meta, dict):
        return {k: strip_twist(v) for k, v in meta.items() if k != "twist_angle_deg"}
    if isinstance(meta, list):
        return [strip_twist(v) for v in meta]
    return copy.deepcopy(meta)


def build_pe(name, panel, e=None):
    """Real panel -> pe dict for C. Calibration goes under pe['panel_meta'] (what C's infer reads;
    without it C silently assumes 9.5 V/nu, D-022) and pe['meta']; twist angle stripped from both."""
    e = ch.load_experiment(name, panel) if e is None else e
    pe = {k: np.asarray(e[k], float) for k in ("bias", "gate", "didv", "current") if k in e}
    pe["panel_meta"] = strip_twist(e["panel_meta"])
    pe["meta"] = strip_twist(dict(e["panel_meta"], dataset=name, panel=panel))
    assert "twist_angle_deg" not in str(pe), "twist angle leaked into the fit input"
    return pe


def _pack(pred, axes):
    if pred is None:
        return None
    out = dict(theta=pred.theta, eps=pred.eps, w0w1=pred.w0w1, cascade=pred.cascade,
               sigmas_uncalibrated=dict(theta=pred.theta_sigma, eps=pred.eps_sigma, w0w1=pred.w0w1_sigma))
    if axes is not None:
        out["axes"] = {k: getattr(axes, k) for k in ("v_cnp", "dv_per_nu", "c_nl", "de0", "gamma_tip")}
    return out


def _run_backend(pe, backend):
    """Free and pinned fits. Uses backend.infer when present, else backend.predict (free only)."""
    fits, preds, status = {}, {}, "fitted"
    try:
        if hasattr(backend, "infer"):
            for mode, kw in (("free", {}), ("pinned", PIN)):
                pred, axes = backend.infer(pe, **kw)
                preds[mode], fits[mode] = pred, _pack(pred, axes)
        else:
            pred = backend.predict(pe)
            preds["free"], fits["free"] = pred, _pack(pred, None)
            fits["pinned"] = None
            status = "fitted (free only: backend has no infer())"
    except NotImplementedError as err:      # C's predict not merged on this branch yet
        return {"free": None, "pinned": None}, {}, f"pending: {err}"
    return fits, preds, status


def _fit_panel(name, panel, bias_info, backend):
    pe = build_pe(name, panel)
    fits, preds, status = _run_backend(pe, backend)
    primary = "pinned" if preds.get("pinned") is not None else "free"
    pred = preds.get(primary)

    # --- only after the fit: read the authors' angle as an independent check
    reported = ch.load_experiment(name, panel)["panel_meta"].get("twist_angle_deg")
    check = None
    if pred is not None and isinstance(reported, (int, float)):
        check = dict(reported=reported, fitted=pred.theta, delta=pred.theta - reported,
                     within_tol=abs(pred.theta - reported) <= THETA_TOL + 1e-3)
    axis_sensitive = None
    if preds.get("free") is not None and preds.get("pinned") is not None:
        f, q = preds["free"], preds["pinned"]
        axis_sensitive = not (abs(f.theta - q.theta) <= THETA_TOL + 1e-3 and abs(f.eps - q.eps) <= EPS_TOL
                              and abs(f.w0w1 - q.w0w1) < 1e-6)
    return dict(status=status, validated=panel in VALIDATED_PANELS.get(name, ()),
                label="validated" if panel in VALIDATED_PANELS.get(name, ()) else "unvalidated",
                fits=fits, primary=primary, prediction=pred, axis_sensitive=axis_sensitive,
                eps_corrected=correct_eps(pred.eps if pred else None, bias_info),
                theta_check=check, sigmas_trusted=False,
                verdicts=verdicts(pred, bias_info, check, sigmas_trusted=False))


def fit_experiment(name, key=None, bias=None, backend=None):
    """Blind fit of one real dataset.

    Returns dict(dataset, status, panels={panel: result}, caveats). Refused datasets return
    status='refused' with the reason and are never pushed through the STM pipeline. Default panels
    are VALIDATED_PANELS[name]; `key` selects any one panel (unvalidated ones are labelled so).
    Each panel reports a free-axis and a pinned-axis fit (PIN); the pinned one is primary (D-022).
    `backend` defaults to ch_team.inference; tests and integration checks can pass another module.
    """
    if name in REFUSED:
        return dict(dataset=name, status="refused",
                    verdict=dict(verdict="refused", kind="different observable",
                                 why=REFUSED[name]), panels={})
    if name not in FITTED:
        raise ValueError(f"unknown dataset {name!r}; expected one of {FITTED + tuple(REFUSED)}")
    if backend is None:
        from . import inference as backend
    bias = qmc_bias() if bias is None else bias
    panels = [key] if key is not None else list(VALIDATED_PANELS[name])
    res = {p: _fit_panel(name, p, bias, backend) for p in panels}
    return dict(dataset=name, status="fitted" if all(r["prediction"] for r in res.values())
                else "pending", panels=res, caveats=CAVEATS["all"] + CAVEATS[name],
                qmc_scope=SINGLE_POINT_NOTE)


def consistency_check(bias=None, backend=None):
    """Wong 2020 Fig. 1c vs Oh 2021 Fig. 1c (pinned-axis fits): same tolerance box?

    Honest framing: the dataset metadata does NOT confirm they are one device (reported 1.06 vs
    1.13 deg, Oh with 0.4 % strain), so a disagreement is a finding, not necessarily a bug.
    """
    bias = qmc_bias() if bias is None else bias
    b = fit_experiment("oh2021", "fig1c", bias, backend)["panels"]["fig1c"]
    pairs = {}
    for wp in VALIDATED_PANELS["wong2020"]:
        a = fit_experiment("wong2020", wp, bias, backend)["panels"][wp]
        pa, pb = a["prediction"], b["prediction"]
        tag = f"wong2020/{wp} vs oh2021/fig1c"
        if pa is None or pb is None:
            pairs[tag] = dict(status="pending")
            continue
        same = (abs(pa.theta - pb.theta) <= THETA_TOL + 1e-3 and abs(pa.eps - pb.eps) <= EPS_TOL
                and abs(pa.w0w1 - pb.w0w1) < 1e-6)
        pairs[tag] = dict(status="consistent" if same else "inconsistent", basis=a["primary"],
                          d_theta=pa.theta - pb.theta, d_eps=pa.eps - pb.eps, d_w0w1=pa.w0w1 - pb.w0w1)
    return dict(pairs=pairs, device_a=DEVICE_A,
                metadata_note='both papers say "Device A", but the metadata differ: 1.06 vs 1.13 deg, '
                "9.48 vs 12.12 V per nu, ~6 K vs 0.25 K, no strain stated vs 0.4 % heterostrain. "
                "The same-device claim is not confirmed; an 'inconsistent' result may be a finding.")
