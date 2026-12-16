"""Item-7 study for the physics matcher (ch_team.inference @ c/inference 2f9d2a4): r*-tempered beta
for real-data sigma (negative result, NOT in the library), no-fit coverage, infer_diagnostics on real panels.
Logged in docs/log_ml_posterior.md (2026-12-16).

Run against C's matcher, e.g. from a c/inference checkout:
    PYTHONPATH=<c/inference>/src python scripts/c_tempering_study.py r0|offgrid|real|notest|diag

  r0      median best-correlation r* on 120 fresh synthetic hard items (seed 4545) -> R_STAR_REF
  offgrid Samuel's entry-32 off-grid protocol (Delta=0.04 arms + full-library controls), temper off vs on
  real    real panels, free and pinned axes, temper off vs on
  notest  Task 2 test items on which no axis setting scores (would raise NoFitError)
  diag    infer_diagnostics (r_star, at_bound) on real panels, free and pinned
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import LEVELS, PROFILES, Grid, make_pseudo, params_for

import ch_team.inference as ci
from ch_team import harness

R_STAR_REF = 0.981   # output of `r0` (median; p10 0.954, p90 0.995), measured before any real-data run
PIN = dict(dv_rel_tol=0.01, vcnp_tol=0.5)   # as validate_c_v2.py `real`
PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a"),
          ("wong2020", "ext4b"), ("oh2021", "fig1d")]
FULL = ci.theory_index()
M = None


def tempered_beta(beta, r_star, r_ref=R_STAR_REF):
    """beta * min(1, g(r*)/g(r_ref)), g(r) = r/(1-r^2): slope in r of the profiled Gaussian
    likelihood -(N/2) log(1-r^2). Never sharpens."""
    g = lambda r: max(r, 0.0) / (1.0 - min(r, 0.999999) ** 2)
    return float(beta * min(1.0, g(r_star) / g(r_ref)))


def r_star(terms):
    return max(float(np.max(c)) for _, _, c in terms) if terms else float("nan")


def decode(m, ba, terms, temper):
    """(Prediction, r*, beta_eff) from precomputed terms; tempering applied here, not in the library."""
    rs = r_star(terms)
    beta = tempered_beta(m.beta, rs) if temper else m.beta
    return m._prediction_from_terms(ba, terms, beta=beta)[0], rs, beta


# ---- r0 -------------------------------------------------------------------------------------------
def _rstar_item(pe):
    return r_star(ci._get_matcher()._compute_marginal_terms(pe)[1])


def cmd_r0():
    items, ans = harness.make_synth_split(n_per_cell=30, seed=4545, levels=("hard",))
    assert not any("panel_meta" in pe for pe in items.values())
    pids = sorted(items)
    with ProcessPoolExecutor(6) as ex:
        rs = np.array(list(ex.map(_rstar_item, [items[p] for p in pids], chunksize=4)))
    print("n", len(rs), "nan", int(np.isnan(rs).sum()))
    print("median r*", np.nanmedian(rs), "p10", np.nanpercentile(rs, 10), "p90", np.nanpercentile(rs, 90),
          "min", np.nanmin(rs))
    for prof in ("noisy-tip", "warm-broad", "miscalibrated", "mixed"):
        m = [rs[i] for i, p in enumerate(pids) if ans[p]["profile"] == prof]
        print(prof, round(float(np.median(m)), 4))


# ---- offgrid --------------------------------------------------------------------------------------
def _draw(names, per_cell, seed):
    """As a_offgrid_synth.draw: 3 levels x 4 profiles x per_cell items."""
    grid, out = Grid.like("wong2020-low"), []
    for li, lev in enumerate(("easy", "medium", "hard")):
        for pi, prof in enumerate(("miscalibrated", "mixed", "noisy-tip", "warm-broad")):
            rng = np.random.default_rng(seed + 101 * li + 17 * pi)
            for _ in range(per_cell):
                name = names[rng.integers(len(names))]
                p = params_for(PROFILES[prof], LEVELS[lev], rng, jitter=(0.7, 1.3))
                pe = make_pseudo(ch.load_theory(name), p, grid, rng, max_nu_gap=0.151, noise=True)
                out.append(({k: pe[k] for k in ("bias", "gate", "didv", "current")}, name))
    return out


def _init_restricted(lo, hi):
    """Worker: matcher whose library keeps only theta in [lo, hi]."""
    global M
    ci.theory_index = lambda: [r for r in FULL if lo - 1e-9 <= float(r["theta"]) <= hi + 1e-9]
    M = ci.CascadeMatcher()


def _offgrid_item(item):
    pe, _ = item
    ba, terms = M._compute_marginal_terms(pe)
    out = []
    for t in (False, True):
        p, _, beta = decode(M, ba, terms, t)
        out.append((p.theta, p.theta_sigma, p.eps, p.eps_sigma, p.w0w1, max(p.posterior.values()), beta))
    return out


def cmd_offgrid():
    idx = {r["name"]: r for r in FULL}
    arms = [("top d0.04", 1.10, 9901, (1.00, 1.06)), ("bottom d0.04", 1.00, 9951, (1.04, 1.10)),
            ("control top (full lib)", 1.10, 9901, (1.00, 1.10)),
            ("control bottom (full lib)", 1.00, 9951, (1.00, 1.10))]
    print("| arm | temper | theta 2s cover | med s_theta | med max_p | med beta_eff | near-hit | eps 2s cover |")
    print("|---|---|---|---|---|---|---|---|")
    for lab, th, seed, (lo, hi) in arms:
        items = _draw([n for n, r in idx.items() if np.isclose(r["theta"], th)], 4, seed)
        with ProcessPoolExecutor(6, initializer=_init_restricted, initargs=(lo, hi)) as ex:
            res = list(ex.map(_offgrid_item, items, chunksize=2))
        tru = np.array([[idx[n]["theta"], idx[n]["eps"], idx[n]["w0w1"]] for _, n in items], float)
        for k, t in enumerate((False, True)):
            a = np.array([r[k] for r in res])
            cov = np.mean(np.abs(a[:, 0] - tru[:, 0]) <= 2 * a[:, 1])
            ecov = np.mean(np.abs(a[:, 2] - tru[:, 1]) <= 2 * a[:, 3])
            near = np.mean((np.abs(a[:, 0] - tru[:, 0]) <= 0.021) & (np.abs(a[:, 2] - tru[:, 1]) <= 1.0001)
                           & (np.abs(a[:, 4] - tru[:, 2]) < 1e-6))
            print(f"| {lab} | {t} | {cov:.3f} | {np.median(a[:, 1]):.4f} | {np.median(a[:, 5]):.3f} | "
                  f"{np.median(a[:, 6]):.1f} | {near:.3f} | {ecov:.3f} |")


# ---- real / diag ----------------------------------------------------------------------------------
def _panels():
    for ds, pan in PANELS:
        try:
            yield ds, pan, ch.load_experiment(ds, pan)
        except Exception as err:
            print(f"| {ds}/{pan} | load failed: {type(err).__name__}: {err} |")


def cmd_real():
    m = ci._get_matcher()
    print("| panel | axes | temper | theta | s_theta | eps | s_eps | w | max_p | r* | beta_eff | auth | 2s covers |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, pan, e in _panels():
        auth = e["panel_meta"].get("twist_angle_deg")
        for lab, kw in (("free", {}), ("pinned", PIN)):
            try:
                ba, terms = m._compute_marginal_terms(e, **kw)
            except ci.NoFitError as err:
                print(f"| {ds}/{pan} | {lab} | NO FIT: {err} |"); continue
            if not terms:
                print(f"| {ds}/{pan} | {lab} | NO FIT (empty terms -> infer raises NoFitError) |"); continue
            for t in (False, True):
                p, rs, beta = decode(m, ba, terms, t)
                cov = "-" if auth is None else ("yes" if abs(p.theta - float(auth)) <= 2 * p.theta_sigma else "no")
                print(f"| {ds}/{pan} | {lab} | {t} | {p.theta:.2f} | {p.theta_sigma:.4f} | {p.eps:.0f} | "
                      f"{p.eps_sigma:.2f} | {p.w0w1:.1f} | {max(p.posterior.values()):.3f} | {rs:.3f} | {beta:.1f} | "
                      f"{auth} | {cov} |")


def cmd_diag():
    for ds, pan, e in _panels():
        for lab, kw in (("free", {}), ("pinned", PIN)):
            try:
                p, _, d = ci.infer_diagnostics(e, **kw)
                print(ds, pan, lab, f"theta {p.theta:.2f}", f"r* {d['r_star']:.3f}", d["at_bound"])
            except ci.NoFitError as err:
                print(ds, pan, lab, "NoFitError:", err)


def _n_terms(pid):
    return pid, len(ci._get_matcher()._compute_marginal_terms(ch.load_pseudo(pid, "test"))[1])


def cmd_notest():
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(_n_terms, ch.pseudo_ids("test"), chunksize=4))
    print("test items with empty terms:", [p for p, n in res if n == 0], "of", len(res))


if __name__ == "__main__":
    cmds = dict(r0=cmd_r0, offgrid=cmd_offgrid, real=cmd_real, notest=cmd_notest, diag=cmd_diag)
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()
