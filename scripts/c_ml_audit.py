"""Audit of the c/inference physics matcher vs the ML posterior (log entry 2026-12-15, audit).

Steps (outputs in data/audit/, gitignored):
  disputed   ML top-5 on the test maps where physics and ML disagree
  gen        480 hard synthetic maps: 4 disputed cascades x 4 profiles x 30, seed [3001, c, p, j]
  ml         ML predictions on those maps
  phys       physics predictions on those maps   } need c/inference's ch_team.inference:
  dvscan     physics on real data vs the dv bound }   ../cascade-hunters-team/.venv/bin/python scripts/c_ml_audit.py phys
  confusion  per-cascade x profile near/exact + misses, both methods
  real       ML on wong2020 / oh2021 with gate rescaled to 9.5 V/nu, bias-padding control
"""
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import cascade_hunters as ch
from cascade_hunters.io import load_theory, theory_index

OUT = Path(__file__).resolve().parents[1] / "data" / "audit"
NAMES = ["th1.10_xi10_eps10", "th1.00_w0.7_xi10_eps10", "th1.08_w0.9_xi10_eps10", "th1.00_xi10_eps9"]
DISPUTED = ["pe_2523", "pe_3766", "pe_4008", "pe_3664", "pe_0148", "pe_1811", "pe_4407"]


def _summ(p):
    return (p.theta, p.eps, p.w0w1, max(p.posterior, key=p.posterior.get), p.posterior)


def _strip(it):
    return dict(bias=it["bias"], gate=it["gate"], didv=it["didv"])


def disputed():
    from ch_team import mlpost
    for pid in DISPUTED:
        p = mlpost.predict(ch.load_pseudo(pid, "test"))
        top = sorted(p.posterior.items(), key=lambda kv: -kv[1])[:5]
        print(f"{pid} ML -> ({p.theta:.2f}, {p.eps:g}, {p.w0w1:.1f}) sig {p.theta_sigma:.3f}/{p.eps_sigma:.2f} | "
              + " | ".join(f"{k} {v:.3f}" for k, v in top))


def gen():
    from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
    from cascade_hunters._pseudoexp import Grid, make_pseudo
    items = []
    for ci, n in enumerate(NAMES):
        c = load_theory(n)
        for pi, prof in enumerate(PROFILES):
            for j in range(30):
                rng = np.random.default_rng([3001, ci, pi, j])
                p = params_for(PROFILES[prof], LEVELS["hard"], rng, jitter=(0.7, 1.3))
                pe = make_pseudo(c, p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
                items.append(dict(true=n, profile=prof, bias=pe["bias"], gate=pe["gate"], didv=pe["didv"]))
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(items, open(OUT / "items.pkl", "wb"))
    print(len(items), "items")


def ml():
    from ch_team import mlpost
    items = pickle.load(open(OUT / "items.pkl", "rb"))
    pickle.dump([_summ(mlpost.predict(_strip(it))) for it in items], open(OUT / "ml.pkl", "wb"))


def _phys_one(it):
    from ch_team.inference import predict
    return _summ(predict(_strip(it)))


def phys():
    from concurrent.futures import ProcessPoolExecutor
    items = pickle.load(open(OUT / "items.pkl", "rb"))
    with ProcessPoolExecutor(8) as ex:
        pickle.dump(list(ex.map(_phys_one, items, chunksize=4)), open(OUT / "phys.pkl", "wb"))


def confusion():
    idx = {r["name"]: r for r in theory_index()}
    items = pickle.load(open(OUT / "items.pkl", "rb"))
    for tag in ("phys", "ml"):
        out = pickle.load(open(OUT / f"{tag}.pkl", "rb"))
        print(f"== {tag}")
        by = defaultdict(lambda: [0, 0, 0, Counter()])
        miss_maxp, miss_ptrue = [], []
        for it, o in zip(items, out):
            t = idx[it["true"]]
            d = (abs(o[0] - t["theta"]), abs(o[1] - t["eps"]), abs(o[2] - t["w0w1"]))
            near = d[0] <= 0.021 and d[1] <= 1.0001 and d[2] < 1e-6
            b = by[(it["true"], it["profile"])]
            b[0] += 1; b[1] += near; b[2] += max(d) < 1e-6
            if not near:
                b[3][f"({o[0]:.2f},{o[1]:g},{o[2]:.1f}) top={o[3]}"] += 1
            if o[3] != it["true"]:
                miss_maxp.append(max(o[4].values())); miss_ptrue.append(o[4][it["true"]])
        for (n, prof), b in sorted(by.items()):
            print(f"  {n:24s} {prof:13s} near {b[1]}/{b[0]} exact {b[2]}/{b[0]}  misses: {dict(b[3])}")
        if miss_maxp:
            print(f"  top-1 misses n={len(miss_maxp)}: max_p median {np.median(miss_maxp):.3f} min {min(miss_maxp):.3f}; "
                  f"p(true) median {np.median(miss_ptrue):.4f} max {max(miss_ptrue):.3f}")


def dvscan():
    from ch_team.inference import CascadeMatcher
    M = CascadeMatcher()
    orig = CascadeMatcher._nominal_axis_config

    def run(ds, pan, f, vfix=None):
        def cfg(self, pe, gate):
            c, b, s, coarse, d, ov, mc = orig(self, pe, gate)
            b = list(b)
            b[1] = (c[1] * (1 - f), c[1] * (1 + f))
            if vfix is not None:
                b[0] = (c[0] - vfix, c[0] + vfix)
            coarse = np.clip(coarse, [lo for lo, _ in b], [hi for _, hi in b])
            return c, tuple(b), s, coarse, d, ov, mc
        M._nominal_axis_config = cfg.__get__(M)
        pred, ax = M.infer(ch.load_experiment(ds, pan))
        p = pred.posterior
        top = sorted(p, key=p.get, reverse=True)[:3]
        print(f"{ds}/{pan} dv±{f:.0%} vcnp±{vfix}: theta {pred.theta:.2f}±{pred.theta_sigma:.3f} eps {pred.eps:g} "
              f"w {pred.w0w1} | dv {ax.dv_per_nu:.3f} vcnp {ax.v_cnp:+.2f} | top " + ", ".join(f"{k} {p[k]:.2f}" for k in top))

    for ds, pan in [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c")]:
        pm = ch.load_experiment(ds, pan)["panel_meta"]
        print(ds, pan, "authors theta", pm["twist_angle_deg"], "cal", pm["gate_to_filling"])
        for f in (0.01, 0.05, 0.10, 0.15):
            run(ds, pan, f)
        run(ds, pan, 0.01, vfix=0.5)


def real():
    import torch
    from ch_team import mlpost, synth
    models, c = mlpost.load_models(), mlpost._cal()
    names = [r["name"] for r in synth.index()]

    def run(tag, e, emax=None, fill="clamp"):
        cal = e["panel_meta"]["gate_to_filling"]
        bias, gate, didv = (np.asarray(e[k], float) for k in ("bias", "gate", "didv"))
        if bias[1] < bias[0]:
            bias, didv = bias[::-1], didv[::-1]
        if gate[1] < gate[0]:
            gate, didv = gate[::-1], didv[:, ::-1]
        if emax is not None:
            s = np.abs(bias) <= emax
            bias, didv = bias[s], didv[s]
        k = cal["V_per_nu"] / 9.5
        phys_g = cal["V_g_cnp"] + synth.GATE * k                    # canonical column -> physical gate
        gc = synth.GATE[(phys_g >= gate[0]) & (phys_g <= gate[-1])]
        d = np.stack([np.interp(cal["V_g_cnp"] + gc * k, gate, row) for row in didv])
        # bias outside the measured range: repeat edge values ("clamp") or zero-fill
        pad = dict(left=0.0, right=0.0) if fill == "zero" else {}
        d = np.stack([np.interp(synth.BIAS, bias, col, **pad) for col in d.T], 1)
        x, m = synth.encode(d, synth.BIAS, gc)
        xt, mt = torch.from_numpy(x[None]).to(mlpost.device()), torch.from_numpy(m[None]).to(mlpost.device())
        with torch.no_grad():
            outs = [net(xt, mt) for net in models]
        lp = torch.stack([torch.log_softmax(o[0], -1) for o in outs]).mean(0).cpu().numpy()
        ax = torch.stack([o[1] for o in outs]).mean(0).cpu().numpy()[0] * synth.AXIS_SCALE + synth.AXIS_CENTER
        point, sigma, p, _ = mlpost.decode(lp, c["T"], c["sigma_scale"])
        top = np.argsort(p[0])[::-1][:3]
        ent = float(-(p[0] * np.log(p[0] + 1e-12)).sum())
        print(f"{tag:36s} cols {m.sum():3d}  theta {point[0, 0]:.2f}±{sigma[0, 0]:.3f} eps {point[0, 1]:.0f}±{sigma[0, 1]:.2f} "
              f"w {point[0, 2]:.1f} | maxp {p[0].max():.2f} H {ent:.2f} | V_cnp {cal['V_g_cnp'] + ax[0] * k:+.2f} "
              f"dv {ax[1] * k:.2f} | " + ", ".join(f"{names[i]} {p[0, i]:.2f}" for i in top))

    for ds, pan in [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c")]:
        e = ch.load_experiment(ds, pan)
        print(f"-- {ds}/{pan}: bias {np.min(e['bias']):.1f}..{np.max(e['bias']):.1f} mV, shape {e['didv'].shape}, "
              f"authors {e['panel_meta']['twist_angle_deg']}")
        run(f"{ds} full bias, clamp", e)
        run(f"{ds} bias cut to ±40, clamp", e, emax=40)
        run(f"{ds} bias cut to ±40, zero-fill", e, emax=40, fill="zero")


if __name__ == "__main__":
    for step in sys.argv[1:] or ["disputed", "gen", "ml", "confusion", "real"]:
        globals()[step]()
