"""C/ML experiments for the judges: calibration + test export, clip-shortcut ablation, real-data stress test.

    python scripts/c_ml_experiments.py [calibrate] [test] [ablation] [real]     (default: all four)
"""
import sys
import numpy as np
import torch
import cascade_hunters as ch
from ch_team import synth, mlpost, harness
from ch_team.inference import write_submission

PROFILES = synth.PROFILE_NAMES


def _logits(models, items):
    xs, ms = zip(*(synth.encode(pe["didv"], pe["bias"], pe["gate"]) for pe in items))
    S = dict(x=np.stack(xs), mask=np.stack(ms), k=np.zeros(len(xs), np.int64), axes=np.zeros((len(xs), 5), np.float32))
    return mlpost.logits_of(models, S)


def ablation(models, n=1500):
    """Crop edge gate columns at eval time: falsifies the endpoint cue without touching the cascade's middle."""
    items, truth = zip(*(synth.render(mlpost.EVAL_SEED, i) for i in range(n)))
    k = np.array([t["k"] for t in truth])
    lv = np.array([synth.LEVEL_NAMES.index(t["level"]) for t in truth])
    prof = np.array([PROFILES.index(t["profile"]) for t in truth])
    c = mlpost._cal()
    print(f"\n== clip-shortcut ablation (n={n} held-out, EVAL_SEED) ==")
    print("crop            near e/m/h            score  exact  | hard near by profile " + " / ".join(PROFILES))
    for name, lo, hi in [("none", 0, 0), ("2+2", 2, 2), ("4+4", 4, 4), ("left 4", 4, 0), ("right 4", 0, 4),
                         ("left 8", 8, 0), ("right 8", 0, 8)]:
        cut = [dict(pe, gate=pe["gate"][lo:len(pe["gate"]) - hi], didv=pe["didv"][:, lo:pe["didv"].shape[1] - hi])
               for pe in items]
        point, *_ = mlpost.decode(_logits(models, cut), c["T"], c["sigma_scale"])
        d = np.abs(point - synth.labels()[k])
        near = (d[:, 0] <= 0.021) & (d[:, 1] <= 1.0001) & (d[:, 2] < 1e-6)
        per = [near[lv == l].mean() for l in range(3)]
        hp = [near[(lv == 2) & (prof == j)].mean() for j in range(len(PROFILES))]
        print(f"{name:9s}  {per[0]:.3f}/{per[1]:.3f}/{per[2]:.3f}   {(per[0] + 2 * per[1] + 3 * per[2]) / 6:.3f}"
              f"  {(d.max(1) < 1e-6).mean():.3f}  | " + " / ".join(f"{h:.2f}" for h in hp))


def test_export(path="submissions/c_ml_pilot.csv"):
    sub = harness.run(mlpost.predict, "test")
    write_submission(sub.values(), path)
    p = np.array([[float(r["theta"]), float(r["eps"]), float(r["w0w1"])] for r in sub.values()])
    print(f"\n== test export ==\nwrote {path} ({len(sub)} rows); distinct grid points predicted: {len(np.unique(p, axis=0))}")


def real(models):
    e = ch.load_experiment("wong2020", "fig1c_low_res")
    pm = e["panel_meta"]
    cal = pm["gate_to_filling"]
    g = e["gate"]
    names = [r["name"] for r in synth.index()]
    lab = synth.labels()
    c = mlpost._cal()
    print(f"\n== real data: wong2020/fig1c_low_res (authors' theta = {pm['twist_angle_deg']} deg; authors' "
          f"V_cnp = {cal['V_g_cnp']} V, dV/nu = {cal['V_per_nu']} V) ==")
    variants = {"raw 101 columns (unclipped)": np.ones(len(g), bool),
                f"clipped to authors' nu=+-4 [{cal['V_g_nu_minus4']}, {cal['V_g_nu_plus4']}] V":
                    (g >= cal["V_g_nu_minus4"] - 0.5) & (g <= cal["V_g_nu_plus4"] + 0.5)}
    for name, keep in variants.items():
        x, m = synth.encode(e["didv"][:, keep], e["bias"], g[keep])
        xt, mt = torch.from_numpy(x[None]).to(mlpost.device()), torch.from_numpy(m[None]).to(mlpost.device())
        with torch.no_grad():
            outs = [net(xt, mt) for net in models]
        lp = torch.stack([torch.log_softmax(o[0], -1) for o in outs]).mean(0).cpu().numpy()
        ax = torch.stack([o[1] for o in outs]).mean(0).cpu().numpy()[0] * synth.AXIS_SCALE + synth.AXIS_CENTER
        point, sigma, p, mass = mlpost.decode(lp, c["T"], c["sigma_scale"])
        top = np.argsort(p[0])[::-1][:5]
        ent = float(-(p[0] * np.log(p[0] + 1e-12)).sum())
        print(f"\n[{name}]  {m.sum()} columns")
        print(f"  point theta={point[0, 0]:.2f}+-{sigma[0, 0]:.3f}  eps={point[0, 1]:.0f}+-{sigma[0, 1]:.2f}  "
              f"w0w1={point[0, 2]:.1f}   box mass {mass[0]:.3f}   max p {p[0].max():.3f}   entropy {ent:.2f} nats"
              f" (uniform = {np.log(86):.2f})")
        print("  top-5: " + ", ".join(f"{names[i]} {p[0, i]:.3f}" for i in top))
        print("  aux axes: " + ", ".join(f"{a}={v:+.2f}" for a, v in zip(synth.AXES, ax)))
        print(f"  theta check vs authors: |dtheta| = {abs(point[0, 0] - pm['twist_angle_deg']):.3f} deg"
              f" ({'inside' if abs(point[0, 0] - pm['twist_angle_deg']) <= 2 * sigma[0, 0] else 'OUTSIDE'} 2 sigma)")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["calibrate", "test", "ablation", "real"]
    if "calibrate" in todo:
        mlpost.calibrate()
    models = mlpost.load_models()
    if "test" in todo:
        test_export()
    if "ablation" in todo:
        ablation(models)
    if "real" in todo:
        real(models)
