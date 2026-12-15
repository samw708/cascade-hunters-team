"""Amortised ML posterior over the 86 grid cascades (C, branch c/ml-posterior).

    python -m ch_team.mlpost train --seed 0 --n 100000 --epochs 12      # one ensemble member -> data/ml/m0.pt
    python -m ch_team.mlpost calibrate                                   # temperature + sigma scale -> data/ml/cal.json
    python -m ch_team.mlpost eval                                        # held-out synthetic scoreboard

Model: each gate column (one filling) is a token. A shared 1D CNN reads the 188-point bias trace of a column
(keeping energy position: flatten, not pool), a learned embedding marks the column's place on the canonical
-50..50 V gate grid, and a small transformer mixes the present columns (absent ones are key-padding-masked).
Heads: 86-way softmax (the posterior) and the 5 axis nuisances (auxiliary, also handed to A for comparison).

Decoding is tolerance-aware: the point estimate is the grid point whose near-hit box (|dtheta| <= 0.02,
|deps| <= 1, same w0w1) holds the most posterior mass. Sigmas are the posterior spread *about that point*
(the scorer measures coverage about the submitted value), times one scale fitted on held-out synthetic data.

Training/calibration/eval use only synthetic sets from ch_team.synth (seeds below); dev is never touched here.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import synth
from .interfaces import Prediction

OUT = Path(__file__).resolve().parents[2] / "data" / "ml"
CAL_SEED, EVAL_SEED = 1001, 1002                 # held-out sets; training seeds are 0..99
HARD_HEAVY = (0.2, 0.3, 0.5)                     # training level mix: the hard tier is 92 % of the headroom
MODE_SLACK = 0.01                                # see decode()
SIGMA_FLOOR = np.array([0.005, 0.25, 0.02])     # theta, eps, w0w1: below the grid step, so exact hits stay covered


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d=96, layers=3, n_cls=86, n_ax=len(synth.AXES)):
        super().__init__()
        self.col = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.GELU(), nn.MaxPool1d(2),       # 188 -> 94
            nn.Conv1d(16, 32, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),      # -> 47
            nn.Conv1d(32, 48, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),      # -> 23
            nn.Flatten(), nn.Linear(48 * 23, d))
        self.pos = nn.Parameter(0.02 * torch.randn(len(synth.GATE), d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.cls = nn.Linear(d, n_cls)
        self.ax = nn.Linear(d, n_ax)

    def forward(self, x, mask):
        """x (B, 188, 101) float, mask (B, 101) bool (True = column present) -> logits (B, 86), axes (B, 5)."""
        B, nb, ng = x.shape
        tok = self.col(x.transpose(1, 2).reshape(B * ng, 1, nb)).reshape(B, ng, -1) + self.pos
        h = self.mix(tok, src_key_padding_mask=~mask)
        m = mask.unsqueeze(-1).float()
        h = self.norm((h * m).sum(1) / m.sum(1).clamp(min=1))
        return self.cls(h), self.ax(h)


def _batches(S, idx, bs, dev):
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        yield (torch.from_numpy(S["x"][j].astype(np.float32)).to(dev), torch.from_numpy(S["mask"][j]).to(dev),
               torch.from_numpy(S["k"][j]).to(dev), torch.from_numpy(S["axes"][j]).to(dev))


@torch.no_grad()
def logits_of(models, S, bs=512):
    """Mean log-probabilities over the ensemble (log of the averaged probabilities), (n, 86) numpy."""
    dev = device()
    out = []
    for xb, mb, _, _ in _batches(S, np.arange(len(S["k"])), bs, dev):
        p = torch.stack([F.softmax(m(xb, mb)[0], -1) for m in models]).mean(0)
        out.append(torch.log(p.clamp(min=1e-12)).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- training
def train(seed=0, n=100_000, epochs=12, bs=256, lr=1e-3, aux_w=0.3, workers=None):
    torch.manual_seed(seed)
    t0 = time.time()
    S = synth.make_set(seed, n, HARD_HEAVY, workers)
    V = synth.make_set(CAL_SEED, 2000, workers=workers)
    print(f"[m{seed}] data {n} + 2000 val in {time.time() - t0:.0f}s", flush=True)
    dev = device()
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for xb, mb, kb, ab in _batches(S, rng.permutation(n), bs, dev):
            lg, ax = net(xb, mb)
            loss = F.cross_entropy(lg, kb) + aux_w * F.smooth_l1_loss(ax, ab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(kb)
        net.eval()
        lp = logits_of([net], V)
        r = evaluate(lp, V)
        print(f"[m{seed}] ep {ep + 1}/{epochs} loss {tot / n:.3f}  val nll {r['nll']:.3f}  near "
              f"e/m/h {r['near'][0]:.3f}/{r['near'][1]:.3f}/{r['near'][2]:.3f}  score {r['score']:.3f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / f"m{seed}.pt")
    return net


def load_models():
    paths = sorted(OUT.glob("m*.pt"))
    if not paths:
        raise FileNotFoundError(f"no models in {OUT}: run  python -m ch_team.mlpost train")
    models = []
    for p in paths:
        m = Net()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        models.append(m.to(device()).eval())
    return models


# ----------------------------------------------------------------------------- decoding + scoring
def _boxes():
    """Candidate answers (every theta x eps x w0w1 on the grid) and their near-hit boxes over the 86 classes."""
    lab = synth.labels()
    th, ep, w = (np.unique(lab[:, i]) for i in range(3))
    cand = np.array([(a, b, c) for a in th for b in ep for c in w])
    inbox = ((np.abs(cand[:, None, 0] - lab[None, :, 0]) <= 0.021) & (np.abs(cand[:, None, 1] - lab[None, :, 1]) <= 1.0001)
             & (np.abs(cand[:, None, 2] - lab[None, :, 2]) < 1e-6))
    return cand, inbox.astype(float)


def decode(logp, T=1.0, sigma_scale=1.0):
    """(n, 86) log-probs -> point (n, 3), sigma (n, 3), probs (n, 86), box mass (n,)."""
    z = logp / T
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    cand, inbox = _boxes()
    mass = p @ inbox.T
    lab = synth.labels()
    exact = (np.abs(cand[:, None] - lab[None]).max(-1) < 1e-6).astype(float)      # candidate == class
    # Max box mass, but keep the box centred on the posterior mode unless another box beats it by > MODE_SLACK:
    # chasing the last ~1 % of neighbour mass trusts the posterior's tail more than its calibration supports.
    mode_c = exact.argmax(0)[p.argmax(1)]            # candidate index of each item's most probable class
    mb = mass.argmax(1)
    rows = np.arange(len(p))
    best = np.where(mass[rows, mb] - mass[rows, mode_c] > MODE_SLACK, mb, mode_c)
    point = cand[best]
    spread = np.sqrt(np.einsum("nk,nkj->nj", p, (lab[None] - point[:, None]) ** 2))
    sigma = np.maximum(sigma_scale * spread, SIGMA_FLOOR)
    return point, sigma, p, mass[np.arange(len(best)), best]


def evaluate(logp, S, T=1.0, sigma_scale=1.0):
    """Scorer-equivalent metrics on an encoded synthetic set (uses its true labels)."""
    point, sigma, p, _ = decode(logp, T, sigma_scale)
    true = synth.labels()[S["k"]]
    d = np.abs(point - true)
    near = (d[:, 0] <= 0.021) & (d[:, 1] <= 1.0001) & (d[:, 2] < 1e-6)
    cover = (d[:, 0] <= 2 * sigma[:, 0] + 1e-9) & (d[:, 1] <= 2 * sigma[:, 1] + 1e-9)
    lv = S["level"]
    per = [near[lv == l].mean() if (lv == l).any() else float("nan") for l in range(3)]
    cov = [cover[lv == l].mean() if (lv == l).any() else float("nan") for l in range(3)]
    score = (per[0] + 2 * per[1] + 3 * per[2]) / 6
    nll = float(-np.log(p[np.arange(len(p)), S["k"]] + 1e-12).mean())
    return dict(near=per, cover=cov, score=score, nll=nll, exact=float((d.max(1) < 1e-6).mean()))


def calibrate(n=3000):
    """Fit the temperature (NLL) and one sigma scale (2-sigma coverage >= 0.95) on the CAL_SEED set."""
    S = synth.make_set(CAL_SEED, n)
    lp = logits_of(load_models(), S)
    # T >= 1: on a near-perfect synthetic set NLL keeps falling as T -> 0 (it hit the old 0.3 floor), and
    # sharpening a posterior that is confidently wrong on real data (wong2020) is the wrong direction.
    Ts = np.exp(np.linspace(0.0, np.log(5), 40))
    T = float(Ts[np.argmin([evaluate(lp, S, t)["nll"] for t in Ts])])
    scales = np.linspace(0.5, 6, 56)
    cov = [np.nanmean(evaluate(lp, S, T, s)["cover"]) for s in scales]
    ok = [s for s, c in zip(scales, cov) if c >= 0.95]
    s = float(ok[0] if ok else scales[-1])
    cal = dict(T=T, sigma_scale=s, n=n, seed=CAL_SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cal.json").write_text(json.dumps(cal, indent=1))
    print("calibration:", cal)
    return cal


def _cal():
    f = OUT / "cal.json"
    return json.loads(f.read_text()) if f.exists() else dict(T=1.0, sigma_scale=1.0)


def eval_heldout(n=3000):
    S = synth.make_set(EVAL_SEED, n)
    lp = logits_of(load_models(), S)
    c = _cal()
    for name, kw in (("raw (T=1, s=1)", {}), ("calibrated", dict(T=c["T"], sigma_scale=c["sigma_scale"]))):
        r = evaluate(lp, S, **kw)
        print(f"{name:16s} near e/m/h {r['near'][0]:.3f}/{r['near'][1]:.3f}/{r['near'][2]:.3f}  score {r['score']:.3f}"
              f"  exact {r['exact']:.3f}  cover2s e/m/h {r['cover'][0]:.2f}/{r['cover'][1]:.2f}/{r['cover'][2]:.2f}"
              f"  nll {r['nll']:.3f}")
    return S, lp


def baseline_heldout(n=3000):
    """The organisers' matcher on the same EVAL_SEED items: the bar on identical data."""
    from cascade_hunters.baseline import Baseline
    B = Baseline()
    near, lv = [], []
    for i in range(n):
        pe, t = synth.render(EVAL_SEED, i)
        p = B.predict(pe["didv"], pe["gate"])
        near.append(abs(p["theta"] - t["theta"]) <= 0.021 and abs(p["eps"] - t["eps"]) <= 1.0001
                    and abs(p["w0w1"] - t["w0w1"]) < 1e-6)
        lv.append(synth.LEVEL_NAMES.index(t["level"]))
    near, lv = np.array(near), np.array(lv)
    per = [near[lv == l].mean() for l in range(3)]
    print(f"baseline         near e/m/h {per[0]:.3f}/{per[1]:.3f}/{per[2]:.3f}  score "
          f"{(per[0] + 2 * per[1] + 3 * per[2]) / 6:.3f}  (n={n})")
    return per


# ----------------------------------------------------------------------------- the contract
_MODELS = None


def predict(pe) -> Prediction:
    """Contract entry point: loaded pseudo-experiment -> Prediction with sigmas and the 86-way posterior."""
    global _MODELS
    if _MODELS is None:
        _MODELS = load_models()
    x, m = synth.encode(pe["didv"], pe["bias"], pe["gate"])
    lp = logits_of(_MODELS, dict(x=x[None], mask=m[None], k=np.zeros(1, np.int64), axes=np.zeros((1, 5), np.float32)))
    c = _cal()
    point, sigma, p, _ = decode(lp, c["T"], c["sigma_scale"])
    names = [r["name"] for r in synth.index()]
    return Prediction(theta=float(point[0, 0]), eps=float(point[0, 1]), w0w1=float(point[0, 2]),
                      theta_sigma=float(sigma[0, 0]), eps_sigma=float(sigma[0, 1]), w0w1_sigma=float(sigma[0, 2]),
                      posterior=dict(zip(names, p[0].tolist())), cascade=names[int(p[0].argmax())])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "calibrate", "eval", "baseline"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    {"train": lambda: train(a.seed, a.n, a.epochs), "calibrate": calibrate, "eval": eval_heldout,
     "baseline": lambda: baseline_heldout(a.n if a.n != 100_000 else 3000)}[a.cmd]()
