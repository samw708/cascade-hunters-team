"""Synthetic labelled pseudo-experiments for the ML posterior (C, branch c/ml-posterior).

Items are drawn exactly the way the organisers' generator draws dev/test (cascade_hunters._pseudo_set.main):
uniform cascade, profile, params_for(PROFILES[profile], LEVELS[level], rng, jitter=(0.7, 1.3)),
make_pseudo(..., Grid.like("wong2020-low"), rng, max_nu_gap=0.151). Every item is a pure function of
(seed, i), so a set is reproducible from two integers and nothing is ever written to disk.

Representation (`encode`): all 188 bias points (hard bias offset + tip gating shift peaks by up to ~5 meV, so
nothing is cropped) x the canonical 101-column gate grid -50..50 V (step 1 V, the grid make_pseudo clips from),
each present column normalised to unit mean |dI/dV|, absent columns zero with mask False.

NOTE - the clipping leak. make_pseudo drops gate columns whose true filling is outside the cascade's computed
nu range [-nu_max, nu_max], and nu_max is 3.7-4.0 depending on the cascade (unconverged top points). So
gate[0] and gate[-1] encode V_cnp + c_nl*nu_max^2 (midpoint) and nu_max*dV_per_nu (half-width) to +-0.5 V.
Placing columns on the canonical grid with a mask hands that to the model. It is a property of the task-2
generator, not of real STM data: it will not transfer to task 3 (real maps are not clipped this way).
"""
import os
from functools import lru_cache
import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS

GATE = np.arange(-50.0, 50.0 + 0.5, 1.0)          # canonical gate grid (101), make_pseudo's wong2020-low grid
BIAS = Grid.like("wong2020-low").bias              # 188 points, -75 .. 74.6 mV
LEVEL_NAMES = tuple(LEVELS)                        # easy, medium, hard
PROFILE_NAMES = tuple(PROFILES)                    # noisy-tip, warm-broad, miscalibrated, mixed
AXES = ("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip")
AXIS_CENTER = np.array([0.0, 9.5, 0.0, 0.0, 0.0])
AXIS_SCALE = np.array([1.0, 0.5, 0.1, 1.0, 1.0])   # ~hard-level magnitudes, so the aux targets are O(1)


@lru_cache(None)
def index():
    """The 86 grid cascades in a fixed order; class k of the model is index()[k]."""
    return tuple(ch.theory_index())


def labels():
    """(86, 3) array of theta, eps, w0w1 in class order."""
    return np.array([[r["theta"], r["eps"], r["w0w1"]] for r in index()])


@lru_cache(None)
def _cascade(k):
    return ch.load_theory(index()[k]["name"])


def render(seed, i, level_p=(1 / 3, 1 / 3, 1 / 3)):
    """Item i of the set `seed`: (pe dict like ch.load_pseudo, truth dict). Deterministic."""
    rng = np.random.default_rng([seed, i])
    k = int(rng.integers(len(index())))
    level = LEVEL_NAMES[rng.choice(3, p=level_p)]
    prof = PROFILE_NAMES[rng.integers(len(PROFILE_NAMES))]
    p = params_for(PROFILES[prof], LEVELS[level], rng, jitter=(0.7, 1.3))
    pe = make_pseudo(_cascade(k), p, Grid.like("wong2020-low"), rng, max_nu_gap=0.151)
    truth = dict(k=k, level=level, profile=prof, axes=np.array([p[a] for a in AXES]), **{
        n: index()[k][n] for n in ("theta", "eps", "w0w1")})
    return dict(bias=pe["bias"], gate=pe["gate"], didv=pe["didv"]), truth


def encode(didv, bias, gate):
    """(n_bias, n_gate) map -> x (188, 101) float32, mask (101,) bool, on the canonical grids."""
    didv = np.asarray(didv, float)
    bias = np.asarray(bias, float)
    if len(bias) != len(BIAS) or not np.allclose(bias, BIAS, atol=1e-3):
        didv = np.stack([np.interp(BIAS, bias, c) for c in didv.T], 1)
    col = np.rint(np.asarray(gate, float) - GATE[0]).astype(int)
    ok = (col >= 0) & (col < len(GATE))
    x = np.zeros((len(BIAS), len(GATE)), np.float32)
    m = np.zeros(len(GATE), bool)
    d = didv[:, ok]
    d = d / (np.abs(d).mean(0, keepdims=True) + 1e-12)   # removes setpoint scale, column jitter, tip glitches
    x[:, col[ok]] = np.clip(d, -2.0, 10.0)
    m[col[ok]] = True
    return x, m


def _encode_item(args):
    seed, i, level_p = args
    pe, t = render(seed, i, level_p)
    x, m = encode(pe["didv"], pe["bias"], pe["gate"])
    return x.astype(np.float16), m, t["k"], (t["axes"] - AXIS_CENTER) / AXIS_SCALE, LEVEL_NAMES.index(t["level"])


def make_set(seed, n, level_p=(1 / 3, 1 / 3, 1 / 3), workers=None):
    """n encoded items in RAM: dict(x (n,188,101) f16, mask (n,101), k (n,), axes (n,5) scaled, level (n,))."""
    from multiprocessing import get_context
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    X = np.zeros((n, len(BIAS), len(GATE)), np.float16)
    M = np.zeros((n, len(GATE)), bool)
    K = np.zeros(n, np.int64)
    A = np.zeros((n, len(AXES)), np.float32)
    L = np.zeros(n, np.int64)
    jobs = [(seed, i, tuple(level_p)) for i in range(n)]
    with get_context("spawn").Pool(workers) as pool:
        for i, (x, m, k, a, l) in enumerate(pool.imap(_encode_item, jobs, chunksize=64)):
            X[i], M[i], K[i], A[i], L[i] = x, m, k, a, l
    return dict(x=X, mask=M, k=K, axes=A, level=L)
