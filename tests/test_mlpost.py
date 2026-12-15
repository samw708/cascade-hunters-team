"""Checks on the ML-posterior path that need no trained model."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ch_team import synth, mlpost


def test_encode_places_columns_on_canonical_grid():
    gate = np.arange(-30.0, 31.0)                       # 61 columns, 1 V apart
    didv = np.tile(np.arange(1, 62, dtype=float), (len(synth.BIAS), 1))
    x, m = synth.encode(didv, synth.BIAS, gate)
    assert x.shape == (188, 101) and m.sum() == 61
    assert m[20] and m[80] and not m[19] and not m[81]  # -30 V -> col 20, +30 V -> col 80
    assert np.allclose(x[:, m].mean(0), 1.0)          # unit-mean columns


def test_decode_maximises_near_hit_mass_not_argmax():
    lab = synth.labels()
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(len(lab), 0.1), size=50)
    point, sigma, _, mass = mlpost.decode(np.log(p))
    for i in range(len(p)):                             # brute force over every candidate grid point
        best = max(p[i][(np.abs(lab[:, 0] - t) <= 0.021) & (np.abs(lab[:, 1] - e) <= 1.0001)
                        & (np.abs(lab[:, 2] - w) < 1e-6)].sum()
                   for t in np.unique(lab[:, 0]) for e in np.unique(lab[:, 1]) for w in np.unique(lab[:, 2]))
        assert best - mlpost.MODE_SLACK - 1e-9 <= mass[i] <= best + 1e-9
    assert (sigma >= mlpost.SIGMA_FLOOR).all()


def test_decode_centres_confident_posterior_on_mode():
    lab = synth.labels()
    k = 40
    p = np.full(len(lab), 0.005 / (len(lab) - 1))
    p[k] = 0.995
    point, *_ = mlpost.decode(np.log(p)[None])
    assert np.allclose(point[0], lab[k])


def test_net_shapes_and_mask_invariance():
    net = mlpost.Net().eval()
    x = torch.randn(2, 188, 101)
    m = torch.zeros(2, 101, dtype=torch.bool)
    m[:, 10:90] = True
    lg, ax = net(x, m)
    assert lg.shape == (2, 86) and ax.shape == (2, 5)
    x2 = x.clone()
    x2[:, :, :10] = 99.0                                # absent columns must not matter
    assert torch.allclose(net(x2, m)[0], lg, atol=1e-5)
