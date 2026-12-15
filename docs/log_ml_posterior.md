# C / ML posterior — log (branch `c/ml-posterior`)

Amortised posterior over the 86 grid cascades: `src/ch_team/synth.py` (labelled items drawn exactly as the
organisers' generator draws dev/test), `src/ch_team/mlpost.py` (model, training, calibration, decoding,
`predict(pe) -> Prediction`). Reproduce everything below with:

```bash
VIRTUAL_ENV=$PWD/.venv uv pip install torch          # not in pyproject.toml yet
python -m ch_team.mlpost train --seed 99 --n 30000 --epochs 6     # pilot, ~5 min on M1 Max (MPS)
python scripts/c_ml_experiments.py                               # calibrate, test CSV, ablation, real data
```

Weights (`data/ml/m99.pt`, 1.4 MB) and `submissions/c_ml_pilot.csv` are not committed.

## Model

Each gate column (one filling) is a token: shared 1D CNN over the 188 bias points (flattened, keeps energy
position) + learned position on the canonical −50…50 V gate grid + 3-layer transformer over present columns
(absent ones masked). Heads: 86-way softmax and the 5 axis nuisances (V_cnp, dV/ν, c_nl, dE0, γ_tip). 360 k
parameters. Pilot: 30 k items (level mix easy/medium/hard 0.2/0.3/0.5), 6 epochs.

Decoding: point = grid point whose near-hit box holds the most posterior mass, but kept on the posterior mode
unless another box beats it by > 0.01. Sigmas = posterior spread about that point (the scorer measures coverage
about the submitted value), floors θ 0.005°, ε 0.25.

## Task 2

| set | easy | medium | hard | score | exact |
|---|---|---|---|---|---|
| baseline, 3000 held-out synthetic (seed 1002) | 0.978 | 0.910 | 0.751 | 0.842 | – |
| ML pilot, same 3000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 |
| ML pilot, dev (organisers' answers, first look) | 1.00 | 1.00 | 1.00 | 1.000 | 60/60 |

The baseline's 0.842 on our synthetic set equals its published test score (0.842), and the gate-width
distribution per level matches test — the synthetic set reproduces the test distribution.
2σ coverage 1.00 on every level.

**Calibration.** Fitting T by NLL on 3000 held-out items ran to the lower bound (0.3): on a near-perfect set
NLL keeps falling as T → 0. Clamped to T ≥ 1 → T = 1.0, sigma scale 0.5 (floors dominate). Changing T from
0.3 to 1 changed 1 of 240 test predictions. Test export: 240 rows, 78 distinct grid points.

## Clip-gate shortcut ablation

`make_pseudo` drops gate columns outside the cascade's ν range, so `gate[0]`/`gate[-1]` encode V_cnp + c_nl·ν_max²
and ν_max·dV/ν. Real maps are not clipped this way. Edge columns cropped at eval time (1500 held-out, T = 0.3):

| crop | easy / medium / hard near | score | exact | hard near: noisy-tip / warm-broad / miscal. / mixed |
|---|---|---|---|---|
| none | 1.000 / 1.000 / 1.000 | 1.000 | 0.999 | 1.00 / 1.00 / 1.00 / 1.00 |
| 2+2 | 0.990 / 0.983 / 0.981 | 0.983 | 0.963 | 0.99 / 1.00 / 0.98 / 0.95 |
| 4+4 | 0.988 / 0.979 / 0.947 | 0.965 | 0.903 | 0.98 / 0.98 / 0.94 / 0.89 |
| left 4 | 1.000 / 1.000 / 0.994 | 0.997 | 0.993 | 1.00 / 1.00 / 0.98 / 0.99 |
| right 4 | 1.000 / 0.996 / 0.992 | 0.995 | 0.966 | 1.00 / 1.00 / 0.99 / 0.97 |
| left 8 | 0.969 / 0.943 / 0.959 | 0.955 | 0.901 | 0.97 / 0.97 / 0.93 / 0.97 |
| right 8 | 1.000 / 0.996 / 0.992 | 0.995 | 0.962 | 1.00 / 1.00 / 0.99 / 0.97 |

Partial reliance: falsifying the endpoints costs up to ~5 points on hard (concentrated in miscalibrated/mixed,
i.e. the gate-calibration cue), but stays far above baseline (0.751). Cropping also removes genuine ν ≈ ±4
information, so this is an upper bound on shortcut reliance.

## Real data — wong2020 / fig1c_low_res (authors: θ = 1.06°, V_cnp = 0.7 ± 0.5 V, dV/ν = 9.48 V)

| input | T | point | max p | entropy (uniform 4.45) | top cascade | |Δθ| vs authors |
|---|---|---|---|---|---|---|
| raw, 101 columns | 0.3 | θ 1.00 ± 0.005, ε 4 ± 0.25, w 0.8 | 0.942 | 0.24 | th1.00 eps4 | 0.060 (outside 2σ) |
| clipped to authors' ν = ±4, 77 col. | 0.3 | θ 1.00 ± 0.005, ε 4 ± 0.25, w 0.8 | 0.881 | 0.37 | th1.00 eps4 | 0.060 (outside 2σ) |
| raw, 101 columns | 1.0 | θ 1.02 ± 0.014, ε 5 ± 0.66, w 0.8 | 0.499 | 1.84 | th1.00 eps4 | 0.040 (outside 2σ) |
| clipped to authors' ν = ±4, 77 col. | 1.0 | θ 1.02 ± 0.014, ε 5 ± 0.77, w 0.8 | 0.453 | 2.08 | th1.00 eps4 | 0.040 (outside 2σ) |

Aux axis head (T-independent): raw V_cnp +0.37, dV/ν 9.46; clipped V_cnp +0.52, dV/ν 9.39 — both consistent
with the authors' calibration within their stated ±0.5 V reading accuracy.

**Reading.** The instrument part transfers; the physics part does not. The posterior's top cascade is the corner
of the grid (lowest θ, lowest ε) — mass piling onto the prior boundary is the signature of misspecification
(IPT theory and/or the generator's measurement model vs a real device), not of noise. In the organiser's
vocabulary: θ from this model on real data is *biased*, not *imprecise*. At T = 0.3 it was confidently wrong;
at T = 1 it is less confident but still excludes the authors' value at 2σ.

## Open

- Ensemble (3–5 seeds) skipped: task 2 already at 1.000 on held-out and dev.
- oh2021 (same device as wong2020) not yet run — the consistency check for task 3.
