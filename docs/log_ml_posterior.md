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

## 2026-12-15 — Audit of the c/inference physics matcher (commit 319399f) vs the ML posterior

Script: `scripts/c_ml_audit.py` (outputs in gitignored `data/audit/`). Physics steps run under the c/inference
checkout so they import its `ch_team.inference`:

```bash
.venv/bin/python scripts/c_ml_audit.py disputed gen ml
../cascade-hunters-team/.venv/bin/python scripts/c_ml_audit.py phys dvscan
.venv/bin/python scripts/c_ml_audit.py confusion real
```

**Decision.** For Task 2, recommend the ML submission over physics or an ensemble. No case was found where
physics is right and ML wrong. Averaging would set physics's confident misses (median max p 0.91) against ML's
0.95–0.99. Physics stays the Task 3 tool (interpretable, pinned-axis option) once it models broadening.

### Test disagreements (all 4 maps are hard level)

The physics/ML split: pe_2523, pe_3766, pe_4008 physics (1.00, 10, 0.7) vs ML (1.10, 10, 0.8); pe_3664 physics
(1.00, 9, 0.8) vs ML (1.08, 10, 0.9). ML top-1 probabilities 0.969 / 0.949 / 0.983 / 0.990. In each pair both
cascades have the same ν_max (th1.10_eps10 and th1.00_w0.7_eps10: 3.9; th1.08_w0.9_eps10 and th1.00_eps9: 4.0),
so the gate-clipping shortcut cannot separate them.

### Targeted hard test

480 maps: the 4 cascades × 4 profiles × 30, level hard, seed `[3001, c, p, j]` (not test or dev). Runtime:
physics 27 s on 8 processes, ML 11 s.

| true cascade | physics near (misses → prediction) | ML near |
|---|---|---|
| th1.10_xi10_eps10 | 97/120: mixed 16/30, warm-broad 21/30, others 30/30 (all → (1.00, 10, 0.7)) | 120/120 |
| th1.08_w0.9_xi10_eps10 | 111/120: mixed 23/30, warm-broad 28/30 (all → (1.00, 9, 0.8)) | 120/120 |
| th1.00_w0.7_xi10_eps10 | 120/120 | 120/120 |
| th1.00_xi10_eps9 | 120/120 | 120/120 |

- The confusion is one-directional: th1.10 is read as th1.00, never the reverse, and ML makes neither mistake.
  So on the 4 test disagreements ML is right.
- Physics loses about 4 of 80 hard test items, about −0.025 overall (hard weight 3/6).
- Physics top-1 misses: n = 33, median max p 0.906 (min 0.686), median p(true) 0.082 (max 0.303). It is
  confident when wrong, and 2σ coverage fails on these.
- Mechanism: misses occur only in warm-broad and mixed, whose nuisances (energy resolution, ν inhomogeneity,
  c weight at tip) are not among the matcher's 5 axes. This is not "a physical near-degeneracy of the grid":
  ML separates the pairs 240/240.

### Other matcher issues (code reading)

- β = 500 was chosen by exact-hit rate. Exact rises steadily with β in their sweep, so this selects sharpness,
  not calibration.
- The axes are fitted to the best-scoring cascade (`corrs.max()`), and the 27-point cloud stays around that fit,
  so rivals are scored at the winner's axes. This is a tempered profile likelihood; the sigmas are not
  calibrated.
- Crop-ablation flatness holds by construction: the templates cover |ν| ≤ 3.7 only, so edge columns are never
  read. This is good for Task 3, but the matcher discards information that is legitimately in the Task 2 data.

### Real data: physics vs the dv bound (`dvscan`)

| panel (authors θ) | dv ±1% | ±5% | ±10% | ±15% (default) | dv ±1% & V_cnp ±0.5 |
|---|---|---|---|---|---|
| wong2020 low_res (1.06) | 1.04 (0.58; 1.06 0.42) | 1.04 | 1.00 (p 0.95, V_cnp +2.41) | 1.08 (p 0.97, dv 10.902 at bound) | 1.04 (0.54; 1.06 0.46) |
| oh2021 fig1c (1.13) | 1.06 (0.87) | 1.02 | 1.02 | 1.02 (dv 12.725, V_cnp +5.47) | 1.04 (0.97) |

- The wong2020 1.08 is an artefact of the bound: θ jumps 1.04 → 1.00 → 1.08 as the bound widens, each time at
  p ≈ 0.95.
- Pinning dv to the authors' calibration gives the best answer (1.04, with 1.06 as runner-up).
- oh2021: the authors' θ = 1.13 is above the grid maximum of 1.10, so no grid method can hit it. The free fit
  puts V_cnp at +5.47 V against the authors' 3.5 V, which the authors check against the ν = ±4 jumps to 0.01 ν.

### Real data: ML (`real`)

The gate is resampled to 9.5 V/ν about the authors' V_cnp. The "clamp" and "zero" rows differ only in how bias
outside the measured range is filled.

| input | θ | ε | max p | entropy | V_cnp / dv (authors) |
|---|---|---|---|---|---|
| wong2020, full ±75 mV | 1.02 ± 0.014 | 5 | 0.50 | 1.84 | +1.08 / 9.44 (0.7 / 9.48) |
| wong2020 cut to ±40, clamp | 1.02 ± 0.015 | 5 | 0.25 | 3.16 | +1.03 / 9.73 |
| wong2020 cut to ±40, zero-fill | 1.08 ± 0.012 | 8 | 0.80 | 1.16 | +0.69 / 9.54 |
| oh2021 (±40 mV), clamp | 1.02 ± 0.018 | 5 | 0.42 | 2.40 | +3.89 / 12.43 (3.5 / 12.12) |
| oh2021 (±40 mV), zero-fill | 1.08 ± 0.013 | 8 | 0.76 | 1.35 | +3.51 / 12.18 |

- On oh2021 the axis head still transfers, but θ depends on the padding rule (1.02 vs 1.08), so θ carries no
  usable information there.
- The two panels agree under each fill rule only because they share the padding artefact.

### Task 3 caveats

- "Same device" for wong2020 and oh2021 is unverified. Each paper calls its sample "Device A" in its own
  numbering, and they differ in temperature (≈6 K vs 0.25 K), θ (1.06 vs 1.13) and dV/ν (9.48 vs 12.12).
  θ² scaling of 9.48 would give 10.8, not 12.12. Do not use agreement between the two as a consistency test.
- New tbg-ipt cascades cannot change Task 2, because test uses only the 86 shipped cascades.
- On real data the bottleneck is axis freedom and preprocessing, not grid density. The one data-backed grid gap
  is θ > 1.10 (oh2021).
