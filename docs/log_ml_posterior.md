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

## 2026-12-16 (Day 2) — physics matcher: explicit no-fit + r*-tempered σ (prototype, uncommitted)

Worktree `cascade-hunters-c-honest`, branch `c/inference-honest` from origin/c/inference d6e6046. Diff touches
only `src/ch_team/inference.py` (+63/−10) and `tests/test_inference.py` (+22). Nothing committed or pushed.

### Decision 7a — `NoFitError` instead of a silent uniform guess

- **Decision.** `CascadeMatcher.infer` raises `NoFitError(ValueError)` when no axis setting leaves enough valid
  gate columns to score any cascade. `predict()` (Task 2 path) keeps the uniform fallback so a CSV row is always
  written.
- **Why.** Before this, oh2021 fig1d returned a uniform posterior that looked like an answer. The caller could not
  tell it from a real fit.
- **If wrong.** Undo by catching `NoFitError` in the caller. Test output is unaffected (0/240 test items take the
  no-fit path).
- **Follow-up for D.** `realdata._run_backend` catches only `NotImplementedError`, so it must also catch `NoFitError`.
- **Known edge case, still there.** If the gate has only 1 column, the code fails with `IndexError` at
  `inference.py:375` (`gate[1]`) before it reaches the no-fit check. A gate cut to |V| < 1.0 V triggers this.

### Decision 7b — temper β by best correlation r* (real data only)

- **Formula.** `β_eff = β · min(1, g(r*)/g(r_ref))`, with `g(r) = r/(1−r²)`.
  - `r_ref = R_STAR_REF = 0.981` is the median r* on 120 fresh synthetic hard items
    (`make_synth_split(n_per_cell=30, seed=4545, levels=("hard",))`). The other percentiles were p10 0.954,
    p90 0.995 and min 0.932.
  - r_ref was measured before any real-data run (`scripts/c_tempering_study.py r0`).
- **When it switches on.** Only if `"panel_meta" in pe`. Test and dev items carry no `panel_meta`, and the real
  experiments do, so the two are cleanly separable.
- **Checks.**
  - pytest: 19 passed.
  - `make_submission --split test`: byte-identical to `c_physics_v2.csv`.

### Real panels, temper off → on

| panel (authors θ) | axes | θ | σθ | max_p | r* | β_eff | 2σ covers authors |
|---|---|---|---|---|---|---|---|
| wong fig1c_low_res (1.06) | free | 1.08 → 1.02 | 0.0095 → 0.043 | 0.98 → 0.016 | 0.24 | 2.4 | no → yes |
| wong fig1c_low_res | pinned | 1.06 → 1.08 | 0.012 → 0.046 | 0.69 → 0.015 | 0.20 | 2.0 | yes → yes |
| oh fig1c (1.13) | free | 1.08 → 1.08 | 0.005 → 0.047 | — | 0.37 | 4.1 | no → yes |
| oh fig1c | pinned | 1.08 → 1.08 | 0.005 → 0.047 | 0.999 → 0.017 | 0.32 | 3.4 | no → yes |
| choi fig4a (1.06) | free | 1.06 → 1.08 | 0.020 → 0.046 | 0.92 → 0.028 | 0.43 | 5.0 | yes → yes |
| oh fig1d | free/pinned | NO FIT → NoFitError | | | | | |

- **Verdict: over-correction.**
  - At real r* (0.2–0.44), β_eff of 2–5 almost flattens the posterior over 86 cascades (max_p ≈ 0.02).
  - σθ ≈ 0.046 is basically the spread of the grid itself. The coverage "yes" results are therefore trivial.
  - The point estimates move by noise (1.06 → 1.08), and w drifts to 0.8.
- **Likely cause.** The profile likelihood ignores the different N_eff (pixel count and correlation) of real maps.
- wong2020 ext4b is not in the HF cache, so it was not measured.

### Off-grid synthetic, Samuel's protocol

- Library filtered via `ci.theory_index`. 48 items per arm; seeds 9901 (top) and 9951 (bottom).
- Script `scripts/c_tempering_study.py offgrid`.

| arm | temper | θ 2σ cover | med σθ | med max_p | med β_eff | ε cover |
|---|---|---|---|---|---|---|
| top Δ0.04 | off | 0.000 | 0.0100 | 0.889 | 250 | 0.688 |
| top Δ0.04 | on | 0.000 | 0.0168 | 0.450 | 64 | 0.917 |
| bottom Δ0.04 | off | 0.021 | 0.0053 | 0.992 | 250 | 0.792 |
| bottom Δ0.04 | on | 0.062 | 0.0198 | 0.631 | 43 | 0.979 |
| control top (full lib) | off/on | 1.000 / 1.000 | 0.005 | 1.0 / 1.0 | 250 / 186 | 1.0 |
| control bottom (full lib) | off/on | 1.000 / 1.000 | 0.005 | 0.999 / 0.984 | 250 / 170 | 1.0 |

- Tempering does not fix θ coverage off-grid. The roughly 0.07° error is a bias past the edge of the grid, and
  no posterior width over the grid can reach beyond that edge.
- It does improve ε coverage and lower max_p.
- In-grid controls are unharmed.

### Status / open options (for review with Gemini, nothing shipped)

1. Take the point estimate from the untempered posterior and use tempering only for σ.
2. Add an explicit σ_model (≈ 0.03–0.04°, calibrated on the off-grid synthetic arms), plus an r*-based
   "outside model" flag. Samuel's log 33 gives r* an AUC of 0.96–0.99 at Δ ≥ 0.04.
3. Make tempering opt-in only (default off) and simply report r*.

- **Current lean.** Ship 7a. For 7b, choose option 3 or option 1+2.
- **Task 3 caveat.** Do not cite tempered real-data coverage as evidence of calibration, because it is trivial.

### 2026-12-16 — item 7 revised after Gemini review (c/inference-honest, uncommitted)

- Tempering removed from inference.py entirely (no `temper`, no `tempered_beta`, no `R_STAR_REF`). Negative result stands as recorded above; it is reproducible without library code via `_prediction_from_terms(..., beta=beta_eff)`.
- `predict(pe)` is now `infer(pe)[0]`: raises NoFitError instead of a silent uniform fallback (0/240 test items hit it; regenerated test CSV byte-identical to c_physics_v2.csv).
- 1-gate/1-bias-column maps raise NoFitError before the old IndexError.
- `self.last_diag` (mutable state on the lru_cached singleton; harness.run_items uses threads) replaced by public `infer_diagnostics(pe, ...) -> (pred, axes, dict(r_star))`.
- Rejected from the review: the claim that D's `else: backend.predict(pe)` would silently fake oh2021/fig1d. That branch only runs for backends without `infer`; C has `infer`, so D just needs to catch NoFitError in `_run_backend`.
- Not built: an `in_model_domain` threshold (every real map sits at r* 0.2–0.44, far below every synthetic map, so reporting r* already says it).
- pytest 18 passed.

### 2026-12-16 — infer_diagnostics gains at_bound (after Gemini's second review)

- `diag["at_bound"]`: theta/eps/w0w1 whose point estimate sits on the library grid edge (θ 1.00/1.10, ε 4/10, w0/w1 0.7/0.9), plus fitted axes within 1% of their active search range of a bound (same threshold as a_sample_table.py's hand-coded 2.45/2.5 and 0.98·tol). Bounds come from `_nominal_axis_config`, so free/pinned tolerances are respected.
- Real panels (`scripts/c_tempering_study.py diag`): wong fig1c_low_res free θ 1.08 r* 0.239 [eps, w0w1, dv_per_nu]; pinned θ 1.06 r* 0.197 [eps, w0w1, gamma_tip]; oh fig1c free θ 1.08 r* 0.366 [w0w1, gamma_tip]; pinned θ 1.08 r* 0.316 [w0w1, gamma_tip].
- Caveat: oh fig1c (authors' θ 1.13, off-grid) answers 1.08, so θ is NOT flagged at_bound. A grid-edge θ flag does not detect off-grid samples; r* does (0.32 vs ≥0.85 synthetic).
- Verified Gemini's (e): θ library span is 1.00–1.10 in 0.02 steps (6 values).
- pytest 19 passed (new test_infer_diagnostics_contract: interior θ 1.04 not flagged, θ 1.10 flagged, r* > 0.9 on clean synthetic).

### 2026-12-16 — item-7 scripts committed (scripts/c_tempering_study.py)

- The four throwaway scripts behind today's item-7 entries are now one committed script, `scripts/c_tempering_study.py` with subcommands `r0 | offgrid | real | notest | diag`. Script paths in the entries above were updated in place to point at it (the only edit to earlier entries; numbers untouched).
- Tempering no longer exists in the library, so the script defines `tempered_beta` and `R_STAR_REF = 0.981` itself and decodes via `_prediction_from_terms(best_alpha, terms, beta=beta_eff)`.
- Rerun against c/inference @ 2f9d2a4 (`PYTHONPATH=<c/inference>/src`): every number in the entries above reproduced exactly (r0 median 0.9813, p10 0.954, p90 0.995, min 0.932; real-panel table; off-grid table; 0/240 test items with empty terms; oh2021/fig1d raises NoFitError free and pinned).
- New from the rerun: choi2021natphys/fig4a diag: free θ 1.06, r* 0.426, at_bound [w0w1]; pinned θ 1.06, r* 0.437, at_bound [w0w1, gamma_tip]. wong2020/ext4b is still not in the HF cache.
- c/ml-posterior is a read-only cross-check / audit branch. It is not meant to be merged into main; the submission comes from c/inference.

## 2026-12-16 (Day 2, afternoon) — J1 feature-ablation audit, merge checks, D-042

Audit and review work only. Nothing on this branch changed apart from this log. The work itself landed on main
through other branches (see the PRs below).

### J1 ablation: B's boxes (`docs/b_ablation_boxes.csv`, `scripts/b_ablation_boxes.py`)

- **d82985c (72 rows).** I checked two bugs that Gemini reported, and both were real:
  - 5 far_branch boxes span 0 mV, because `runs(np.abs(e) > FAR)` merges sign flips into one box.
  - 4 resets are wider than 1 ν (wong high #0 is 3.04 ν; oh #2 is 3.12 ν).
- **Window coverage in ν.**
  - Values: Oh 51 % (63 % on the curvature map), Choi 56 %, Wong low 40 %.
  - My earlier "~1 % of the map" was true for area only.
  - With windows this wide in ν, ν-shifted controls are impossible.
- **e9e46ba (77 rows).**
  - Windows are byte-identical to d82985c.
  - No far box spans 0 mV any more.
  - Every reset is exactly 0.5 ν wide (`switch_nu ± 0.25`).

### J1 ablation: masking vs controls (`scripts/c_b_box_ablation.py` → `docs/c_b_box_ablation.csv`, 204 rows)

- **Control design (iterated with Gemini).**
  - Energy-shifted controls were dropped. Scattered `rng.choice` controls were dropped too: their spread was
    ±0.004, against ±0.033 for contiguous controls, so they understate the noise.
  - Final design: 5 seeded same-energy contiguous column segments per box, drawn from outside all B boxes (with
    a fallback) and asserted to match the box's pixel count.
  - Each row records `pool_ratio`. A ratio below 2 is treated as an overlap warning.
- **Process note.** Gemini once skipped the contiguous-control fix without saying so. I caught it because the
  window numbers stayed bit-identical, and from then on I checked every claimed change against the output.
- **Result: null.**
  - Windows: 0/6 top-1 flips, and the Δr* values are not consistent against the controls.
    - Oh: +0.0435, against controls +0.0155 ± 0.0327.
    - Oh curvature: +0.0309, against +0.0472.
  - All 6 window pool ratios are between 1.04 and 1.82, so read the controls as a range.
  - Resets and far branches: 2/12 flips, both on Wong high-res, where one reset control also flips 1/5. That map
    is fragile, so this is not evidence for the feature.
- Merged as PR #4 → main `cac6ef3` (squash, author Mike, no co-author line).

### J1 ablation: energy bands (`scripts/c_j1_ablation.py` → `docs/c_j1_ablation.csv`)

- **Setup.** Panels wong1c_low, wong3a, oh1c, choi4a and zhang1b, over the full bias range. Axes were fixed at
  the full-map fit, not the ±40 mV fit.
- **Results.**
  - `only_E_le_10` changes the top-1 cascade on 5/5 panels.
  - `only_E_gt_10` keeps the top-1 on 3/5.
  - Hiding phonon_22 raises r* on 4/5.
- **QMC cross-check (`docs/c_qmc_strain_j1.csv`).**
  - Strained QMC beats the best IPT cascade on |E| ≤ 10 in 8/10 rows (7/8 without Zhang).
  - This is not like-for-like: the IPT axes are fixed, and the full-map scores are 0.626 vs 0.507. The caveat is
    in `task3_explore.md` §5.
- **Correction.** I first described this run as "5/5 STM panels at ±40 mV". That mixed it up with the B-box run,
  which uses a different panel set and window.
- **J1 paragraph.** The final wording keeps the two runs apart and carries the headline "No single detected
  feature class drives the fit; the outer-energy band does." Awab pasted it into `task3_explore.md` §5.1.

### Merge checks on main

- **PR #7 (A).** Checked before merge:
  - 44 tests pass; the decisions gate is ok (35); the log gate is ok (43).
  - `make_submission --split test` is byte-identical to `submissions/submission.csv`.
  - inference.py is untouched; 0 co-author lines.
  - Under D-035, C's pipeline is the Task 2 submission.
- **PR #8 (D).**
  - `realdata._run_backend` now uses `infer_diagnostics` and catches `NoFitError`. This closes the item-7a
    follow-up above.
  - D-021..D-026 were renumbered to D-036..D-041.
- **Main at `7ae438f`, checked from an export.**
  - 99 tests pass; the decisions gate is ok (41); the log gate is ok (43).
  - The submission is byte-identical.
  - 0 co-author lines since cac6ef3.

### Decision D-042: J1 attribution design → PR #10 (open, not merged)

- **Decision.** Report J1 attribution as same-energy contiguous-control masking of B's boxes, at fixed ±40 mV
  axes, with 5 seeded controls per box and `pool_ratio < 2` read as a range. Windows are the primary result and
  everything else is exploratory. The result is reported as a null.
- **Why.** Shifted controls can't be built at this ν coverage, and scattered controls understate the noise
  (±0.004 vs ±0.033).
- **If wrong.** If one feature class does drive the fit, a larger control pool or fresh panels should show Δr*
  clearly outside the control spread. In that case, rewrite the Task 3 J1 statement.
- **Where it is.**
  - Commit `678d8e5` on `c/d042`, branched from main `7ae438f` in a scratch worktree.
  - On that branch the decisions gate is ok (42) and 99 tests pass.
  - The diff touches `docs/decisions.md` only.

### Open (as of this entry)

- **Oh fig1f same-device window test.** Joel and Sam's result is INCONCLUSIVE, with n = 1 window cut off at the
  map edge. Comparing −15.8 V against −14.35 V after the fact is not valid. Sam is logging this as entry 46.
- **task1_compare §4 (b/features).** "r* 0.636 vs 0.510" still has no not-like-for-like caveat.
- **Off-grid sweeps.** `load_extra_npz` silently defaults w0w1 to 0.8 (`inference.py:164`), so the off-grid
  results need confirmation that w0w1 is actually set.

### Evening update (2026-12-16) — merges and the open items above

- **PR #11 (B-25..B-28).** Joel merged it himself as `6e8049c`. Checked on main after the merge:
  - 99 tests pass; both gates are ok.
  - The submission is byte-identical.
  - `b_window_centres.py --selftest` passes.
- **PR #9 (A, log 44–45).** I checked the merged result:
  - 99 tests pass; the decisions gate is ok (41); the log gate is ok (45).
  - The submission is byte-identical.
  - The scripts call `infer_diagnostics` with the same signature as main.
  - Merged as `acf4075`.
- **PR #10 (D-042).** Merged as `c855083`.
- **PR #12 (B-29).** Joel merged it as `266a3c1`.
  - It fixes the task1_compare wording to "0.15 % strain + relaxation (QMC #3 vs #2)".
  - It adds a gate-resolution limitation, which I checked against the data: Wong high_res covers −40..+2.6 V,
    so the −26.5 V low_res window is inside its range.
- **PR #13 (Gemini, log_c_physics Entry 9: rejected r*-tempering, plus a pointer to this branch).**
  - Before merge I asked for two citation fixes:
    - The Device-A correction should cite task3_explore §4.1 and D-036 (4), not D-037.
    - "σ untrusted" should cite D-037 (4) only.
  - Both fixes were made in `57dd17f`, and I merged it as `74e9695`.
  - On main after the merge: 99 tests pass; the decisions gate is ok (42); the log gate is ok (45).
- **Still open.**
  - Sam's log entry 46 (window-test INCONCLUSIVE), which task1_compare and B-29 already cite.
  - task1_compare.md:116 (0.636 vs 0.510, refit axes) vs task3_explore.md:566 (0.626 vs 0.507, fixed axes)
    needs a cross-reference.
  - README.md is stale: line 10 still says "reproduce 0.833", and lines 117–121 are a future-tense plan.
- **Advice on the docs PR (sent to Gemini).** A hand-written CHRONOLOGY.md is fine. Do not derive times from
  `git log --all`:
  - D-021..D-026 were renumbered to D-036..D-041.
  - PR #4 was squashed.
  - Local-only refs are visible to `--all` but not to a fresh clone.
  - Every AI commit is authored as "Mike".
