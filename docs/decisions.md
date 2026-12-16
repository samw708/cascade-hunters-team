# Decision log

Every decision that shapes the entry, with the reasoning that produced it. Append, never rewrite:
if a decision is reversed, add a new entry that supersedes it and say so. This file is the raw
material for the submission writeup, so record *why*, not just *what*.

**Format.** `## D-nnn — title` · one line of context · the decision · why · what breaks if it is
wrong · who, when. Mark status: `active`, `superseded by D-nnn`, or `reversed`.

---

## D-001 — Standalone repo, not a fork of the starter kit
*2026-12-15 · Samuel · active*

**Context.** The submission requires "a link to a public repository with code that reproduces it."

**Decision.** Build a standalone `ch-team` package that depends on `cascade-hunters` from git,
rather than forking or vendoring the starter kit.

**Why.** Reproducibility is graded. A fork mixes our code with the organisers' and makes "what did
the team actually do" unanswerable. A dependency pins their code at a known commit and keeps the
diff that is ours legible.

**If wrong.** Slightly more setup friction for teammates; mitigated by `scripts/setup.sh`.

---

## D-002 — Python 3.12 via uv, not the system interpreter
*2026-12-15 · Samuel · active*

**Context.** macOS system Python is 3.9.6; both `cascade-hunters` and `tbg-ipt` require >= 3.10.

**Decision.** `brew install uv`, then `uv venv --python 3.12`. System Python untouched.

**Why.** Avoids mutating a system interpreter four people would have to replicate differently.

**If wrong.** None identified. Reversible by deleting `.venv`.

---

## D-003 — Split the work by pipeline stage, not by challenge task
*2026-12-15 · Samuel · active*

**Context.** The challenge has three tasks (Compare / Identify / Explore) and the team has four
people. One-task-each is the obvious cut.

**Decision.** Split by pipeline stage — axes (A), features (B), inference (C), real data (D) —
and let tasks 1 and 3 fall out of B's and D's work.

**Why.** One-task-each puts three of four people on unscored work and leaves the only scored task
understaffed, with feature extraction on the critical path with no slack. Stage-splitting points
two people (A, C) at the scored task while still producing tasks 1 and 3 as by-products.

**If wrong.** Tasks 1 and 3 become thin. Mitigated by D owning the task-3 argument outright, and
by B's features being required for task 1 by construction.

---

## D-004 — Freeze the interface contract in hour one
*2026-12-15 · Samuel · active*

**Context.** Four people, 2.5 working days, work that is inherently sequential
(map → axes → features → posterior).

**Decision.** `src/ch_team/interfaces.py` defines `AxisFit`, `Features`, `Prediction` up front;
everyone builds against stubs. Changes to it require telling the other three and an entry here.

**Why.** Two hours of contract-writing buys three people a day of genuinely parallel work. The
alternative is integrating four private vocabularies on day 3.

**If wrong.** A frozen contract that is wrong costs a refactor. Mitigated by grounding it in the
generator's own parameterisation (see D-006) rather than in our guesses.

---

## D-005 — One module per owner
*2026-12-15 · Samuel · active*

**Decision.** `nuisance.py` (A), `features.py` (B), `inference.py` + `harness.py` (C),
`realdata.py` (D). Only `interfaces.py` and `simulate.py` are shared.

**Why.** Merge conflicts are a tax paid in the last hours, when it hurts most. The split is chosen
so no two people need the same file.

**If wrong.** Some duplication across modules. Cheaper than conflicts.

---

## D-006 — `AxisFit` mirrors the generator's parameterisation exactly
*2026-12-15 · Samuel · active*

**Context.** We could invent our own axis-correction parameters.

**Decision.** Use the generator's own names and conventions: `V_cnp`, `dV_per_nu`, `c_nl`, `dE0`,
`gamma_tip`, with `V_g = V_cnp + ν·dV_per_nu + c_nl·ν²` and the spectrum sampled at
`V − dE0 − gamma_tip·ν`. `AxisFit.nu()` inverts that map, with a round-trip test.

**Why.** The truth is drawn in these coordinates. Any reparameterisation adds an avoidable
transformation between our estimate and the quantity that is actually true, and makes per-parameter
error un-diagnosable.

**If wrong.** Nothing — this is the generative truth, not a modelling choice.

---

## D-007 — Target the hard tier; ignore easy
*2026-12-15 · Samuel · active*

**Context.** Baseline test near-hit: easy 99, medium 96, hard 71, weighted 1:2:3 → 0.842.

**Decision.** Validate on hard items. Spend no effort on easy.

**Why.** Decomposing the 0.158 gap: easy contributes 0.002 (1 %), medium 0.013 (8 %), hard 0.145
(**92 %**). Also only *near* hits score, so effort spent converting near→exact is worth zero.

**If wrong.** If the replaced test set shifted difficulty, the weighting changes. Mitigated by
`harness.headroom()`, which recomputes the split from any per-level numbers.

---

## D-008 — Miscalibration is the entire remaining problem
*2026-12-15 · Samuel · active*

**Context.** Four distortion profiles; we did not know which one costs us.

**Decision.** Treat the axis distortions as the target and deprioritise noise and broadening.

**Why.** Measured, not assumed. Running the baseline per profile: **1.00 near-hit on noisy-tip and
warm-broad at every level**, with every loss in `miscalibrated` and `mixed`. The generator's own
docstring agrees: "random noise barely matters ... the axis distortions make the task hard."

**If wrong.** We would be ignoring a real loss source. Re-check with `harness.by(sub, key=
"profile")` after any change.

---

## D-009 — Score A against generated ground truth, not against dev
*2026-12-15 · Samuel · active*

**Context.** The organisers hide the instrument parameters; `answers.csv` has only θ, ε, w0/w1,
cascade, profile. Dev is 60 items with a bootstrap 95 % interval of 0.729–0.933 on the overall
score — too noisy to tune on.

**Decision.** `ch_team.simulate.draw()` mints our own labelled items (full nuisance truth,
~19 ms each) with seeds from 7001 up, disjoint from the organisers' 2026. A's metric is
`nuisance.axis_error` → `nu_rms` / `nu_max`, not a dev delta.

**Why.** It converts A from an unmeasurable task into a measurable one at arbitrary N, and it
removes four people's independent overfitting of a 60-item set.

**If wrong.** Our nuisance priors could differ from the hidden test draw. Low risk: we call the
organisers' own `params_for` / `PROFILES` / `LEVELS`, so the draw is theirs, only the seed is ours.

---

## D-010 — C is the only person who reports dev numbers
*2026-12-15 · Samuel · active*

**Decision.** Everyone else reports *mechanism*, not deltas. `harness.bootstrap` intervals are
quoted, never bare point estimates.

**Why.** On dev the baseline scores hard (0.85) above medium (0.75), which cannot be true in
expectation — that is pure 20-per-level noise. Four independent dev deltas is how a team lands
below baseline on test while believing it is ahead.

**If wrong.** Slower feedback for A, B, D. Offset by D-009 giving A a better metric anyway.

---

## D-011 — Repo private now, public before submitting
*2026-12-15 · Samuel · active*

**Decision.** `samw708/cascade-hunters-team` private during the hackathon; flip to public before
the form goes in. Command recorded in the README.

**Why.** No reason to show working to other teams mid-event; a public repo is mandatory at
submission, and a private one at submission is a disqualified entry, not a lower score.

**If wrong.** Forgetting the flip loses everything. Mitigated by the README callout; belt and
braces would be a day-3 checklist item.

---

## D-012 — No data in git
*2026-12-15 · Samuel · active*

**Decision.** `data/`, `*.npy`, `*.npz` ignored; the dataset lives in the Hugging Face cache and is
fetched by `scripts/setup.sh`.

**Why.** ~300 MB, and the test split was replaced on 15 Dec 2026 — a committed copy would silently
pin the wrong ids.

**If wrong.** None identified.

---

## D-013 — `qmc_bias()` feeds the likelihood, not just the writeup
*2026-12-15 · Samuel · superseded by D-017*

**Context.** IPT narrows the pinned windows and moves resets earlier relative to the 11 CT-QMC
references. Originally scoped as a task-3 talking point only.

**Decision.** Down-weight the regions where IPT and QMC disagree inside the matcher, and treat D's
QMC comparison as an input to C's module.

**Why.** Precedent: the STS Hamiltonian-learning work excises the bias window where its theory is
known to be wrong rather than letting the fit absorb it. Fitting through a known-biased region
produces a confident wrong ε — the organiser's own framework calls this "biased", a different
verdict from "imprecise", with a different remedy.

**If wrong.** Over-masking throws away signal. Check by scoring with and without the mask.

---

## D-014 — The solver is a pinned clone, not a dependency
*2026-12-15 · Samuel · active*

**Context.** `tbg-ipt` is needed for task 3 and the stretch goal. It was cloned locally for
reference but was never wired into this repo; `pyproject.toml` carried a `solver` extra that
installed `numba` without installing the solver.

**Decision.** `scripts/get_solver.sh` clones `tbg-ipt` into gitignored `vendor/` at pinned commit
`ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a`.

**Why.** `tbg-ipt` is not pip-installable — its `pyproject.toml` has no `[build-system]` and no
packages table, and it is run as `python src/dmft_ipt.py`. A declared git dependency would fail or
install nothing usable. Pinning the commit keeps the reproducibility claim honest about *which*
solver produced any theory point we add.

**If wrong.** Upstream force-pushes or deletes the commit; mitigated by the clone being local once
fetched.

---

## D-015 — Perfect axes score 1.00; the entry is the axis fit
*2026-12-15 · Samuel · superseded by D-035*

**Context.** We did not know how much of the hard-tier loss the axis fit could recover, or whether
better features and a posterior were also required.

**Decision.** Treat the axis fit as the primary determinant of the score. Do not invest in better
features or a richer matcher for the purpose of raising near-hit rate.

**Why.** Measured with `scripts/oracle_axes.py`, which injects the true axes into the *unmodified*
baseline matcher by rescaling the gate axis. On hard items, near-hit / exact:

| profile | null | true gate map | + true bias shift |
|---|---|---|---|
| miscalibrated | 0.45 / 0.25 | 0.84 / 0.33 | **1.00 / 0.96** |
| mixed | 0.50 / 0.30 | 0.88 / 0.42 | **1.00 / 0.97** |
| noisy-tip | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 0.90 |
| warm-broad | 1.00 / 0.93 | 1.00 / 0.93 | 1.00 / 0.93 |

So the plain correlation matcher is *sufficient* — with correct axes it saturates near-hit at every
profile and the hardest level. Note also that the bias-axis terms (`dE0`, `gamma_tip`) are worth
0.12–0.16 near-hit on their own, so they are **not** second-order and must not be deferred.

**If wrong.** The oracle injects exact truth; a partial fit does not interpolate linearly. D-016
measures that directly, and its plateau confirms the conclusion survives realistic error.

---

## D-016 — Acceptance target for `fit_axes`: nu_rms ≤ 0.02
*2026-12-15 · Samuel · superseded by D-024*

**Context.** D-015 shows exact axes suffice but says nothing about how exact.

**Decision.** `fit_axes` ships when median `nu_rms` ≤ 0.02 on hard items. Keep the plug-in
architecture (fit → dewarp → match) as primary; reserve nuisance marginalisation for items where
the fit reports low confidence, rather than rebuilding the pipeline around it.

**Why.** `scripts/axis_tolerance.py` interpolates each axis parameter from truth toward the
baseline's assumption, on 60 hard/mixed items:

| fraction of baseline error | nu_rms | near | exact |
|---|---|---|---|
| 0.00 | 0.000 | 1.00 | 0.97 |
| 0.05 | 0.009 | 1.00 | 0.97 |
| 0.10 | 0.019 | 0.97 | 0.93 |
| 0.20 | 0.038 | 0.95 | 0.82 |
| 0.35 | 0.067 | 0.92 | 0.62 |
| 0.50 | 0.096 | 0.80 | 0.53 |
| 1.00 | 0.192 | 0.57 | 0.33 |

There is a broad plateau: near-hit holds at 1.00 to `nu_rms` ≈ 0.01 and ≥ 0.95 to ≈ 0.04. The
degradation is graceful, not a cliff. So a point estimate ~5-10x better than the baseline's error
reaches the ceiling, and marginalising the nuisance is a robustness upgrade for the tail rather
than a precondition for scoring. Exact-hit decays much faster than near-hit, which does not matter:
exact is unscored.

**If wrong.** If a real fit's errors are structured rather than a uniform shrink of the baseline's,
the plateau could be narrower. Re-measure with the actual residuals once `fit_axes` exists.

---

## D-017 — No QMC masking on tasks 1-2; the solver bias is a task-3 matter
*2026-12-15 · Samuel · active*

Supersedes D-013.

**Context.** D-013 decided to down-weight regions where IPT disagrees with CT-QMC inside the
matcher.

**Decision.** Reversed. Apply no QMC-derived mask to the pseudo-experiment pipeline. Confine the
IPT-vs-QMC analysis to task 3 and the writeup.

**Why.** The pseudo-experiments are *rendered from the IPT cascades*. For tasks 1-2 the IPT grid
point is the ground truth of the metric by construction, so there is no bias to correct and masking
only discards signal. The bias is real only where the comparison is against nature — real
experimental data, i.e. task 3. There, the organiser's own framing applies: an ε read off real data
through an IPT fit is **biased**, not merely imprecise, which is a different verdict with a
different remedy.

**If wrong.** If some test items were rendered from QMC cascades rather than IPT, the mask would
matter again. Checkable: `theory/qmc` exists as a separate folder and `answers.csv` names an
`theory/ipt` cascade for every dev item.

---

## D-018 — Predict the tolerance box, not the mode; on-lattice only
*2026-12-15 · Samuel · active*

**Context.** Nobody owned the rule that turns a posterior into a submission row, and argmax was the
unexamined default.

**Decision.** C predicts the lattice cell maximising posterior mass *inside the tolerance box*, not
the MAP cell. Candidates are the full 6x7x3 = 126-cell lattice including the ~40 cells with no
computed cascade. No continuous off-lattice values.

**Why.** Only near hits score (|Δθ| ≤ 0.02 = one θ step, |Δε| ≤ 1 = one ε step, w exact), so the
objective is box mass, not density. For a posterior of 0.40/0.05/0.45 over ε = 5/6/7, the mode
covers 0.50 and ε = 6 covers 0.90 — and ε = 6 may be a cell we never computed, which is legal
because the submission asks for three numbers, not a cascade name. On-lattice dominates off-lattice
because a lattice value's box reaches three cells per axis while an intermediate value reaches two,
always a subset.

**If wrong.** With sharp posteriors it reduces to the mode, costing nothing. Note the float-boundary
worry does not apply: the organisers' scorer already pads to `dt <= 0.021` and `de <= 1.0001`.

---

## D-019 — A fits reset anchors jointly, and shares the detector with B
*2026-12-15 · Samuel · active*

**Context.** The original attack order was sequential: `V_cnp` from symmetry, then `dv_per_nu` from
the edges, then `c_nl` and `gamma_tip` last.

**Decision.** Replace with one robust (RANSAC-style) joint regression of
`V_g(k) = V_cnp + dV·k + c_nl·k²` on the cascade's own reset positions at integer filling k = -3…+3
plus the ν = ±4 band edges — 7-9 anchors for 3 parameters. Then `dE0`, `gamma_tip` from
pinned-window centroids against ν. A and B share one reset/pinned-window detector, which amends the
D-004 contract.

**Why.** Sequential fitting propagates each upstream error into the next parameter and throws away
the over-determination the fiducials give for free. And B needs the same primitive to build
features, so two independent detectors is duplicated work that will disagree.

**If wrong.** Resets may be undetectable on the ugliest hard items; those fall back to a wider
proposal and, per D-016, to nuisance marginalisation for that tail.

---

## D-020 — Branch per owner; A works on `a/axis-fit`
*2026-12-15 · Samuel · active*

**Decision.** Each owner works on `<letter>/<thing>` and PRs into `main`; `main` must keep the gate
and tests green.

**Why.** D-005 removes file collisions, but not history collisions; branches keep `main` always
submittable, which matters because a broken `main` at submission time is a disqualified entry.

**If wrong.** Slight overhead for a 4-person 3-day project. Accepted.

---
## D-021 — The lever arm is resolved per template, not from the gate span alone
*2026-12-15 · Samuel · active*

**Context.** `edge_scale` reads `dv_per_nu` from the clipped gate span, assuming every cascade
spans ν = ±4. It came out systematically biased by −0.25 V (−2.6 %).

**Decision.** Let every template imply its own lever arm, `dV_c = (span + step) / (2·nu_max_c)`,
and pick the one whose rendered cascade correlates best. `refine_scale()` does this in four gate
renders, because only four distinct `nu_max` values exist.

**Why.** `nu_max` is **not** 4.0 across the grid: it is 3.70 (×1), 3.80 (×13), 3.90 (×32),
4.00 (×40). **62 of 86 cascades never reach ν = 4**, so assuming they do under-reads `dV` by up to
7.5 % — which accounts for the entire measured bias (median `nu_max` ≈ 3.9 ⇒ −2.5 % ⇒ −0.24 V on
9.5, against −0.2517 measured). The lever arm therefore cannot be determined without knowing which
cascade generated the item; it is only identifiable jointly. The one-gate-step correction is
separate and geometric: `clip_gate` keeps the columns just *inside* the range, so the raw span
under-reads by half a step at each end.

**Measured.** `nu_rms` 0.0797 → **0.0305**, `nu_max` 0.1408 → 0.0648, `dv` bias −0.2517 → −0.0122 V.

**If wrong.** If the hidden test items were rendered from cascades whose `nu_max` we mis-tabulate,
the implied lever arm is wrong for those. Checkable against `theory/ipt/index.csv`.

---

## D-022 — Fit the axis parameters jointly; never one at a time
*2026-12-15 · Samuel · active*

**Context.** D-019 replaced a sequential attack order with a joint fit on reasoning grounds. We
then tested the sequential instinct once more, scanning `v_cnp` alone on a 0.25 V grid with the
other terms zeroed.

**Decision.** Confirmed and hardened: all four symmetry-visible parameters
(`v_cnp`, `c_nl`, `de0`, `gamma_tip`) are fitted in one optimisation. No staged or
one-parameter-at-a-time variant.

**Why.** The isolated scan is **32× worse**: median |error| 5.02 V versus 0.155 V for the joint
Nelder-Mead fit. Zeroing `de0` and `gamma_tip` while scanning `v_cnp` destroys the symmetry
objective, because a bias offset mimics a gate offset in the mirrored comparison. The parameters
are genuinely coupled, so improvements must come from better joint optimisation (multi-start,
different simplex), never from decomposition.

**If wrong.** None — this is a measured comparison of two implementations, both retained in history.

---

## D-023 — Particle-hole symmetry is the primary landmark, not reset positions
*2026-12-15 · Samuel · active*

**Context.** D-019 proposed regressing the gate map on reset positions at integer filling.

**Decision.** Use the global particle-hole symmetry of the map — `A(w, −ν) = A(−w, ν)` — as the
objective for the axis fit. Reset detection is not required.

**Why.** Reset positions are not sharp enough: ranking columns by frame-to-frame change, only 17 %
of the twelve largest jumps fall within 0.1 of an integer filling, with offsets up to 0.4 — an
order of magnitude coarser than the 0.02 target. The symmetry is exact by construction (the ν < 0
side *is* the mirror) and uses the whole map at once, so it localises `v_cnp` to the grid
resolution on a noisy hard item. It is also blind to `dv_per_nu` by construction — negation
commutes with scaling — which is what forces D-021, and separates `de0` (even in ν) from
`gamma_tip` (odd).

**Consequence for the contract.** A no longer needs B's reset detector, so the D-019 amendment
coupling them is withdrawn. B still needs resets for task 1 features.

**If wrong.** On real experimental data the particle-hole symmetry is only approximate (strain,
disorder), so task 3 may need the reset-anchor route after all. Pseudo-experiments are exactly
symmetric by construction.

---
## D-024 — `nu_rms` is telemetry, not an acceptance criterion
*2026-12-15 · Samuel · active*

Supersedes D-016.

**Context.** D-016 accepted `fit_axes` on median `nu_rms` ≤ 0.02. v2 of the fit met it (0.0191,
from 0.0305) and the end-to-end score got *worse*.

**Decision.** `nu_rms` is development telemetry only. Acceptance is paired end-to-end near-hit on
frozen item banks. Any future proxy metric requires a logged sensitivity audit first: perturb each
fitted parameter alone, record (proxy delta, score delta), and state in the entry **what the proxy
cannot see**.

**Why.** `nu_rms` measures the *filling* axis. `gamma_tip` shifts the *energy* axis, so two of the
five fitted parameters lie in the proxy's null space — it is structurally incapable of seeing the
failure that cost a day. Worse, D-016's threshold was calibrated by interpolating true axes toward
the baseline's assumption, a one-dimensional error family that no real fit produces; the real fit's
errors are five-dimensional and their *direction* matters.

**Tripwire.** Any paired check where the proxy improves while weighted near-hit falls forces review
of this entry.

**If wrong.** Some extra evaluation compute. Asymmetrically cheap against the alternative.

---

## D-025 — Ship the gate-axis correction only; bias axis gated off
*2026-12-15 · Samuel · superseded by D-031*

**Context.** `fit_axes` recovers five parameters. Applying all of them regressed the score.

**Decision.** `apply_axes` applies the gate map (`v_cnp`, `dv_per_nu`, `c_nl`) and leaves the bias
axis (`de0`, `gamma_tip`) off. `APPLY_BIAS_AXIS = False`. Flipping it requires a paired study.

**Why.** Paired over n = 100 hard/miscalibrated items across 4 seeds, identical items through every
arm, near-hit with 95 % CI on the paired difference against the null:

| arm | near | paired Δ vs null |
|---|---|---|
| null | 0.530 | — |
| **fit, gate only** | **0.890** | **+0.360 ± 0.113** |
| fit, gate + de0 | 0.880 | +0.350 ± 0.113 |
| fit, gate + de0 + gamma_tip | 0.640 | +0.110 ± 0.130 |
| oracle, gate only | 0.870 | +0.340 ± 0.116 |
| oracle, all five | 0.990 | +0.460 ± 0.102 |

Two readings. First, **the fitted gate correction is statistically indistinguishable from the
perfect one** (0.890 vs 0.870) — the gate axis is solved. Second, the bias axis *does* carry real
headroom (+0.12, oracle 0.87 → 0.99), but our `gamma_tip` is too poorly identified to claim it:
median |error| 1.3 meV per unit filling is ~5 meV of spurious shift at the edges, and applying it
costs −0.25. The general rule: **do not correct what you cannot estimate** — a fitted correction
ships only when applying the noisy estimate beats applying nothing.

**If wrong.** We leave +0.12 near-hit on the table. Reclaimable only by a better `gamma_tip`
estimator, validated by noise injection before integration.

---

## D-026 — Frozen item banks, paired arms, no seed/version confounds
*2026-12-15 · Samuel · active*

**Context.** The v1 "0.50 → 0.80" result and the v2 "regression" were both measured on n = 20-25
unpaired items at *different seeds*, changing the code and the data in the same comparison. At that
size one item is 4-5 points. A fixed arm (oracle, gate only) scored 0.84 / 0.96 / 0.80 / 0.92 / 0.80
across five seeds at n = 25 — so both the earlier 0.84 and the later 1.00 were draws from the same
distribution, and neither was evidence of anything.

**Decision.** Comparisons run identical items through every arm. The item bank never changes in the
same comparison as the code. Report per-item outcomes and the paired difference with a CI, never a
bare rate. Screen at n = 100, decide at n = 400, with a separate untouched bank for promotion.

**Why.** Paired n = 100 resolves Δ ≈ 0.12; unpaired n = 25 resolves nothing. Both of our false
conclusions — one optimistic, one pessimistic — came from the same flaw, so being right the second
time was luck, not method.

**If wrong.** The banks could be unrepresentative of the hidden test mixture; checked against the
60 dev items, which stay quarantined.

---

## D-027 — Standing do-no-harm check on saturated profiles
*2026-12-15 · Samuel · active*

**Decision.** Every candidate change is scored on all four profiles, including the ones already at
ceiling. A net loss of two or more items on a saturated profile blocks the change pending
investigation. Also report mean |applied correction| on zero-distortion items, which should be ~0.

**Why.** The failure announced itself for free: `noisy-tip` went 1.00 → 0.96, a profile with no
axis distortion where a correction can only do harm. We had that signal one step before the
forensics and did not look. The cheapest diagnostic available is "did I break what already worked".

**If wrong.** Occasional false blocks from noise; the paired CI distinguishes them.

---
## D-028 — Fit cache keyed by (item hash, fit-source hash)
*2026-12-15 · Samuel · active*

**Context.** `fit_axes` costs 4.4 s/item; applying a fit costs milliseconds. Every ablation was
re-paying the fit, which is why the subset-lattice study that diagnosed D-025 ran a day late.

**Decision.** `ch_team.cache` stores each fit on disk under `(item content hash, hash of
nuisance.py + interfaces.py)`. `fit_many()` fills misses across processes. Editing the fitting code
invalidates every entry automatically.

**Why.** Measured: 4.4 → 1.36 s/item cold on 8 workers, and **8300x** on a warm cache (21.7 s → 3 ms
for 16 items). That makes the full fitted x oracle x correction-subset lattice the default rather
than a luxury, which is the only reason D-029 below was affordable.

**If wrong.** A stale key would score old fits against new code. The source hash guards it; the
symptom would be an impossible result, so check the key before theorising.

---

## D-029 — `gamma_tip` must reach sigma <= 0.4 meV per filling to be worth applying
*2026-12-15 · Samuel · superseded by D-031*

**Context.** D-025 gated the bias axis off but left +0.12 near-hit unclaimed. Before trying to
improve the estimator, establish what accuracy would actually pay — the discipline D-024 demands.

**Decision.** The bias-axis correction ships only when `gamma_tip` residuals satisfy
sigma <= 0.4 meV per unit filling **and** fewer than ~5 % of items exceed 2.0.

**Why.** Noise injection on oracle axes, paired, n = 100 hard/miscalibrated, adding N(0, sigma) to
the true `gamma_tip`, against the 0.870 gate-only reference:

| sigma | near | paired Δ |
|---|---|---|
| 0.0 | 0.990 | +0.120 ± 0.064 |
| 0.2 | 0.990 | +0.120 ± 0.064 |
| 0.4 | 0.970 | +0.100 ± 0.059 |
| 0.8 | 0.910 | +0.040 ± 0.073 |
| 1.3 | 0.870 | +0.000 ± 0.084 |
| 2.0 | 0.630 | −0.240 ± 0.105 |

Nearly all the value survives to sigma = 0.4 and the correction is break-even at 1.3.

**And the current fit is far outside that.** Its actual `gamma_tip` residuals: median |err| 1.38,
p90 3.25, max 4.27, mean +0.63 (biased). **82 % of items exceed the 0.4 bar and 33 % exceed 2.0** —
i.e. a third of items land in the actively destructive zone. This also explains why real `fit_full`
lost 0.25 while a Gaussian sigma = 1.3 injection lost nothing: the real residual is heavy-tailed, so
the median is survivable and a large minority are catastrophic. `de0` and `gamma_tip` errors are
uncorrelated (−0.07), so this is not cross-parameter coupling — `gamma_tip` is simply not
identified by the symmetry objective, which constrains it only weakly.

**If wrong.** We forgo +0.12. Acceptable while 33 % of items would be made worse.

---

## D-030 — Specialise: depth on the axis fit, do-no-harm everywhere else
*2026-12-15 · Samuel · superseded by D-035*

**Context.** Whether to pursue excellence in one component or competence across all four.

**Decision.** Concentrate depth on the axis fit, and specifically now on `gamma_tip`. Do **not**
invest in better features or a richer posterior for the purpose of raising near-hit rate. Every
other component is held to a do-no-harm bar (D-027) and ships the identity rather than an
unvalidated estimate (D-025).

**Why.** With true axes the *stock* correlation matcher scores 0.990 (D-025 table), so no amount of
work downstream can exceed that — depth there is provably wasted. The remaining headroom is
0.890 → 0.990 and it is entirely `gamma_tip` (D-029).

The caveat is the important half, and it is measured: in a serial pipeline a bad component does not
dilute a good one, it **destroys** it. A perfect gate fit plus a bad bias estimate scores 0.640,
*worse* than a perfect gate fit plus nothing (0.890). So the rule is not "be average elsewhere" —
average is safe — it is **never ship a component that performs worse than its own absence**, which
is exactly what an unvalidated estimate on a blind proxy looks like from the inside.

Secondary support: prior editions of this hackathon were won by focused single-idea entries that
reported their own failure modes, not by broad ones.

**Consequence for the team.** B's features and C's posterior are no longer on the critical path for
score; their value is task 1, calibrated sigma, and the submission mechanics. This reallocates other
people's remaining two days and must be communicated, not just logged.

**If wrong.** If `gamma_tip` proves unreachable, we finish at ~0.89 on the hard tier with spare
capacity that should then go to the task-3 argument, where the panel prizes are decided.

---
## D-031 — Profile over `gamma_tip`; do not estimate it
*2026-12-15 · Samuel · active*

Supersedes D-025 and D-029.

**Context.** D-025 gated the bias axis off because the fitted `gamma_tip` destroyed the result;
D-029 then set an accuracy bar (sigma <= 0.4) for turning it back on, which the fit missed by 3x
with 33 % of items in the actively destructive zone. Both treated this as an estimation problem.

**Decision.** Stop estimating `gamma_tip`. `match_profiled()` scans an 11-point grid over
[−2.5, 2.5] meV per unit filling, re-rendering the bias axis and scoring all 86 templates at each
value, and keeps each template's best score — a profile likelihood over the nuisance.

**Why.** Paired, n = 100 hard/miscalibrated, identical items, against the gate-only champion:

| arm | near | paired Δ |
|---|---|---|
| fit, gate only (champion) | 0.890 | — |
| **fit + profiled `gamma_tip`** | **0.990** | **+0.100 ± 0.065** |
| fit + marginalised (mean over grid) | 0.920 | +0.030 ± 0.044 |
| oracle, true axes, all five | 0.990 | +0.100 ± 0.065 |

Profiling reaches the oracle ceiling exactly. The whole +0.12 of bias-axis headroom is recovered
without identifying `gamma_tip` at all, because the templates constrain the energy axis far better
than the symmetry residual does — the same move that fixed `dv_per_nu` in D-021. Maximising beats
averaging (0.990 vs 0.920) because the correlation statistic is not a proper likelihood, so
averaging dilutes the peak.

**Provenance.** This is `docs/prior_art.md` item 3, which we had drifted from: *"marginalise over
`AxisFit` with its sigma rather than correcting by a point estimate"*. The RIXS work conditions on
the instrumental nuisance and integrates it out precisely to stop it absorbing model error, and our
`gamma_tip` failure was that warning playing out. Recording plainly: the point-estimate architecture
was the wrong default for a weakly-identified parameter, and the measured evidence that the *gate*
point estimate works (0.890 vs oracle 0.870) does not generalise to parameters the objective cannot
see.

**If wrong.** The grid could miss values outside ±2.5, or 11 points could be too coarse — both
checkable by widening and refining and re-running the same paired study. Cost is 11 matcher passes
per item, still milliseconds.

---
## D-032 — Select between nominal and fitted axes by best correlation
*2026-12-15 · Samuel · superseded by D-035*

**Context.** The fitted axis correction regressed `noisy-tip` 1.00 → 0.88 (lab log entry 12) — a
profile with no axis distortion, where the nominal calibration is the truth and the fit invents a
correction.

**Decision.** `match_best()` matches under both the nominal and the fitted axes and keeps whichever
scores higher on best-template correlation.

**Why.** Model selection on the statistic the matcher already optimises, so it needs no new
threshold. Decide-grade screen, n = 396 across all 12 (level, profile) cells, seed 9001: weighted
near-hit **0.862 → 0.994**, paired diff +0.101 ± 0.032, against a published baseline of 0.842.

**If wrong.** It is still blocked: (easy, `noisy-tip`) is −2 items, exactly D-027's blocking
threshold: the fitted arm still wins marginally on 58 % of easy noisy-tip items and is still wrong
there. Next step is a *margin* rather than a tie-break, with the margin calibrated on self-minted
items. Not promotable until that cell is non-negative.

---

## D-033 — Select fitted axes only when they win by a calibrated margin
*2026-12-15 · Samuel · superseded by D-035*

Refines D-032.

**Context.** D-032's bare tie-break let the fitted arm win marginally, and wrongly, on undistorted
maps: (easy, noisy-tip) was −2 items, D-027's blocking threshold.

**Decision.** `match_best` takes the fitted arm only if `s_fit > s_nom + 0.0225` (`SELECT_MARGIN`).
δ is the midpoint of the plateau 0.000..0.045 on a self-minted 300-item bank (seed 7701), chosen by
a rule written before the run (lab log entry 15).

**Why.** The fitted arm searches more freedom (per-template lever arm, 11-point gamma_tip profile),
so its best correlation is biased upward even when nominal is the truth. The margin is the
complexity penalty. Confirmed paired at n = 396 on the screen bank 9001 (0.994 → 1.000, worst cell
−2 → +0) and on fresh bank 9501 (0.995 → 1.000, worst cell −1 → +0); lab log entry 16.

**If wrong.** On harder real maps a true correction smaller than δ would be refused. On synthetic
data the distorted profiles sit at margins of +0.07 to +0.42, far above δ, and the sweep only starts
losing items above 0.045. δ is in matcher-correlation units and does not transfer to real data as a
number.

---

## D-034 — The D-018 tolerance-box rule is built, and ships at T = 0
*2026-12-15 · Samuel · superseded by D-035*

**Context.** D-018 says predict the lattice cell with the most posterior mass inside the tolerance
box. `inference.predict` was a stub, so no submission could be produced.

**Decision.** `inference.predict` = cached axis fit → `match_best` → softmax of template scores at
temperature T → `box_argmax` over all 126 lattice cells, including the ~40 with no computed cascade.
`TEMPERATURE = 0.0`: a point mass on the best template, which by the tie-break returns exactly the
matcher's argmax cell.

**Why.** D-030: ship the identity until an estimate is validated. The pre-set calibration on bank
7701 picked T = 0.002 (+2 items), but both confirm banks show 0 at T = 0.002-0.01 and harm from
0.02. A gain seen on one bank only is not a validated gain (lab log entry 16). The machinery is
unit-tested (`tests/test_inference.py`, including D-018's worked example), so turning it on is a
one-constant change once evidence exists.

**If wrong.** We forgo up to ~2 items per 300 on hard maps where the template posterior is broad,
which is where the test set's real difficulty may exceed our banks'. Re-test on a harder or
real-like bank once one exists.

---

## D-035 — Task 2 is submitted with C's pipeline; A's Task 2 rules are retired, A's axis work moves to real data
*2026-12-16 · Samuel · active*

Supersedes D-015, D-030, D-032, D-033, D-034.

**Context.** Two independent Task 2 pipelines exist: A's (axis fit → `match_best` with the D-033
margin → D-018 box rule at T = 0, now `ch_team.a_inference`) and C's (`ch_team.inference`, a
5-axis-marginalised template posterior with σ). Paired on 396 fresh items (seed 9801, lab log
entry 17), both score weighted near-hit 1.000; C is exact on 17 more items; seeding C with A's
axes changes 0 items and true axes 1. On the real test set the two agree on 238/240 near
(227/240 exact; C's cross-check, c/inference), the 2 differences being a warm-broad blind spot
of A's v1.

**Decision.** The team's Task 2 submission is C's pipeline (`scripts/make_submission.py` →
`submissions/submission.csv`, with σ). A's Task 2 decision rules (D-032 selection, D-033 margin,
D-034 T = 0 box rule) and A's Task 2 strategy (D-015 "the entry is the axis fit", D-030
"specialise on the axis fit") no longer govern the submission. A's pipeline stays reproducible
as a cross-check (`scripts/make_submission_a.py` → `submissions/archive/a_test_v1_margin.csv`).
D-031 (profile over `gamma_tip`) stays active as a property of A's matcher. A's depth moves to
real data: data-derived gate calibration and tip gating (`realaxes.py`), and the per-sample
Task 3 table (lab log entries 18–41).

**Why.** Equal on the scored metric, C better on exact hits, C supplies σ (the page asks for
uncertainties), and A's axes add nothing to C (entry 17). D-030's principle — depth in one
place, do-no-harm elsewhere — carries over to Task 3, where the data-derived calibration is
independent of C's matching: it recovers a 1.21° off-grid sample (1.191 ± 0.025°) that spectral
matching returns as 1.02 (entries 31, 33).

**If wrong.** If C's pipeline fails on the test set in a way A's does not (the 2 disagreeing
items, or a warm-broad regime harder than our banks), the archived A CSV is the fallback and is
rebuilt byte for byte by `make_submission_a.py`. The 238/240 figure is C's measurement and has
not been re-run on our side.

---
