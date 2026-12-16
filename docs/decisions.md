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
*2026-12-15 · Samuel · active*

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
*2026-12-15 · Samuel · active*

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

## D-021 — QMC bias from cascade_plot_2 only; solver only for task-3 checks; hu2025 refused
*2026-12-15 · D · active*

**Context.** `qmc_bias()` needed a reference, D had to decide on overnight `tbg-ipt` runs, and the
task-3 dataset list mixed STM maps with other observables.

**Decision.** (1) No interior grid-filling with `tbg-ipt`: task 2 uses the 86 shipped cascades.
Solver time goes only to task-3 mechanism checks, always with `--maxit 200` and `IPT_TERMS=lmf`
(the shipped grid's mean field): first one validation run on a shipped point (θ = 1.06°, ε = 6,
w0/w1 = 0.8, 11.6 K) that must reproduce the shipped `.npz`; then the same point at T = 6 K. θ =
1.12–1.14° is **not** run: `cascade_hunters.params` refuses θ > 1.10° and extrapolating the
Călugăru tables ourselves would be inventing inputs. (2) Of the 10 CT-QMC files in `theory/qmc/`, only
`cascade_plot_2` (THF, no strain, 11.6 K, symmetric phase) is compared with IPT; the other 9 are
listed in `realdata.NOT_COMPARABLE` with the reason. Its IPT twins are `th1.04_xi10_eps6` and
`th1.06_xi10_eps6`. (3) `hu2025` joins `xiao2026` and `yu2022` as refused (different observable).
Fitted: `wong2020`, `oh2021`, `choi2021natphys`, `zhang2026` (flagged as spatially averaged). Owner C
independently uses the same four and leaves out the same three. (4) Wong 2020 Fig. 1 and Oh 2021 are
both labelled "Device A", but their metadata differ: 1.06° vs 1.13°, 9.48 vs 12.12 V/ν, ~6 K vs
0.25 K, no strain stated vs 0.4 % heterostrain (`realdata.DEVICE_A`). The consistency check is run,
and an "inconsistent" result is reported as a finding, not treated as a bug.

**Why.** (1) The grid gaps are odd ε at w0/w1 0.7/0.9, already covered by the |Δε| ≤ 1 tolerance
and by D-018. A run at θ = 1.05° (QMC #2's exact point) is unnecessary: the 1.04° and 1.06°
neighbours give identical pinned windows for ν in (0,3) and differ by one grid step (0.1) in (3,4).
The real data are 0.2–6 K against an 11.6 K grid, so a 6 K run at a shipped point is the cheapest
direct test of whether temperature changes the windows the fit reads. `--maxit 200`: the kit's
loader skips any point saved with `converged=False`, so an under-iterated run silently loses
fillings. (2) QMC #2's U, W1 and J (57.95, 44.03, 16.38 meV) sit between those two grid points
(57.75/43.09/16.16 and 58.16/44.97/16.61). The other sets differ in model, strain, phase or
temperature, which IPT cannot represent. (3) `hu2025` is reflectance of a WSe2 sensor vs photon
energy; its own meta says "This is NOT dI/dV".

Result at the 4 meV pinning rule of `tbg-ipt/checks/lorenzo_compare.py`, total A = A_f + A_c: IPT
windows are 0.30–0.42 narrower in ν and resets 0.10–0.11 earlier than QMC, while QMC's own ±ν sides
agree within 0.03. No ε in 4–10 reproduces QMC's width (IPT max 0.48 vs QMC 0.76) and IPT resets move
0.001 per unit ε, so the bias is **censored**: ε read off real data through IPT is refused as
*biased*. Same sign and size at 3 and 5 meV. This is a single-point calibration at (1.05°, ε = 6).

**If wrong.** If the bias were smaller at other θ/ε, refusing ε for every real sample discards a
usable estimate; re-check if a second like-for-like QMC point appears. If the 1.04°/1.06° bracket
hid structure at 1.05°, the window numbers move by at most one IPT grid step (0.1 in ν), far below the
0.30–0.42 gap. If the validation run does not reproduce the shipped cascade, every solver result is
unusable and the T = 6 K run is not launched. If temperature turns out to matter, every task-3 fit
against the 11.6 K grid carries an unmodelled temperature bias on top of the IPT one. Skipping
1.12–1.14° means oh2021 stays outside the grid and its θ can only come out at the 1.10° edge. *(The θ ≤ 1.10° cap
in (1) is amended by D-025.)* If hu2025
were usable via its compressibility sawtooth, task 3 loses one sample.

---

## D-022 — Real-data fits: panel_meta contract, validated panels, free + pinned axes, no real-data sigmas
*2026-12-15 · D · active*

**Context.** C's `origin/c/inference` (`d6e6046`) shipped `infer(pe, axes, bias_mask, dv_rel_tol,
vcnp_tol)` with real-data support. We ran it against `realdata.fit_experiment()` and found a
contract mismatch, plus three choices that need to be made explicitly.

**Decision.** (1) `realdata.build_pe` forwards the twist-stripped panel metadata as `pe["panel_meta"]`
as well as `pe["meta"]`. (2) `fit_experiment()` defaults to the five panels C validated
(`wong2020` fig1c_low_res / fig1c_high_res, `oh2021` fig1c, `choi2021natphys` fig4a, `zhang2026`
fig1b). `wong2020` fig3a/fig3b and `oh2021` fig1d stay reachable via `key=`, labelled "unvalidated".
(3) Every panel is fitted twice, with free axes and with axes pinned to the authors' gate calibration
(`dv_rel_tol=0.01`, `vcnp_tol=0.5`). Both are reported, pinned is primary, and `axis_sensitive`
flags panels where the two land in different tolerance boxes. (4) C's `*_sigma` values are never
used for real-data verdicts (`sigmas_trusted=False`). (5) The optional overnight solver run moves from
(1.06°, ε = 8, w0/w1 = 0.8, 6 K) to (1.06°, ε = 4, w0/w1 = 0.7, 6 K).

**Why.** (1) C reads the calibration only from `pe["panel_meta"]`. Without it C silently assumes the
pseudo-experiment axis (9.5 V/ν). Measured on choi2021 (true 1.29 V/ν): our old `pe` fitted 8.44 V/ν
and θ = 1.04, ε = 7, w0/w1 = 0.8; with `panel_meta` it fits 1.25 V/ν. (2) Only those panels have
been run through C's code; fig3 is a different device with 0.2 % strain. (3) With free axes, IPT's
bias can stretch the lever arm instead of showing up as misfit (C: Wong's dv went to the +15 % bound).
Pinning uses `gate_to_filling`, never `twist_angle_deg`, but Wong's calibration was read off figure
ticks (~±0.5 V), so reporting both keeps the choice visible. (4) C states the real-data sigmas come
from synthetic-only floors with no solver-bias term; on oh2021, 1.08 ± 0.005° is 10σ from the
authors' 1.13°. (5) C's pinned fit of wong2020 fig1c_low_res lands at (1.06°, 4, 0.7), so a 6 K run
there tests temperature where the real fit actually sits. The target came from a blind fit, not from
the authors' angle. Both solver parameter files match the shipped grid files (max diff 1.4e-14).

Live check (C's `infer` plugged into our `fit_experiment`, 5 panels, 10 fits): no crashes, no missing
keys, 0 twist-angle leaks. Pinned fits: wong low_res (1.06, 4, 0.7), wong high_res (1.00, 4, 0.8),
oh2021 (1.08, 8, 0.7), choi (1.06, 9, 0.7), zhang (1.00, 4, 0.7). Wong vs Oh is **inconsistent**
(Δε = −4 for both Wong panels), which matches D-021's "ε refused: biased".

**If wrong.** If C changes where `infer` reads the calibration, (1) silently breaks again; the test
`test_pe_forwards_stripped_panel_meta` only checks our side. If the authors' calibrations are off by
more than the pin tolerance, pinned fits are confidently wrong and free fits are the better primary.
If unvalidated panels are actually fine, Task 3 loses three panels of evidence. Ignoring sigmas means
no real-data θ can be called imprecise until C adds a calibrated bias term, so a genuinely noisy θ
would show as "provisional", not "refused". If temperature doesn't matter at (1.06, 4, 0.7), the run
costs one night of compute and tells us nothing extra.

---

## D-023 — 6 K solver runs: no evidence that 6 vs 11.6 K thermal smearing matters (symmetric phase only)
*2026-12-15 · D · active*

**Context.** D-021 planned one validation run and 6 K runs to test whether the 11.6 K IPT grid
carries a temperature bias against 0.2–6 K STM data. Validation passed (39/39 points, gap 0.10,
resets identical to the shipped file). The two 6 K sweeps (θ 1.06°, ε 6, w0/w1 0.8 and θ 1.06°,
ε 4, w0/w1 0.7) lost 6 and 10 of 39 fillings to non-convergence, every one within 0.15 of a
window edge.

**Decision.** (1) The real-data writeup does not treat temperature as an explanation of the misfit
or as a correction term. The finding is scoped to "thermal smearing between 6 K and 11.6 K in the
symmetric phase", and it is explicitly **not** a statement about 0.25–0.4 K ordered-phase physics
in Oh, Choi or Zhang. (2) No further 6 K runs during the hackathon. (3) Step D's comparison prints
missing points, raw windows and reset brackets, and never skips a window missing on one side.

**Why.** Only one 6 K window is as tightly bracketed as at 11.6 K (ε6, k = 0), and it moves by
0.00. Every reset shift above 0.1 sits in a 0.3–0.4 bracket made by missing points. In a
Baseline-style 2D correlation with wong2020 fig1c (both panels, pinned and nominal axes), 6 K minus
11.6 K-with-the-same-holes is −0.007 to +0.028 in r, with mixed sign. That is no larger than the
hole artefact itself (up to 0.034) and far from the best shipped match (0.19–0.21). Commands and
tables are in `docs/worklog_d.md` section 8.

**If wrong.** If the non-converged fillings hide a real shift of about 0.15 at the resets, the
11.6 K grid carries a temperature bias of up to a third of the IPT–QMC gap (0.30–0.42), and fits
that read reset positions are off by that much. Re-converging those fillings (more iterations or a
different start, against D-021's fixed `--maxit 200`) would settle it. Ordered-phase effects at
0.25 K are untested by construction.

---

## D-024 — Audit fixes to realdata: blind vs post-fit verdicts, per-panel pins, allowlisted panel_meta
*2026-12-15 · D · active*

**Context.** An independent audit of `realdata.py` found seven defects: a QMC row-order bug, gap
inflation in `by_interval()`, a wrong ε lower bound on a non-monotonic curve, a pin tolerance in
volts that was not a pin on low-lever-arm devices, a twist-angle leak on zhang2026/fig1b, circular
"supported" θ verdicts, and a one-boolean consistency check. Two sentences in D-022 and the
worklog were also wrong: D-021 does not predict Wong's low ε = 4, and Oh's 1.08° is the top of the
w0/w1 = 0.7 slice.

**Decision.** Amends D-022 (3) and (4). (1) `PIN = dict(dv_rel_tol=0.01, vcnp_tol_nu=0.05)`.
`pin_kwargs()` converts that to volts per panel (0.05 × V/ν). (2) `build_pe` forwards only
`PANEL_META_ALLOW` keys, asserts no "twist" anywhere in the fit input, and refuses panels without
`bias/gate/didv`. `panel_flags()` reports field ≠ 0, < 2 ν span and bias-dependent filling.
(3) `blind_verdicts()` never sees the authors' angle: ε refused/biased, θ provisional (kind
boundary-capped / axis-sensitive / uncalibrated-sigma, never "supported"), w0/w1
refused/uncalibrated. `post_fit_check()` alone compares with `twist_angle_deg`.
(4) `consistency_check()` reports θ, ε and w0/w1 separately for three pairs, including the
intra-device wong low_res vs high_res control. (5) `qmc_bias()` reports `unachievable_on_grid` and
no lower bound when IPT's width(ε) peaks inside the grid. It adds `strain_control` (QMC #3 − #2),
and `qmc_baseline_check()` scores QMC #2 through the kit's Baseline.

**Why.** The old 0.5 V pin was 0.39 ν on Choi and 0.22 ν on Zhang, looser than C's free-axis
bound (±0.211 ν). "Supported" from a match with the authors' angle used the answer as evidence.
A denylist missed `twist_angle_note`. QMC #2 through Baseline picks ε = 10 and ranks the true ε = 6
twins 48th and 55th of 86, with w0/w1 0.8 vs 0.9 only 0.03 apart in r: ε and w0/w1 read off an IPT
grid match are not calibrated. Strain (0.15 %) shrinks QMC windows by 0.15–0.35 and moves resets
0.08–0.14 earlier, matching IPT's bias in sign and size, so narrow windows in real data cannot be
attributed to the solver alone. The row and fragment fixes leave every published `qmc_bias()`
number unchanged.

**If wrong.** If C's `infer` reads panel_meta keys outside the allowlist, it now silently loses
them. Re-check when C's code lands. If 0.05 ν is tighter than the real calibration error (Wong:
±0.5 V read off ticks ≈ 0.05 ν; Choi: ±0.05 V ≈ 0.04 ν), pinned fits are confidently wrong and the
free fit should be primary. If QMC #3 differs from #2 in θ or ε as well as strain (the README does
not say), `strain_control` mixes the two. If the 2 ν zoom-in threshold is too strict, useful
partial panels get flagged.

---

## D-025 — Off-grid 11.6 K sweeps at θ = 1.12, 1.14, 1.16° (ε 6, 8) from validated Călugăru table rows; still no 2 K
*2026-12-16 · D · active*

**Context.** D-021 (1) capped solver runs at θ ≤ 1.10° because `cascade_hunters.params` refuses
θ > 1.10° and building inputs from the Călugăru tables ourselves looked like inventing them. Samuel's
off-grid finding (`a/axis-fit` logs 31 and 33, team report 16 Dec; not re-computed on this branch)
shows a sample beyond the top grid edge does **not** saturate at the edge: C's matcher lands it
*inside* the grid with high confidence (synthetic Δ = +0.04° past the edge: 94 % interior, mean
θ = 1.029° vs true 1.10°, median max_p 0.89–1.00; real Wong Ext. Data Fig. 4b at 1.21° returns
θ = 1.02°, max_p = 0.56). So an off-grid sample like oh2021 (1.13°) cannot be diagnosed by edge
saturation, and the grid has to extend past 1.10°. Samuel is not splitting the runs, so D runs all
six.

**Decision.** Amends D-021 (1). (1) Build IPT_PARAMS for θ = 1.12, 1.14, 1.16° at w0/w1 = 0.8,
ξ = 10 nm, ε = 6 and 8 with `scripts/build_offgrid_params.py`. The script reads the w0/w1 = 0.8
single-particle row and the ξ = 10 nm interaction column directly from `tables_for_arxiv_2.pdf`
(arXiv:2303.03429 e-print). The tables step in 0.02°, so these are table nodes
(`theta_interpolated: false`). Each page pair is anchored by its caption θ and its page index, and
a mismatch aborts. (2) Gate: the script must reproduce every `thf` value (16 keys, 12 of them from
the table) and every numeric `single_particle` / `interaction` / `coulomb` value of the shipped
`th1.06_xi10_eps6` **and** `th1.10_xi10_eps6` to < 1e-4, or it writes nothing. Result: max |diff|
= 0 on both (also 0 on the shipped ε = 8 files). (3) Run all six sweeps with the organisers' grid
settings copied from `tbg-ipt/scripts/grid_2026-12-11.sh`: `IPT_TERMS=lmf`, T = 11.6 K, ν 0..4.0
step 0.1, ±300 meV, `--maxit 200`, then `src/fill.py` on each folder. Order: th1.12_eps6,
th1.14_eps6, th1.12_eps8, th1.14_eps8, th1.16_eps6, th1.16_eps8, so Oh's 1.13° bracket finishes
first. Output goes in `runs/` (gitignored). (4) **No 2 K runs.**

**Why.** (1) The parameters are not extrapolated or invented. They are the published table rows,
run through the exact formulas of the shipped files, and the zero-difference gate on two shipped
angles shows the extraction and formulas match what the organisers used. (3) Same settings as the
shipped grid, `fill.py` included, so the new cascades are comparable to the 86 shipped ones and are
not a new solver configuration. ε = 6 and 8 bracket QMC #2's ε and C's fits without spending time
on 4 and 10. (4) D-023 found no 6 vs 11.6 K effect in the symmetric phase that the data can
resolve. The low-T physics IPT misses is the ordered phase (QMC `cascade_plot_5`, 5.8 K), which no
temperature setting adds to IPT. k_B · 2 K = 0.17 meV is below the solver's frequency step
(`--dw 0.25` meV). The 6 K sweeps already lost 6–10 of 39 fillings to non-convergence, and 2 K
would lose more.

**If wrong.** If the PDF text order changes for some angle (the pypdf quirk), the caption/index
anchor aborts rather than mislabelling; the gate only checks 1.06° and 1.10°, so a row-shift that
affects only higher pages would pass. The per-row length checks (15 single-particle, 25 ξ
columns) limit that. If these off-grid cascades enter a task-2 grid by accident, they break D-021's
"86 shipped cascades only" rule for task 2; they are for task 3 (oh2021 bracket) only. If fill.py
seeds a reset point onto the wrong branch, a window edge moves by one ν step (0.1); `fill.py` logs
the spread to `alt/`. If ordered-phase physics dominates Oh at 0.25 K, an interior θ fit at
1.12–1.14° is still a symmetric-phase fit and θ stays *provisional*.


## D-026 — Off-grid Oh result: the 92-cascade library does not localise 1.13°; `infer_diagnostics` / `NoFitError` contract for real data
*2026-12-16 · D · active*

**Context.** The six D-025 sweeps finished (`runs/offgrid_11p6K.log`, "queue finished"; one restart
after a full disk). C's `main` (merged 16 Dec) now exposes `infer_diagnostics` → (Prediction,
AxisFit, {r_star, at_bound, kept_frac}). It raises `NoFitError` instead of returning a uniform
fake, and it takes `CascadeMatcher(extra_cascades=...)` / `load_extra_npz`. Sam ran
th1.12_xi10_eps8 independently on another machine.

**Decision.** (1) Pack the six sweeps with the organisers' `export_hf.export_grid` (staged symlinks
`runs/offgrid_stage/th<θ>_xi10_eps<ε>` → `runs/offgrid_hf/theory/ipt/`). Use them only in task 3,
through `CascadeMatcher(extra_cascades=...)` (92 cascades). Task 2 stays on the 86 shipped
cascades (D-021). (2) Record the Oh result as: **θ provisional (boundary-capped), not localised.**
The pinned fit moves from th1.08_w0.7_eps8 (r* 0.319) to the new edge th1.16_xi10_eps8 (r* 0.322,
`at_bound = θ`, max_p 0.997). The move survives a |ν| ≤ 3.5 mask. Dropping 1.16° sends the fit
back to th1.08_w0.7_eps8, and 1.12° gets no weight. In-grid controls (Wong low_res, Choi) keep θ,
ε and the top-1 cascade. (3) Cross-machine diff (ours vs Sam, th1.12_xi10_eps8):
- `params_json` is the same JSON (one trailing newline differs), with the same 40 ν points.
- max |ΔA_f| is 70.7 % of peak at ν = 1.70, and differs at 3.90 too: reset-edge bistability.
- The other 38 points agree to 0.10 % (A_f) and 0.08 % (A_c).
- `pinned_windows` (4 meV) are identical.
- We accept the cascade as machine-independent, with reset points uncertain by one ν step.
(4) The real-data contract in `realdata._run_backend`:
- Prefer `backend.infer_diagnostics`, then `infer`, then `predict`.
- Pack `r_star`, `at_bound` (and `kept_frac`) into `fits[mode]`.
- Catch `NoFitError` (the backend's own class or `ch_team.inference.NoFitError`) per mode. A panel
  with no scorable mode returns `status = "unfit"`, the reason in `refused_why` / `unfit_why`, and
  `blind_verdicts = {all: refused/unfit}`. A panel with one unfit mode keeps the other.
- Any other exception still raises. oh2021/fig1d is the live case (1.6 ν zoom-in).

**Why.** (1) The organisers' packer and C's own loader mean the extras are rendered exactly like
the shipped cascades. The one difference is C's 0.251 ν gap allowance for extras, which covers the
0.2 gaps left where ν = 1.70 did not converge at 1.14/1.16°, ε 6. (2) A posterior that jumps to
whichever θ is the library edge, for Δr* = +0.003 and with the neighbouring 1.12/1.14 nodes
ignored, shows misspecification, not a measurement of 1.13°. Calling it "Oh fits 1.16°" would
overclaim. Calling it "agrees with 1.13" would be circular. (3) The disagreeing points are the two
where `fill.py` documents competing solutions, so the difference is physics of the solver, not
the machine. (4) A crash on one panel used to abort `consistency_check` and every downstream
table. A silent fallback would fake a fit. `unfit` with the reason is the honest middle, and
`r_star` / `at_bound` are what every real-data number must be quoted beside (task3_explore §3).

**If wrong.** If the 1.16° jump is real physics (Oh's θ above 1.16°), only sweeps at 1.18–1.20°
would show it. The fit would then keep moving to the edge, which is indistinguishable from
edge-seeking without a better model. If w0/w1 = 0.7 extras at 1.12–1.16° existed, Oh might stay on
0.7 and the jump could shrink; we ran only 0.8 (D-025). If C renames `NoFitError` or drops
`infer_diagnostics`, `_run_backend` falls back to `infer` / `predict` and NoFitError is no longer
caught by type; `test_nofit_error_gives_clean_unfit_status` imports C's class and fails first.
`post_fit_check` still uses the shipped θ range (1.00–1.10°), so on the 92 library Oh's +0.03°
reads `reported_outside_grid`, not `disagrees`.
