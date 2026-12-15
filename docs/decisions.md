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
*2026-12-15 · Samuel · active*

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

