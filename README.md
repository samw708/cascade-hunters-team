# Cascade Hunters — team entry

MIC Hackathon 3, 15–17 December 2026. Challenge: [cascade-hunters](https://github.com/omniscale-ai/cascade-hunters) ·
[data](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) · [solver](https://github.com/omniscale-ai/tbg-ipt) ·
[submit](https://forms.gle/fUJh65WQHAHHuTGy5)

```bash
./scripts/setup.sh                      # uv venv (py3.12) + deps + ~300 MB dataset
./.venv/bin/python -m pytest -q         # contract tests
./.venv/bin/python scripts/make_submission.py --split dev --baseline   # reproduce 0.833
```

## Where the score actually is

Baseline on test: easy 99 / medium 96 / hard 71 near-hit, weighted 1:2:3 → **0.842**. Decompose the gap to 1.000:

| tier | weight × miss | share of headroom |
|---|---|---|
| easy | (1/6)(0.01) = 0.002 | 1 % |
| medium | (2/6)(0.04) = 0.013 | 8 % |
| **hard** | **(3/6)(0.29) = 0.145** | **92 %** |

Validate on hard items. Ignore easy. Only *near* hits score, so stop at "within tolerance" —
|Δθ| ≤ 0.02° is two grid steps and |Δε| ≤ 1 is one.

And the generator tells us which distortion does it (`_pseudo_set.py` docstring):

> the noise study shows that **random noise barely matters** and that **the axis distortions
> (miscalibrated) make the task hard**

The baseline assumes `nu = V_g / 9.5` with no charge-neutrality offset. The generator draws
`V_g = V_cnp + nu·dV_per_nu + c_nl·nu²` and samples the spectrum at `V − dE0 − gamma_tip·nu`.
At hard that is ±1.0 V of CNP offset, a 6 % lever-arm error, 1.6 V of curvature at ν = 4, and
±1.0 meV of bias offset. **Recovering those five numbers is the task.**

## Who owns what

One module each — the split is designed so nobody edits the same file.

| | Owner | File | Deliverable |
|---|---|---|---|
| **A** | axis / nuisance — **Samuel** | `src/ch_team/nuisance.py`, `simulate.py` | `fit_axes(pe) → AxisFit` |
| **B** | features | `src/ch_team/features.py` | `features(didv, bias, nu) → Features` + task-1 figures |
| **C** | inference | `src/ch_team/inference.py`, `harness.py` | posterior, σ, submission CSV, the scoreboard |
| **D** | real samples | `src/ch_team/realdata.py` | task-3 fits + argument, solver runs, this repo |

Before picking an approach, read [`docs/prior_art.md`](docs/prior_art.md) — prior editions of
this hackathon were won on the argument rather than a metric, and there are close published
analogues for both the nuisance problem and the IPT-bias problem.

`src/ch_team/interfaces.py` is the **contract** and is shared. Changing a signature there means
telling the other three first — everything else is built against it.

Branch as `a/<thing>`, `b/<thing>`, …; PR into `main`; tests must pass. Integrate on day 2, not
continuously.

## Documenting decisions

Every decision that shapes the entry goes in [`docs/decisions.md`](docs/decisions.md) as a `D-nnn`
entry, **before or with** the commit that acts on it. The log is append-only: a reversed decision
gets a new entry that supersedes the old one, never an edit.

Each entry states what breaks **if the decision is wrong**. That field is the point of the exercise
— it is what turns the log into the raw material for the submission writeup, and it is the field
people skip, so `scripts/decisions_gate.py` fails the build without it. Run it any time:

Alongside it, [`docs/log_c_ml.md`](docs/log_c_ml.md) is the **lab log** — append-only, one entry
per decision, run, ablation or failure mode, each citing its exact command and seed, its exact
metrics (per level, per profile, cover2s, runtime), and any failure mode or Task 3 caveat. A number
we have not measured is written **not measured**, never left blank or inferred.

```bash
python scripts/decisions_gate.py        # no dependencies; also runs in CI and under pytest
python scripts/log_gate.py              # same, for the lab log
```

## Rules of engagement

**C is the only person who reports dev numbers.** Dev is 60 items — 20 per level, 5 per
(level, profile) cell. On dev the baseline scores hard (0.85) *above* medium (0.75), which cannot
be true in expectation; that is pure small-sample noise, and the organisers say outright not to
tune to it. Use `harness.bootstrap` and quote the interval, never the point estimate. Everyone
else reports **mechanism** ("this fixes CNP offset on the miscalibrated profile"), not deltas.
Four independent dev deltas is how a team lands below baseline on test while believing it is ahead.

**Compute is not a constraint; latency is.** The forward model renders in 3.5 ms (100k augmented
samples ≈ 1 min on 8 cores) and the whole baseline runs in seconds — no GPU anywhere, and none
would help. The one slow thing is new theory points with `tbg-ipt`: ~20 min per cascade on 12
cores, CPU-bound numba. D launches those on day 1 or not at all.

**A is measurable, so measure it.** The organisers hide the instrument parameters, but the
generator is public: `ch_team.simulate.draw()` mints labelled items with the true `V_cnp`,
`dV_per_nu`, `c_nl`, `dE0`, `gamma_tip` and `nu_true` at ~19 ms each. Score any axis fit with
`nuisance.axis_error` and report `nu_rms` / `nu_max`, not a dev delta.

Measured on 60 labelled hard/miscalibrated items, the baseline's assumed `nu = V_g / 9.5` is off by
**median RMS 0.184, median worst-column 0.347** — against a theory grid with 0.1 steps rendered at
`max_nu_gap = 0.151`. **100 %** of items are wrong by more than half a grid step somewhere, and
100 % exceed `max_nu_gap`. Every column at large |ν| is attributed to the wrong theory filling.
That is the mechanism behind the lost hard-tier points, in one number.

**Never commit data.** It lives in the Hugging Face cache; `data/`, `*.npy`, `*.npz` are ignored.

## Deliverables

1. CSV: one row per test item — `id, theta, eps, w0w1` (+ optional `*_sigma`).
2. **A public repo link that reproduces it** — required, not optional. A late repo is a
   disqualified submission, not a lower score. Leave day-3 afternoon empty.
   > ⚠️ This repo is **private** while we work. It must be flipped before submitting:
   > `gh repo edit samw708/cascade-hunters-team --visibility public --accept-visibility-change-consequences`
3. Task 1 and task 3 writeups in `docs/`.

## Timeline

| when | what |
|---|---|
| Day 1 AM | freeze `interfaces.py`; D launches solver; C ships the hard-tier scoreboard |
| Day 1 PM → Day 2 AM | A, B, D build in parallel against stubs |
| Day 2 PM | integrate A+B into C; first honest hard-tier number |
| Day 3 AM | D writes task 3; C freezes the submission; README for reproducibility |
| Day 3 PM | **empty on purpose** |
