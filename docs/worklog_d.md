# Owner D work log: real data, QMC bias, solver

Branch `d/realdata-setup` · Owner D · MIC Hackathon 3, Cascade Hunters

> **Standing rule:** we update this log after every milestone or push on this branch, with the
> command we ran and a short excerpt of what it printed. Decisions themselves live in
> `docs/decisions.md`; this file is the record of what we did and what we saw.

D owns `src/ch_team/realdata.py`, `tests/test_realdata.py`, the Task 3 writeup and any solver runs.
Only C reports dev-set scores (D-010), so there are none here.

---

## How to reproduce

```bash
./scripts/setup.sh                              # Python 3.12 venv + dataset (~300 MB)
./.venv/bin/python -m pytest -q                 # expect: 23 passed
python3 scripts/decisions_gate.py               # expect: decisions gate: ok (22 entries)
```

```python
# ./.venv/bin/python
from ch_team.realdata import qmc_bias, fit_experiment, consistency_check
b = qmc_bias()                         # IPT vs CT-QMC cascade_plot_2, takes ~2 s
b["delta_width"], b["delta_reset"]     # IPT minus QMC, per window
b["censored"], b["scope"]              # True; single-point calibration note
fit_experiment("wong2020", bias=b)     # free + pinned fits; "pending" until C's code is merged
fit_experiment("hu2025")               # status "refused": different observable
consistency_check(b)["metadata_note"]  # Device A mismatch
```

---

## 1. Setup and baseline (Day 1, 15 Dec 2026)

These three numbers come from D's own terminal. They weren't re-run in the logged session.

```bash
./scripts/setup.sh                       # Python 3.12 .venv, 116 packages, ~299 MB dataset cache
./.venv/bin/python -m pytest -q          # 10 passed
./.venv/bin/python scripts/make_submission.py --split dev --baseline   # 0.833, matches the organisers
```

---

## 2. Phase 1: read-only audit

We read before writing anything. No files were edited in this phase.

### What the decision log already settled
The log held D-001 to D-020, so our first entry would be **D-021**. Three entries shape D's work:

- **D-014:** the solver is `tbg-ipt` pinned at commit `ea4a28b`, fetched by `scripts/get_solver.sh`.
- **D-017:** the IPT-vs-QMC bias is for Task 3 only. The pseudo-experiments were generated from
  IPT, so applying the bias to Tasks 1–2 would correct a bias that isn't there.
- **D-018:** C predicts on the full 126-cell grid. Only 86 cells have a shipped IPT cascade.

### The IPT grid
```python
ch.theory_index()    # 86 cascades, all at T = 11.6 K
```
The missing cells are odd ε (5, 7, 9) at w0/w1 = 0.7 and 0.9, plus θ = 1.10° at w0/w1 = 0.7,
which the kit marks as unstable.

### The QMC references
`theory/qmc/` has 10 data files in 9 folders. Only **`cascade_plot_2`** was computed under the same
conditions as the IPT grid: same model, 11.6 K, no strain, unordered phase.

| File | Why we can't compare it with IPT |
|---|---|
| cascade_plot_1 | different (8-band) model, 5.8 K |
| cascade_plot_3 | 0.15 % strain |
| cascade_plot_4 `_G`, `_K` | momentum-resolved, 0.15 % strain |
| cascade_plot_5 | ordered phase, 5.8 K |
| cascade_plot_6 | 46.4 K, no pinning at all |
| temperature_plot_1/2/3 | temperature scans at a fixed filling |

The QMC notes don't give θ or ε, so we matched interaction strengths instead:
```
QMC #2 (solver default) : U=57.95  W1=44.03  J=16.38
th1.04_xi10_eps6        : U=57.75  W1=43.09  J=16.16
th1.06_xi10_eps6        : U=58.16  W1=44.97  J=16.61
```
QMC #2 sits right between these two grid points: θ ≈ 1.05°, ε = 6, w0/w1 = 0.8.

### The real datasets
| Dataset | What it measures | Our call |
|---|---|---|
| wong2020, oh2021, choi2021natphys | STM dI/dV(V_b, V_g) | fit |
| zhang2026 | planar tunnelling, averaged over the whole sample | fit, flagged |
| hu2025 | optical reflectance of a WSe2 sensor (its meta says "This is NOT dI/dV") | refuse |
| xiao2026 | quantum twisting microscope | refuse |
| yu2022 | scanning SET, local compressibility | refuse |

Both Wong 2020 Fig. 1 and Oh 2021 call their sample "Device A". The metadata disagree on every count:

| | wong2020 fig1c | oh2021 fig1c |
|---|---|---|
| reported angle | 1.06° | 1.13° (outside the 1.00–1.10° grid) |
| gate volts per unit filling | 9.48 | 12.12 |
| temperature | ~6 K | 0.25 K |
| heterostrain | not stated | 0.4 % |

### The solver
We read `tbg-ipt` in a throwaway clone. Nothing was installed or run.
```bash
git clone https://github.com/omniscale-ai/tbg-ipt.git /tmp/tbg-ipt-audit/src_clone
git -C /tmp/tbg-ipt-audit/src_clone checkout ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a
sysctl -n hw.ncpu hw.perflevel0.physicalcpu machdep.cpu.brand_string   # 8, 4, Apple M1 (8 GB)
```
| Finding | Evidence |
|---|---|
| `--maxit 200` is needed | `sweep.py` saves a point that didn't converge as `converged=False`, and the kit's loader quietly skips it, leaving a hole in the cascade |
| `IPT_TERMS=lmf` is needed | the shipped grid's solver string: `mean field lmf (Hartree, W=(W1+W3)/2, V); no U2, t0=0` |
| θ is capped at 1.00–1.10° | `params.py` → `1.13 BLOCKED: 1.13 outside the grid 1.0..1.1` |
| 0.25 K is out of reach | thermal energy 0.02 meV < the 0.25 meV frequency step |
| 6 K should work | 0.52 meV ≈ 2 frequency steps; **not tested yet** |
| no warm start from the grid | `--seed` needs a `dm` array the shipped files don't store |
| ~30–45 min per cascade | our estimate from the README, not measured |

The organisers' own IPT-vs-QMC script, `checks/lorenzo_compare.py`, gave us the pinning rule we reuse.

---

## 3. Phase 2: implementation (commit `26773f8`)

### Pre-flight checks
- No existing test touches `realdata.py`. `vendor/` and `runs/` are gitignored.
- `hu2025` holds only `photon_energy_eV`, `gate`, `nu`, `dR_over_R0`, so we refuse it.
- The total spectrum is `A_f + A_c`: the solver sums 12 orbitals, and the kit splits them into
  4 f and 8 c. That matches `lorenzo_compare.py`.
- The two grid neighbours of QMC #2 agree, so we skipped the solver for this comparison:
  ```
  th1.04_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.5, 3.9)]
  th1.06_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.4, 3.8)]
  QMC#2 nu>0        [(0.174, 0.85), (1.138, 1.947), (2.217, 2.942), (3.246, 3.822)]
  QMC#2 |nu| (nu<0) [(0.175, 0.85), (1.166, 1.947), (2.217, 2.942), (3.272, 3.823)]
  ```

### `qmc_bias()`: how wrong is IPT?
A **pinned window** is a range of filling where the strongest peak sits at zero energy (within 4 meV,
searched inside ±60 meV). The **reset** is where the window ends and the peak jumps away.

| Window | QMC width | IPT width | Δ width (IPT − QMC) | Δ reset (IPT − QMC) |
|---|---|---|---|---|
| 0 → 1 | 0.70 | 0.40 | −0.30 | −0.11 |
| 1 → 2 | 0.82 | 0.40 | −0.42 | −0.11 |
| 2 → 3 | 0.75 | 0.40 | −0.35 | −0.10 |

```
qmc_side_gap_width   {0: 0.0008, 1: 0.0273, 2: -0.0002}
ipt_width_vs_eps     {4: 0.375, 5: 0.4, 6: 0.4, 7: 0.4167, 8: 0.45, 9: 0.4833, 10: 0.4667}
qmc_mean_width       0.7565
reset_slope_per_eps  0.00089
eps_equiv None | eps_bias None | censored True
thr 3.0: delta_width {0: -0.25, 1: -0.42, 2: -0.30}  delta_reset {0: -0.06, 1: -0.11, 2: -0.05}
thr 5.0: delta_width {0: -0.32, 1: -0.39, 2: -0.37}  delta_reset {0: -0.14, 1: -0.08, 2: -0.13}
```

What this tells us:
- **IPT's windows are about half as wide as QMC's, and they end about 0.1 earlier.**
- **This is bias, not noise.** QMC's positive and negative sides agree within 0.03.
- **No ε can fix it.** Across ε = 4–10, IPT's widest windows reach 0.48 against QMC's 0.76, and
  the resets barely move. The result is censored.
- **Verdict: ε read off real data is `refused: biased`.** The same holds at 3, 4 and 5 meV.

The 3 → 4 window is left out because the IPT grid stops at ν = 3.8–4.0.

### `fit_experiment()`: blind-fit skeleton
- Packs each STM panel into a `pe` dict (`bias`, `gate`, `didv`, optional `current`, `meta`).
- Removes `twist_angle_deg` from `meta` and asserts it didn't leak. The authors' angle is read only
  after the fit, as a check.
- Calls C's `inference.predict(pe)`. Until that exists, it returns `status = "pending"`.
- Returns `status = "refused"` for the three non-STM datasets and names what they measure.

```
wong2020  fig1c_high_res  pending ... {'eps': 'refused/biased', 'theta': 'pending/None', 'w0w1': 'pending/None'}
hu2025    REFUSED -> optical reflectance contrast dR/R0 of a WSe2 exciton sensor ...
xiao2026  REFUSED -> quantum twisting microscope ...
yu2022    REFUSED -> scanning single-electron transistor ...
```
`consistency_check()` compares wong2020 with oh2021 and carries the Device A table (`DEVICE_A`).

### Tests, decision, commit
`tests/test_realdata.py` adds 8 tests, including the sign convention
`eps_corrected = eps_fit - eps_bias` (fit 8, bias +2 → 6). We logged **D-021**.
```bash
git branch --show-current                      # d/realdata-setup
git diff src/ch_team/interfaces.py | wc -l     # 0
./.venv/bin/python -m pytest -q                # 18 passed
python3 scripts/decisions_gate.py              # decisions gate: ok (21 entries)
git commit -m "Implement qmc_bias, realdata skeleton, unit tests, and D-021"   # 26773f8
git push -u origin d/realdata-setup
```
Commit `ca77cfa` added the first version of this log.

---

## 4. C handoff and D-022 (commit after `c71452f`)

C pushed `origin/c/inference` (`d6e6046`) with `infer(pe, axes, bias_mask, dv_rel_tol, vcnp_tol)`.
We read it without switching branches (`git fetch`, `git show`, `git archive` into `/tmp/c-src`).

### What we found
C's code reads the gate calibration only from `pe["panel_meta"]`. Our `pe` had it under `pe["meta"]`,
so C quietly fell back to the pseudo-experiment axis (9.5 V/ν). On choi2021, whose real lever arm is
1.29 V/ν:

| `pe` passed to C's `infer()` | θ | ε | w0/w1 | fitted V/ν |
|---|---|---|---|---|
| ours before the fix | 1.04 | 7 | 0.8 | 8.44 (wrong by 6×) |
| with twist-stripped `panel_meta` | 1.06 | 9 | 0.7 | 1.25 |

### What we changed (D-022)
| | Change | Why |
|---|---|---|
| a | `build_pe` adds `pe["panel_meta"]` (twist angle stripped, asserted) | C reads the calibration from there |
| b | default panels = C's 5 validated ones; wong fig3a/fig3b and oh fig1d via `key=`, labelled "unvalidated" | only those were run through C's code |
| c | `verdicts(..., sigmas_trusted=False)` for real data | C's real-data sigmas have no solver-bias term |
| d | each panel fitted with free and pinned axes (`dv_rel_tol=0.01, vcnp_tol=0.5`); pinned is primary; `axis_sensitive` flag | free axes let IPT's bias stretch the lever arm |

5 new tests use a fake backend that records every `pe`. One old test had to change: a large
`eps_sigma` now only means "imprecise" when sigmas are trusted. Result: `23 passed`.

### Live check: our `fit_experiment()` with C's real `infer()`
C's module was loaded from `/tmp/c-src` as a swap-in backend. That copy was deleted afterwards.
```
dataset/panel            free (θ, ε, w)   pinned (θ, ε, w)  pinned dv  axis_sens  θ-check  verdicts eps/theta/w0w1
wong2020/fig1c_low_res   (1.08, 4, 0.9)   (1.06, 4, 0.7)      9.48     True      +0.00    refused:biased/supported/provisional
wong2020/fig1c_high_res  (1.02, 5, 0.8)   (1.00, 4, 0.8)      9.48     False     -0.06    refused:biased/provisional/provisional
oh2021/fig1c             (1.08, 8, 0.7)   (1.08, 8, 0.7)     12.16     False     -0.05    refused:biased/provisional/provisional
choi2021natphys/fig4a    (1.06, 9, 0.7)   (1.06, 9, 0.7)      1.29     False     +0.00    refused:biased/supported/provisional
zhang2026/fig1b          (1.00, 4, 0.7)   (1.00, 4, 0.7)      2.22     False     -0.06    refused:biased/provisional/provisional
hu2025 / xiao2026 / yu2022   REFUSED (different observable)
pe seen: 10 | twist leaks: 0 | missing panel_meta: 0 | errors: []
```
θ-check is fitted minus the authors' angle, read only after the fit. Consistency check (pinned):
```
wong2020/fig1c_low_res  vs oh2021/fig1c -> inconsistent  (Δθ -0.02, Δε -4, Δw 0.0)
wong2020/fig1c_high_res vs oh2021/fig1c -> inconsistent  (Δθ -0.08, Δε -4, Δw 0.1)
```
What this tells us:
- ε disagrees by 4 between two samples the papers both call "Device A". That is what D-021's
  "ε refused: biased" predicts.
- Two θ verdicts are "supported", and they come only from the post-fit angle check, not from any sigma.
- Oh lands at 1.08°, the highest it can reach given the grid's 1.10° ceiling and its 1.13° report.

### Solver parameter files (no compute)
```
runs/p_th1.06_eps6.json       vs th1.06_xi10_eps6       keys_equal=True max|diff|=0.0e+00 -> MATCH
runs/p_th1.06_w0.7_eps4.json  vs th1.06_w0.7_xi10_eps4  keys_equal=True max|diff|=1.4e-14 -> MATCH
```
`runs/` is gitignored. The optional overnight target moved to (1.06°, ε = 4, w0/w1 = 0.7, 6 K),
where C's pinned Wong fit lands.

---

## 5. Decision trail

| Call | Decision | If it's wrong |
|---|---|---|
| Solver pinned at `ea4a28b` | D-014 | Upstream deletes the commit; our local clone still works |
| QMC bias only on real data | D-017 | If some test items came from QMC rather than IPT, tasks 1–2 would need the correction too |
| Predict on all 126 cells | D-018 | Owned by C; it means we don't fill grid gaps with the solver |
| Compare only with QMC #2 (θ 1.04/1.06 bracket) | D-021 | If the bias differs at other θ/ε, refusing ε everywhere throws away a usable estimate. The bracket can shift windows by at most 0.1, well below the 0.30–0.42 gap |
| Refuse hu2025 (with xiao2026, yu2022) | D-021 | If its compressibility sawtooth turns out usable, Task 3 loses one sample |
| Solver only for Task-3 checks (`--maxit 200`, `IPT_TERMS=lmf`, validation then 6 K, no θ > 1.10°) | D-021 | If validation doesn't reproduce the shipped cascade, no solver result is usable. If temperature matters, every real-data fit against the 11.6 K grid carries a second bias |
| `panel_meta` contract, validated panels, free + pinned axes, no real-data sigmas, 6 K target at (1.06, 4, 0.7) | D-022 | If C moves where it reads the calibration, the fix silently breaks. If the authors' calibrations are off by more than the pin, pinned fits are confidently wrong. A noisy θ shows as "provisional", not "refused" |

---

## 6. Known limitations

- **Single-point calibration.** The ε bias is measured only at θ ≈ 1.05°, ε = 6, w0/w1 = 0.8,
  11.6 K, no strain. Applying it elsewhere is an assumption.
- **Temperature gap.** Real STM data are at 0.2–6 K, while every IPT cascade is at 11.6 K.
- **θ > 1.10° is blocked.** `params.py` refuses it, so oh2021's reported 1.13° can only come out
  at the grid edge.
- **"Device A" isn't confirmed as one device.** wong2020 and oh2021 differ in angle, lever arm,
  temperature and strain. If their fits disagree, we report that as a finding.
- **No strain or ordered phases in IPT.** This affects wong2020 Fig. 3 (0.2 %) and oh2021 (0.4 %).
- **No usable real-data error bars yet.** C's sigmas are ignored (D-022) until a calibrated
  solver-bias term exists.
- **Pinned axes trust the papers' calibrations**, which for Wong were read off figure ticks (~±0.5 V).

---

## 7. Overnight runbook (Steps A–D)

For a fresh Claude session. **Run this only when the laptop is plugged in.** Everything runs from the
repo root on branch `d/realdata-setup`. Solver output goes to `runs/`, which is gitignored: never
commit it. Rules: always `--maxit 200` and `IPT_TERMS=lmf`. Never θ > 1.10° or T below 6 K.

**Step A: get the solver, re-check parameters, time one point (~5 min).**
```bash
cd ~/cascade-hunters-team && git checkout d/realdata-setup && git pull
./scripts/get_solver.sh                      # clones tbg-ipt @ ea4a28b into vendor/, installs numba
mkdir -p runs
./.venv/bin/python - <<'EOF'
from cascade_hunters.params import write_params
import cascade_hunters as ch, numpy as np, json
for out, kw, shipped in [("runs/p_th1.06_eps6.json", dict(theta=1.06, eps=6, w0w1=0.8), "th1.06_xi10_eps6"),
                         ("runs/p_th1.06_w0.7_eps4.json", dict(theta=1.06, eps=4, w0w1=0.7), "th1.06_w0.7_xi10_eps4")]:
    P = write_params(out, **kw)["thf"]
    S = json.loads(str(np.load(ch.data_dir()/f"theory/ipt/{shipped}.npz")["params_json"]))["thf"]
    print(out, "MATCH" if set(P) == set(S) and max(abs(P[k]-S[k]) for k in S) < 1e-9 else "MISMATCH")
EOF
time IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json \
  ./.venv/bin/python vendor/tbg-ipt/src/dmft_ipt.py 0.5 --maxit 200 --out runs/smoke_nu05.npz
```
Stop if either file says MISMATCH. Abort the solver plan if numba or Apple Silicon problems take
more than ~15 min to fix. Note the timing; the first run includes ~30 s of numba compilation.

**Step B: validation sweep on a shipped point (~30–45 min, estimated).**
```bash
caffeinate -i env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json \
  ./.venv/bin/python vendor/tbg-ipt/src/sweep.py --start 0 --stop 3.8 --step 0.1 --T 11.6 \
  --maxit 200 --dir runs/val_th1.06_eps6_T11.6 2>&1 | tee runs/val.log
./.venv/bin/python - <<'EOF'
import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from ch_team.realdata import pinned_windows, by_interval
ours = TheoryCascade.load("runs/val_th1.06_eps6_T11.6")
ship = ch.load_theory("th1.06_xi10_eps6", mirror=False)
R = lambda c: {k: v["reset"] for k, v in by_interval(pinned_windows(c.nu, c.w, c.Af + c.Ac)).items()}
ro, rs = R(ours), R(ship)
ok = (len(ours.nu) == 39 and ours.meta["max_dnu"] <= 0.151 and set(ro) == set(rs)
      and all(abs(ro[k] - rs[k]) <= 0.051 for k in rs))
print("points", len(ours.nu), "| max gap", ours.meta["max_dnu"], "| resets ours", ro, "| ship", rs)
print("VALIDATION", "PASS" if ok else "FAIL")
EOF
```
Pass means 39 converged points, a filling gap of at most 0.151, and every reset within 0.05 of
the shipped file. **If it prints FAIL, do not run Step C.** Log the failure instead.

**Step C: overnight 6 K runs (only after PASS; ~45 min each).**
```bash
nohup caffeinate -i bash -c '
  env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_eps6.json ./.venv/bin/python vendor/tbg-ipt/src/sweep.py \
    --start 0 --stop 3.8 --step 0.1 --T 6.0 --maxit 200 --dir runs/th1.06_eps6_T6
  env IPT_NPROC=8 IPT_TERMS=lmf IPT_PARAMS=runs/p_th1.06_w0.7_eps4.json ./.venv/bin/python vendor/tbg-ipt/src/sweep.py \
    --start 0 --stop 3.8 --step 0.1 --T 6.0 --maxit 200 --dir runs/th1.06_w0.7_eps4_T6
' > runs/overnight.log 2>&1 &
```
- Run 1 (θ 1.06°, ε 6, w0/w1 0.8) sits next to the QMC point.
- Run 2 (θ 1.06°, ε 4, w0/w1 0.7) is where C's pinned Wong fit lands (D-022).
- Check progress with `tail -f runs/overnight.log`. Look for `NOT conv` lines.

**Step D: morning comparison, 6 K vs the shipped 11.6 K (seconds).**
```bash
./.venv/bin/python - <<'EOF'
import cascade_hunters as ch
from cascade_hunters._pseudoexp import TheoryCascade
from ch_team.realdata import pinned_windows, by_interval
W = lambda c: by_interval(pinned_windows(c.nu, c.w, c.Af + c.Ac))
for run, shipped in [("runs/th1.06_eps6_T6", "th1.06_xi10_eps6"), ("runs/th1.06_w0.7_eps4_T6", "th1.06_w0.7_xi10_eps4")]:
    t6, t11 = TheoryCascade.load(run), ch.load_theory(shipped, mirror=False)
    a, b = W(t6), W(t11)
    print(f"{run}: {len(t6.nu)} converged points, max gap {t6.meta['max_dnu']}")
    for k in (0, 1, 2):
        if k in a and k in b:
            print(f"  window {k}->{k+1}: width 6K {a[k]['width']:.2f} vs 11.6K {b[k]['width']:.2f}"
                  f" | reset 6K {a[k]['reset']:.2f} vs 11.6K {b[k]['reset']:.2f}")
EOF
```
Rule, written before seeing any result: if every width and reset moves by **≤ 0.1** (one IPT grid
step), temperature does not explain the real-data misfit at our resolution. If any moves by
**> 0.1**, it matters: log a new D-nnn entry, and compare the size with the IPT–QMC gap (0.30–0.42).
Then add the commands and output to this log, run `pytest` and `decisions_gate.py`, and commit only
`docs/` and code. Never commit `runs/` or `vendor/`.

Still waiting on C's code reaching `main` (or a merge) so `fit_experiment()` uses C's `infer` by
default. Until then, pass `backend=` as in section 4.
