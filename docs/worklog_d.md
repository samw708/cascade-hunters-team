# Owner D work log: branch `d/realdata-setup`

> **Standing rule:** update this log after every milestone or push on this branch, with the
> command run and a short excerpt of its output. Decisions go in `docs/decisions.md` (D-nnn);
> this file records *what was done and what it printed*.

Owner D's files: `src/ch_team/realdata.py`, `tests/test_realdata.py`, Task 3 docs, solver runs.
Dev-set scores are reported only by C (D-010), so none appear here.

---

## 1. Setup and baseline (Day 1, 15 Dec 2026)

Reported by D from their own terminal:

```bash
./scripts/setup.sh                       # uv, Python 3.12 .venv, 116 packages, ~299 MB HF dataset cache
./.venv/bin/python -m pytest -q          # 10 passed
./.venv/bin/python scripts/make_submission.py --split dev --baseline   # 0.833 (matches organisers)
```

---

## 2. Phase 1: read-only audit (no files edited)

### 2.1 Team docs
Read `README.md`, `docs/prior_art.md`, `docs/decisions.md`, `src/ch_team/interfaces.py`,
`src/ch_team/realdata.py`. The decision log had D-001 to D-020, so **our next number was D-021**.
The entries that matter for D:
- **D-017:** `qmc_bias()` is for Task 3 (real data) only. It must never be applied to Tasks 1–2,
  because the pseudo-experiments were generated from IPT itself.
- **D-018:** C predicts on the full 126-cell grid; only 86 cells have shipped IPT cascades.
- **D-014:** solver = `tbg-ipt` pinned at commit `ea4a28b`, fetched by `scripts/get_solver.sh`.

### 2.2 IPT theory grid
```python
idx = ch.theory_index()   # 86 IPT cascades, all T = 11.6 K, xi = 10 nm
```
```
(1.0, 0.7) [4, 6, 8, 10]      (1.0, 0.8) [4, 5, 6, 7, 8, 9, 10]   ...   (1.1, 0.8) [4..10]   (1.1, 0.9) [4, 6, 8, 10]
```
Gaps: odd ε (5, 7, 9) at w0/w1 = 0.7 and 0.9, and θ = 1.10° with w0/w1 = 0.7 (marked "unstable").

### 2.3 QMC reference audit (`theory/qmc/`, `for_ai.pdf`)
10 data files in 9 folders. Only **`cascade_plot_2`** matches IPT's conditions (same model, 11.6 K,
no strain, unordered phase). The other 9 and why they are not comparable:

| File | Mismatch |
|---|---|
| cascade_plot_1 | different (8-band) model, 5.8 K |
| cascade_plot_3 | 0.15 % strain |
| cascade_plot_4 `_G`, `_K` | momentum-resolved, 0.15 % strain |
| cascade_plot_5 | ordered phase, 5.8 K |
| cascade_plot_6 | 46.4 K, no pinning |
| temperature_plot_1/2/3 | scans over temperature at fixed filling |

The PDF gives no θ/ε for QMC #2, so we matched its interaction strengths to the grid:
```
QMC #2 / solver default : U=57.95  W1=44.03  J=16.38
th1.04_xi10_eps6        : U=57.75  W1=43.09  J=16.16
th1.06_xi10_eps6        : U=58.16  W1=44.97  J=16.61
```
So QMC #2 sits between **`th1.04_xi10_eps6` and `th1.06_xi10_eps6`** (θ ≈ 1.05°, ε = 6, w0/w1 = 0.8).

### 2.4 Real datasets
```python
ch.list_experiments(); ch.load_experiment(ds, panel)["panel_meta"]
```
| Dataset | What it is | Use |
|---|---|---|
| wong2020, oh2021, choi2021natphys | STM dI/dV(V_b, V_g) | fit |
| zhang2026 | planar tunnelling, averaged over whole sample | fit, flagged |
| hu2025 | optical reflectance of a WSe2 sensor (meta: "This is NOT dI/dV") | refuse |
| xiao2026 | quantum twisting microscope | refuse |
| yu2022 | scanning SET, local compressibility | refuse |

"Device A" mismatch (both papers use that label; values from each `panel_meta`):

| | wong2020 fig1c | oh2021 fig1c |
|---|---|---|
| reported angle | 1.06° | 1.13° (outside 1.00–1.10° grid) |
| gate V per unit filling | 9.48 | 12.12 |
| temperature | ~6 K | 0.25 K |
| heterostrain | not stated | 0.4 % |

Also: the real STM data are at 0.2–6 K, while every IPT cascade is at 11.6 K.

### 2.5 Solver audit (read-only clone in `/tmp/tbg-ipt-audit`, nothing installed or run)
```bash
git clone https://github.com/omniscale-ai/tbg-ipt.git /tmp/tbg-ipt-audit/src_clone
git -C /tmp/tbg-ipt-audit/src_clone checkout ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a
sysctl -n hw.ncpu hw.perflevel0.physicalcpu machdep.cpu.brand_string   # 8, 4, Apple M1 (8 GB)
```
- **`--maxit 200`**: `sweep.py` saves a non-converged point with `converged=False` after its
  retries, and the kit's loader (`TheoryCascade.load`, `converged_only=True`) quietly skips it.
- **`IPT_TERMS=lmf`**: the shipped grid's solver string reads
  `mean field lmf (Hartree, W=(W1+W3)/2, V); no U2, t0=0`.
- **θ is capped at 1.00–1.10°** by `cascade_hunters.params`:
  ```
  1.1 OK U= 58.6
  1.12 BLOCKED: 1.12 outside the grid 1.0..1.1
  1.13 BLOCKED: 1.13 outside the grid 1.0..1.1
  ```
- **Temperature** is a plain `--T` flag. T = 0.25 K is not resolvable: its thermal energy
  (0.02 meV) is below the solver's 0.25 meV frequency step. T = 6 K (0.52 meV, about 2 steps)
  should work but is **not yet tested**.
- Warm start (`--seed`) needs the solver's `dm` array, which the shipped grid files lack, so a new
  cascade cannot be started from a grid cascade.
- Runtime estimate (not measured): 30–45 min per cascade on this M1.
- The organisers' own IPT-vs-QMC comparison is `checks/lorenzo_compare.py`, and we reuse its rule.

---

## 3. Phase 2: implementation (commit `26773f8`)

### 3.1 Pre-flight checks
- No existing test references `realdata.py`; `vendor/` and `runs/` are gitignored.
- `hu2025` contains only `photon_energy_eV`, `gate`, `nu`, `dR_over_R0`.
- Total spectrum: the solver sums 12 orbitals; the kit stores `A_f` (4 f) + `A_c` (8 c). So
  **total = `A_f` + `A_c`**, as in `lorenzo_compare.py` (which uses QMC `cascade_plot_2/aw_tot.dat`).
- Grid neighbours agree, so **no solver run was needed** for the QMC comparison:
  ```
  th1.04_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.5, 3.9)]
  th1.06_xi10_eps6  [(0.4, 0.7), (1.5, 1.8), (2.5, 2.8), (3.4, 3.8)]
  QMC#2 nu>0        [(0.174, 0.85), (1.138, 1.947), (2.217, 2.942), (3.246, 3.822)]
  QMC#2 |nu| (nu<0) [(0.175, 0.85), (1.166, 1.947), (2.217, 2.942), (3.272, 3.823)]
  ```

### 3.2 `qmc_bias()` result (4 meV rule: peak of A_f + A_c within ±60 meV lies within 4 meV of 0)
```python
from ch_team.realdata import qmc_bias; b = qmc_bias()
```
| Window | QMC width | IPT width | Δ width (IPT − QMC) | Δ reset (IPT − QMC) |
|---|---|---|---|---|
| 0 → 1 | 0.70 | 0.40 | −0.30 | −0.11 |
| 1 → 2 | 0.82 | 0.40 | −0.42 | −0.11 |
| 2 → 3 | 0.75 | 0.40 | −0.35 | −0.10 |

```
qmc_side_gap_width     {0: 0.0008, 1: 0.0273, 2: -0.0002}
ipt_width_vs_eps       {4: 0.375, 5: 0.4, 6: 0.4, 7: 0.4167, 8: 0.45, 9: 0.4833, 10: 0.4667}
qmc_mean_width         0.7565
reset_slope_per_eps    0.00089
eps_equiv None | eps_bias None | censored True
thr 3.0: delta_width {0: -0.25, 1: -0.42, 2: -0.30}  delta_reset {0: -0.06, 1: -0.11, 2: -0.05}
thr 5.0: delta_width {0: -0.32, 1: -0.39, 2: -0.37}  delta_reset {0: -0.14, 1: -0.08, 2: -0.13}
```
In plain words: IPT's windows are about half as wide as QMC's and end about 0.1 earlier. QMC's two
sides agree within 0.03, so this is **bias, not noise**. No ε from 4 to 10 closes the gap, and resets
barely move with ε, so the result is **censored**. **Verdict: ε on real data = `refused: biased`.**
This holds at 3, 4 and 5 meV. It is a single-point calibration at (θ ≈ 1.05°, ε = 6), stated in the
docstring and in the returned dict's `scope`. The window-4 (3 → 4) values are excluded because the
IPT grid ends at ν = 3.8–4.0.

### 3.3 `fit_experiment()` skeleton
- Builds a `pe` dict (`bias`, `gate`, `didv`, optional `current`, `meta`) for each STM panel.
  `twist_angle_deg` is stripped from `meta` and an assert checks it did not leak. The authors'
  angle is read **only after** the fit, as a check.
- Calls C's `inference.predict(pe)`. Until that exists it returns `status = "pending"`.
- Refused datasets return `status = "refused"` with the observable named.
- Smoke test output:
  ```
  wong2020  fig1c_high_res  pending ... {'eps': 'refused/biased', 'theta': 'pending/None', 'w0w1': 'pending/None'}
  hu2025    REFUSED -> optical reflectance contrast dR/R0 of a WSe2 exciton sensor ...
  xiao2026  REFUSED -> quantum twisting microscope ...
  yu2022    REFUSED -> scanning single-electron transistor ...
  ```
- `consistency_check()` compares wong2020 vs oh2021 and carries the Device A table (`DEVICE_A`).

### 3.4 Decision, tests, commit
- **D-021** appended to `docs/decisions.md`: QMC #2 only; solver used only for Task-3 checks
  (`--maxit 200`, `IPT_TERMS=lmf`; one validation run, then T = 6 K; no θ > 1.10°); hu2025 refused;
  Device A mismatch recorded. Includes its "If wrong" field.
- New `tests/test_realdata.py` (8 tests), including the sign convention
  `eps_corrected = eps_fit - eps_bias` (fit 8, bias +2 → 6).
```bash
git branch --show-current                      # d/realdata-setup
git diff src/ch_team/interfaces.py | wc -l     # 0
./.venv/bin/python -m pytest -q                # 18 passed
python3 scripts/decisions_gate.py              # decisions gate: ok (21 entries)
git commit -m "Implement qmc_bias, realdata skeleton, unit tests, and D-021"   # 26773f8
git push -u origin d/realdata-setup            # * [new branch] d/realdata-setup -> d/realdata-setup
```

---

## 4. Next (not yet run)
- **Step A:** `./scripts/get_solver.sh`, write `runs/p_th1.06_eps6.json`, check it matches the
  shipped parameters, then a one-point timing test.
- **Step B:** validation sweep at θ = 1.06°, ε = 6, 11.6 K. It must reproduce the shipped cascade
  (39 converged points, filling gap ≤ 0.15, same resets).
- **Step C:** only if B passes, θ = 1.06°, ε = 6 at T = 6 K (optional second run: ε = 8 at 6 K).
- Waiting on C's `predict()` for real panels, then the θ / w0w1 verdicts and the Wong-vs-Oh check.
