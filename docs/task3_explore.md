# Task 3: fitting real TBG spectra with an IPT grid

Owner D · branch `d/realdata-setup` · draft of 15 Dec 2026

Status: Sections 1–2 are complete, and every number in them is re-computed by code on this
branch. Sections 3–5 have their structure in place. Each slot marked **`[pending post-merge C/B run]`**
gets filled from C's `infer` and B's `features` after both land on `main`. The C-backend table in
`worklog_d.md` section 4 predates the D-024 fixes (old 0.5 V pins, the zhang twist-note leak), so
none of its numbers are carried over here.

## How this writeup is organised

The organisers judge Task 3 "on the argument, not on the numbers", on four points. Wording is from
the upstream `omniscale-ai/cascade-hunters` README, section *Explore* (also shipped as the
`cascade_hunters` package description):

| # | Criterion | Where we answer it |
|---|---|---|
| J1 | Which cascade features drive the fit: widths of the pinned windows, reset positions, branch energies | §5 |
| J2 | Consistency: two measurements of the same device (Wong 2020 and Oh 2021) should land at the same point | §4 (Oh's Methods: the bundled Oh panel is a different stack) |
| J3 | Solver bias: IPT makes the pinned windows narrower and the resets earlier, so check against the QMC reference before reading ε off a fit | §2 (measured), §3 (applied) |
| J4 | The code reproduces the fit from the spectra (public repository) | §0, plus blind-fit rules in §3 |

Every parameter gets a **studio-kit-spectro verdict**:

- **supported**: the claim survives every check we have.
- **provisional**: plausible, but rests on an untested assumption.
- **refused**: split into *biased* (the model is systematically wrong here) and *imprecise* (the
  data cannot pin the value down). For datasets we also use *different observable*: the
  measurement isn't a local dI/dV map, so the pipeline doesn't apply.

Verdicts are **blind**. `blind_verdicts()` never sees the authors' twist angle. That angle is
compared only afterwards, in `post_fit_check()` (D-024).

## 0. Reproduce

```bash
./scripts/setup.sh                                  # Python 3.12 venv + dataset
./.venv/bin/python -m pytest -q                     # all tests pass
./.venv/bin/python scripts/task3_figures.py         # figures/task3/*.png (gitignored)
./.venv/bin/python scripts/check_6k_runs.py         # needs runs/ (solver output, gitignored); else exits with a message
```
```python
from ch_team import realdata as rd
rd.qmc_bias()                 # §2.1, §2.2 (strain_control inside)
rd.qmc_baseline_check()       # §2.3
rd.fit_experiment("wong2020") # §3   (C's infer as backend)
rd.consistency_check()        # §4
```

---

## 1. Observable triage and caveats

### 1.1 Which datasets are dI/dV(V_b, V_g) maps

| Dataset | Observable | Call | Verdict |
|---|---|---|---|
| wong2020 | STM dI/dV on an AA site | fit | – |
| oh2021 | STM dI/dV on an AA site | fit | – |
| choi2021natphys | STM dI/dV, **AB site** (Fig. 4a label), lock-in Y channel | fit, flagged | – |
| zhang2026 | planar tunnelling through 2–6 layer hBN, averaged over the whole sample | fit, flagged | – |
| hu2025 | optical reflectance dR/R0 of a WSe2 exciton sensor (its meta: "This is NOT dI/dV") | not fitted | **refused: different observable** |
| xiao2026 | quantum twisting microscope (momentum-resolved tunnelling vs rotation angle) | not fitted | **refused: different observable** |
| yu2022 | scanning SET, local compressibility dμ/dn | not fitted | **refused: different observable** |

C independently chose the same four datasets to fit and the same three to leave out (D-021).
`fit_experiment()` returns refused datasets without calling the backend.

### 1.2 Panels: what each one covers, and how hard the axes are pinned

Each value below comes from `panel_meta` through `rd.calibration()`, `rd.pin_kwargs()` and
`rd.panel_flags()`. The ν range uses the authors' gate calibration.

| Panel | Status | V/ν | V_cnp [V] | ν range | bias [mV] | T [K] | B [T] | pin `vcnp_tol` [V] (= 0.05 ν) | flags |
|---|---|---|---|---|---|---|---|---|---|
| wong2020/fig1c_low_res | validated | 9.48 | 0.70 | −5.35..+5.20 | ±75 | ~6 | 0 | 0.474 | – |
| wong2020/fig1c_high_res | validated | 9.48 | 0.70 | −4.29..+0.20 | ±75 | ~6 | 0 | 0.474 | hole side only |
| oh2021/fig1c | validated | 12.12 | 3.5 | −4.41..+4.66 | ±40 | 0.25 | 0 | 0.606 | – |
| choi2021natphys/fig4a | validated | 1.287 | 0.27 | −4.87..+4.45 | ±100 | 0.4 | 0 | 0.064 | – |
| zhang2026/fig1b | validated | 2.225 | 0.834 | −5.77..+5.02 | ±90 | 0.3 | 0 | 0.111 | filling depends on bias (ν_2d) |
| wong2020/fig3a | unvalidated (Device B) | 9.79 | −1.1 | −4.48..+4.71 | ±100 | ~6 | 0 | 0.490 | AB site, 0.2 % heterostrain |
| wong2020/fig3b | unvalidated (Device B) | 9.79 | −1.1 | −4.48..+4.71 | ±100 | ~6 | **9** | 0.490 | Landau quantisation; IPT is zero field |
| oh2021/fig1d | unvalidated | 12.12 | 3.5 | −3.59..−1.94 | ±10 | 0.2 | 0 | 0.606 | zoom-in: 1.65 ν, under the 2 ν minimum |

"Validated" means C's `infer` has been run on the panel. The rest are opt-in through
`fit_experiment(name, key=...)` and come back labelled "unvalidated". zhang2026's
`fig2b_dmu_dn` and `fig2c_mu` aren't dI/dV maps: `build_pe` raises and the panel is returned as
`refused`.

**Pins scale with the lever arm (D-024).** A fixed 0.5 V tolerance was 0.05 ν on Wong but 0.39 ν on
Choi and 0.22 ν on Zhang. That's looser than C's own free-axis bound (±0.211 ν), so on those
panels the pinned fit wasn't pinned at all. The pin is now 0.05 ν, converted to volts per panel,
with `dv_rel_tol = 0.01`.

**Blind inputs.** Only the keys in `PANEL_META_ALLOW` reach the fit. Every input is asserted to
contain no "twist" string, and a test checks this on all 8 map panels. This allowlist caught a
leak: zhang2026/fig1b's `twist_angle_note` ("1.06 ± 0.02 … caption says 1.08") reached the fit,
even though a denylist on `twist_angle_deg` was already in place.

### 1.3 Caveats that limit every verdict

Shared by all panels (`CAVEATS["all"]`):

1. **Temperature.** The IPT grid is at 11.6 K; the data were taken at 0.2–6 K. §2.4 tests this for
   6 vs 11.6 K in the symmetric phase only.
2. **Strain and ordered phases.** IPT has neither. In QMC, 0.15 % strain shrinks the pinned
   windows by about as much as IPT's solver bias does (§2.2), so a fit with narrow windows can't
   tell strain from solver bias.
3. **ξ vs ε.** The grid fixes the gate distance at ξ = 10 nm. Both ξ and ε set the screened
   interaction, so a different real gate distance gets absorbed into ε.
4. **Particle–hole symmetry.** IPT spectra satisfy A(ω, −ν) = A(−ω, ν) exactly; real devices
   don't. Electron- and hole-side panels of one device can fit differently, which is why
   wong high_res (hole side only) is our intra-device control (§4).

Per dataset:

- **wong2020:** Fig. 1 is Device A (1.06°; 0.1 % strain per Oh 2021, where it is Device B);
  Fig. 3 is Device B (1.05°, 0.2 % heterostrain).
- **oh2021:** the reported 1.13° is outside the shipped 1.00–1.10° grid, and `params.py` refuses to
  build solver inputs there (D-025 adds off-grid 11.6 K sweeps at 1.12/1.14/1.16°, ε 6 and 8, from
  validated Călugăru table rows, to bracket it); the sample has 0.4 % heterostrain. It's also called "Device A", but it is
  **not** Wong's Device A (§4.1). dI/dV is in arbitrary units.
- **choi2021natphys:** measured on an AB site, while the flat-band f weight (and IPT's local
  spectrum) sits on AA. TBG on WSe2 adds proximity spin–orbit coupling. 0.4 K. Graphite gate, with
  the screening length unknown. Lock-in Y channel (r = 0.76 with numerical dI/dV; X: 0.49).
- **zhang2026:** a sample-averaged planar junction, not an STM point spectrum. A ±22 mV
  phonon-assisted gap dominates exactly where pinning is read. Filling shears with bias
  (−0.012 ν/mV), and the 1D gate axis drops that shear.

---

## 2. Solver bias, strain control and the 6 K check (J3)

![Plot 1](../figures/task3/qmc_solver_strain_temp.png)

*Plot 1 (`scripts/task3_figures.py`; `figures/` is gitignored, so regenerate locally). (a) Pinned windows at |ω| < 4 meV for k = 0, 1, 2. Each bar runs
from the window start to its reset (tick). The dotted lines are QMC #2's resets. The 6 K rows show
non-converged fillings (×) and reset brackets (hatched). (b) QMC #2 scored against all 86 IPT
cascades by the kit's Baseline.*

### 2.1 IPT vs CT-QMC on the one like-for-like reference

Only `theory/qmc/cascade_plot_2` matches the IPT grid's conditions: same THF model, 11.6 K, no
strain, symmetric phase. Its interaction strengths (U = 57.95, W1 = 44.03, J = 16.38 meV) sit
between `th1.04_xi10_eps6` and `th1.06_xi10_eps6`, so we treat it as θ ≈ 1.05°, ε = 6,
w0/w1 = 0.8 (D-021). The other 9 QMC files differ in model, temperature, strain, phase or
observable (`NOT_COMPARABLE`).

Prior work: Călugăru et al. (arXiv:2509.18256) compare IPT with QMC on μ(ν) and find them up to
10 meV apart at ν ≈ 0.6–0.9, with IPT "more Mott-like" and its gaps shifted off the integers; they
do not quantify the pinned-window or reset bias, which is what the table below measures.

Pinning rule, from the organisers' `lorenzo_compare.py`: the peak of A_f + A_c within |ω| ≤ 60 meV
sits within `thr` of zero. Window edges go halfway between pinned and unpinned points.

**IPT twins minus QMC #2, `thr` = 4 meV** (`qmc_bias()`):

QMC windows below are from the ν > 0 side; Δ uses the mean of both sides.

| k (ν in (k, k+1)) | QMC #2 window | IPT window (both twins) | Δwidth | Δreset |
|---|---|---|---|---|
| 0 | [0.16, 0.86], w = 0.70 | [0.35, 0.75], w = 0.40 | **−0.30** | **−0.11** |
| 1 | [1.12, 1.96], w = 0.83 | [1.45, 1.85], w = 0.40 | **−0.42** | **−0.11** |
| 2 | [2.20, 2.95], w = 0.75 | [2.45, 2.85], w = 0.40 | **−0.35** | **−0.10** |

- **Not noise.** The gap between QMC's ν > 0 and mirrored ν < 0 sides is 0.0008 / 0.027 / −0.0002
  in width. Every |Δwidth| is more than 5× that (the test asserts this).
- **Not the threshold.** At 3 / 4 / 5 meV, Δwidth ranges over −0.25…−0.42, −0.30…−0.42 and
  −0.32…−0.39, and Δreset over −0.05…−0.11, −0.10…−0.11 and −0.08…−0.14. The sign never flips.
- **ε can't absorb it.** The mean IPT width at ε = 4…10 is 0.375, 0.400, 0.400, 0.417, 0.450,
  **0.483**, 0.467. That curve peaks at ε = 9, inside the grid, and the QMC mean width (0.757)
  lies above every point on it. So `eps_equiv` is `None`, `unachievable_on_grid` is `True`, and
  there's **no** finite lower bound on the ε bias: the curve doesn't head towards the target at
  the grid edge. Resets barely move with ε either (slope 0.0009 per unit ε: mean reset 1.808 at
  ε = 4 and 1.817 at ε = 5…10), so the reset part of the bias can't be fitted away at all.
- **Scope.** This is a single-point calibration at (θ ≈ 1.05°, ε = 6, w0/w1 = 0.8, 11.6 K, no
  strain). Applying it elsewhere assumes the IPT–QMC gap is the same there.

**Verdict: ε is refused as *biased* on every real panel.** Its pinned windows disagree with QMC
by 0.30–0.42 in ν, and no ε on the grid closes the gap.

### 2.2 Strain control: QMC #3 (0.15 %) minus QMC #2

Same model, 11.6 K, symmetric phase; only strain differs (`strain_control()`).

| k | width, no strain | width, 0.15 % strain | Δwidth (strain) | Δreset (strain) | IPT Δwidth / Δreset (§2.1) |
|---|---|---|---|---|---|
| 0 | 0.70 | 0.35 | −0.35 | −0.14 | −0.30 / −0.11 |
| 1 | 0.83 | 0.55 | −0.28 | −0.08 | −0.42 / −0.11 |
| 2 | 0.75 | 0.60 | −0.15 | −0.08 | −0.35 / −0.10 |

Strain of 0.15 % shrinks the |ω| < 4 meV windows and moves the resets earlier, **with the same
sign and the same size as IPT's solver bias.** So narrow windows in real data, which are often
strained (Wong Device A 0.1 %, Wong Device B 0.2 %, Oh 0.4 %), can't be blamed on the solver
alone, and the two effects can't be separated from the windows.

**Guard: strain does not explain wider real windows.** The tension runs the other way too. Strain
*narrows* the pinned windows, the same direction as IPT's bias, so it cannot be the reason real
maps show windows wider than IPT's. Yet strained QMC #3 correlates *better* with the full real maps
than unstrained QMC #2 does. That gain comes from finite-bias, strain-split features (~±10 meV),
not from the zero-bias windows. (The full-map correlation is a teammate's check, not re-computed on
this branch.) We therefore claim only that strain and solver bias are degenerate in the window
widths; we do **not** claim strain accounts for any window being wider than IPT predicts. Assumption: the QMC README doesn't restate θ or ε for #3. If those
differ from #2 as well, this control mixes effects.

### 2.3 What a grid matcher does with a QMC-like spectrum

`qmc_baseline_check()` passes QMC #2 (A_tot rendered as the f channel, nominal axis, no noise)
through the kit's `Baseline` against all 86 IPT cascades. Plot 1(b) shows the result.

| | cascade | r | rank |
|---|---|---|---|
| best | th1.04_xi10_eps10 (θ 1.04°, **ε 10**, w0/w1 0.8) | 0.689 | 1 / 86 |
| true-ε twin | th1.04_xi10_eps6 | 0.537 | **48** / 86 |
| true-ε twin | th1.06_xi10_eps6 | 0.514 | **55** / 86 |
| best w0/w1 = 0.9 | th1.02_w0.9_xi10_eps10 | 0.661 | (Δr = 0.029 to 0.8) |
| best w0/w1 = 0.7 | th1.00_w0.7_xi10_eps10 | 0.633 | |

The best score per ε rises almost monotonically with ε: 0.554 (ε 4), 0.509 (5), 0.613 (6),
0.595 (7), 0.643 (8), 0.670 (9), 0.689 (10). The top 6 cascades are all ε = 9–10. Two
consequences:

- **ε.** On a spectrum whose windows are wider than IPT's, an IPT grid match goes to the largest ε.
  This is the direction of §2.1's bias, so an ε read off a real-data fit isn't calibrated even in
  sign. It also means the bias **can't** explain a real fit landing *low* (e.g. ε = 4), which the
  pre-fix live check (worklog §4) saw on Wong.
- **w0/w1.** 0.8 and 0.9 are 0.03 apart in r, and there's no QMC reference at any other w0/w1.
  **Verdict: w0/w1 is refused as *uncalibrated*.**
- **θ.** The top four are all ε = 10, at θ = 1.04, 1.02, 1.00 and 1.06° (r 0.689–0.672). θ stays
  near the truth (1.05°), but candidates 0.06° apart score within 0.02 of each other, three times
  the ±0.02° tolerance. **Verdict: θ is at best *provisional*** (§3).

The like-for-like A_f + A_c rendering (prototype, not shipped) puts the twins at 49th and 53rd, so
the conclusion doesn't depend on the f-only rendering.

### 2.4 Temperature: 6 K solver runs (D-023)

The solver is pinned at `ea4a28b`, run with `--maxit 200` and `IPT_TERMS=lmf`. A validation sweep
at 11.6 K reproduced the shipped `th1.06_xi10_eps6`: 39/39 points, max gap 0.10, resets
{0.75, 1.85, 2.85, 3.8} identical to the shipped file. Then two sweeps at 6 K:

| run | converged | max ν gap | non-converged ν |
|---|---|---|---|
| θ 1.06°, ε 6, w0/w1 0.8 (next to QMC #2) | 33 / 39 | 0.40 | 0.5, 1.6, 1.7, 1.8, 2.8, 3.8 |
| θ 1.06°, ε 4, w0/w1 0.7 (C's pre-fix pinned Wong fit) | 29 / 39 | 0.40 | 0.5, 0.6, 1.5, 1.6, 1.7, 2.5, 2.6, 2.7, 3.7, 3.8 |

Every non-converged filling lies within 0.15 of a window edge, at all three thresholds.

**Windows at 4 meV, 6 K vs 11.6 K** (`scripts/check_6k_runs.py`; brk = 6 K reset bracket):

| run | k | 6 K | 11.6 K | Δwidth | Δreset | 6 K brk |
|---|---|---|---|---|---|---|
| ε6 w0.8 | 0 | [0.35, 0.75] | [0.35, 0.75] | 0.00 | 0.00 | (0.7, 0.8) |
| | 1 | [1.35, 1.70] | [1.45, 1.85] | −0.05 | −0.15 | (1.5, 1.9) |
| | 2 | [2.35, 2.80] | [2.45, 2.85] | +0.05 | −0.05 | (2.7, 2.9) |
| ε4 w0.7 | 0 | [0.35, 0.55] | [0.35, 0.65] | −0.10 | −0.10 | (0.4, 0.7) |
| | 1 | [1.15, 1.60] | [1.35, 1.75] | +0.05 | −0.15 | (1.4, 1.8) |
| | 2 | [1.95, 2.05] + [2.15, 2.60] | [2.25, 2.75] | +0.05 (fragments summed) | −0.15 | (2.4, 2.8) |

- The only 6 K window bracketed as tightly as at 11.6 K (ε6, k = 0) doesn't move: 0.00 / 0.00.
- Every reset shift above 0.1 sits inside a 0.3–0.4 bracket made by non-converged points, so
  shifts up to about ±0.15 can be neither confirmed nor excluded.
- 2D check against wong2020 fig1c (both panels, pinned and nominal axes): 6 K minus 11.6 K, with
  the same ν points removed from both, changes r by −0.007 to +0.028, with mixed sign. Removing
  those points from the 11.6 K cascade alone moves r by up to 0.034, and the best shipped match is
  0.19–0.21.

**Conclusion, scoped:** at the resolution these runs allow, we see no evidence that thermal
smearing between 6 and 11.6 K in the symmetric phase changes the pinned windows or brings IPT
closer to Wong. That's weak evidence. It says nothing about 0.2–0.4 K ordered-phase physics
(Oh, Choi, Zhang): IPT has no ordered phase, and 0.25 K is below its frequency step. Temperature is
**not** used as a correction term.

**Synthesis, kept to what each piece shows.** Symmetric-phase IPT barely changes between 11.6 and
6 K (above). The real maps go the other way: across devices measured at 2–20 K they fit the IPT
grid *worse* as T drops (teammate's cross-dataset check, not re-computed here). Both facts together
point at physics IPT does not contain. The candidate is the ordered phase that CT-QMC finds at
5.8 K (`cascade_plot_5`, K-IVC / VP), not thermal smearing. This does **not** mean 11.6 K is the
optimal temperature for Choi (0.4 K) or any other sample. It means the symmetric-phase grid misses
low-T physics at every temperature we can run.

### 2.5 What §2 means for the fits

| Effect on pinned windows | Size (Δwidth, k = 0..2) | Sign | Can the grid absorb it? |
|---|---|---|---|
| IPT vs CT-QMC (solver) | −0.30 / −0.42 / −0.35 | narrower, earlier resets | no (ε curve peaks inside the grid) |
| 0.15 % strain (QMC) | −0.35 / −0.28 / −0.15 | narrower, earlier resets | no: IPT has no strain |
| 6 K vs 11.6 K (IPT) | 0.00 where resolved; otherwise ≤ ±0.15, unresolved | mixed | not needed at this resolution |

---

## 3. Blind fits and verdicts (J3, J4)

**Protocol.** `fit_experiment(name)` builds a twist-free `pe` and runs C's `infer` twice: with
**free** axes, and with **pinned** axes (`pin_kwargs`, 0.05 ν). The pinned fit is primary. C's
real-data sigmas are ignored, because they have no solver-bias term (D-022). The verdicts come from
`blind_verdicts()`; the angle comparison happens only afterwards, in `post_fit_check()`.

- **ε:** refused/biased on every panel, because the QMC bias is censored (§2.1). We report it but
  don't interpret it.
- **θ:** provisional, never supported. `kind` is *boundary-capped* (at the edge of its w0/w1 slice;
  the 0.7 slice stops at 1.08°), *axis-sensitive* (free and pinned θ differ by more than 0.02°;
  shifts in ε or w0/w1 alone don't count), or *uncalibrated-sigma*.
- **w0/w1:** refused/uncalibrated (§2.3).

### 3.1 Fits

| Panel | free (θ, ε, w0/w1) | pinned (θ, ε, w0/w1) | pinned V/ν | θ axis-sensitive | free max_p / top-3 | flags |
|---|---|---|---|---|---|---|
| wong2020/fig1c_low_res | `[pending post-merge C/B run]` | `[pending post-merge C/B run]` | | | | – |
| wong2020/fig1c_high_res | `[pending post-merge C/B run]` | `[pending post-merge C/B run]` | | | | hole side only |
| oh2021/fig1c | `[pending post-merge C/B run]` | `[pending post-merge C/B run]` | | | | grid stops below 1.13° |
| choi2021natphys/fig4a | `[pending post-merge C/B run]` | `[pending post-merge C/B run]` | | | | AB site, lock-in Y |
| zhang2026/fig1b | `[pending post-merge C/B run]` | `[pending post-merge C/B run]` | | | | ν_2d shear |

### 3.2 Verdicts

| Panel | ε | θ (kind) | w0/w1 | post-fit θ check (fit − authors) |
|---|---|---|---|---|
| wong2020/fig1c_low_res | refused: biased | `[pending post-merge C/B run]` | refused: uncalibrated | `[pending post-merge C/B run]` (authors: 1.06°) |
| wong2020/fig1c_high_res | refused: biased | `[pending post-merge C/B run]` | refused: uncalibrated | `[pending post-merge C/B run]` (authors: 1.06°) |
| oh2021/fig1c | refused: biased | `[pending post-merge C/B run]` | refused: uncalibrated | reported_outside_grid (authors: 1.13°) |
| choi2021natphys/fig4a | refused: biased | `[pending post-merge C/B run]` | refused: uncalibrated | `[pending post-merge C/B run]` |
| zhang2026/fig1b | refused: biased | `[pending post-merge C/B run]` | refused: uncalibrated | `[pending post-merge C/B run]` |
| hu2025, xiao2026, yu2022 | refused: different observable | | | – |

The ε and w0/w1 columns follow from §2 and don't depend on the fit. The oh2021 status follows from
the authors' angle lying outside the grid, whatever θ the fit returns.

### 3.3 Reading the fits

`[pending post-merge C/B run]`. Points to address:
- Does any panel's free fit move θ by more than 0.02° when the axes are pinned?
- Is each posterior peaked (`max_p`), or spread across a θ ridge (`top3`)?
- Which panels hit the edge of their w0/w1 slice?

---

## 4. Consistency: intra-device control and "Device A" (J2)

### 4.1 The premise fails: the bundled Oh panel is a different stack

Oh et al. 2021, Methods (arXiv:2109.13944): *"Device B is Device A from Ref. 20"*, where Ref. 20
is Wong et al. 2020. Wong's Device A is therefore **Oh's Device B**, which the bundle does not
convert. The supplied `oh2021/fig1c` is **Oh's Device A**, a different stack.

| | wong2020 fig1c (Wong Device A = Oh Device B) | oh2021 fig1c (Oh Device A) |
|---|---|---|
| label in its own paper | "Device A" | "Device A" |
| reported angle (post-fit only) | 1.06° | 1.13° (outside the grid) |
| V per ν | 9.48 | 12.12 |
| T | ~6 K | 0.25 K |
| heterostrain | 0.1 % (from Oh 2021; Wong's meta states none) | 0.4 % |

The metadata differ in every column because these are two devices. `consistency_check()` still
runs the wong-vs-oh pairs, labelled *cross-device*. They test the organisers' premise, not
reproducibility. Our true intra-device control is **wong2020 `fig1c_low_res` vs `fig1c_high_res`**
(§4.2). Any cross-device "consistent" θ is a coincidence of two similar angles (1.06° vs 1.13°), not
evidence of a same-device fit.

### 4.2 Intra-device control: wong low_res vs high_res

The only true intra-device pair in the bundle: same device, same tip position, same figure. high_res covers only the hole side (ν −4.29…+0.20),
and IPT is exactly particle–hole symmetric. Any θ gap between the two panels is therefore a lower
bound on the fit's own systematic error. The cross-device comparison in §4.3 is only meaningful
beyond that floor.

| Pair | Δθ | θ consistent (±0.02°) | Δε | Δw0/w1 |
|---|---|---|---|---|
| wong low_res vs high_res | `[pending post-merge C/B run]` | | `[pending]` (ε refused) | `[pending]` (w0/w1 refused) |

### 4.3 Cross-device pairs (Wong Device A vs Oh Device A)

| Pair | Δθ | θ consistent | Δε | Δw0/w1 |
|---|---|---|---|---|
| wong low_res vs oh fig1c | `[pending post-merge C/B run]` | | (ε refused: uninformative) | |
| wong high_res vs oh fig1c | `[pending post-merge C/B run]` | | (ε refused: uninformative) | |

Interpretation rule, fixed before seeing results: the cross-device pairs count as *consistent in θ*
only if their |Δθ| is at most the intra-device |Δθ| plus 0.02°. ε and w0/w1 agreements are
reported but carry no weight, since both are refused.

`[pending post-merge C/B run]`: conclusion.

---

## 5. Feature attribution and posterior-predictive overlays (J1)

### 5.1 Which features drive the fit

C doesn't match on B's feature vector. C's `infer` scores each cascade by 2D pixel correlation
between the measured map and the rendered cascade, optionally restricted to an energy window by
`bias_mask`. Attribution therefore has two parts:

- **(a) Feature comparison.** B's `Features.parts` (pinned windows, resets, branch energies) on the
  real map vs on the best-fit IPT cascade: which features does the fit reproduce, and which does it
  miss?
- **(b) Energy-window ablations.** C's `bias_mask` re-fits each panel with parts of the energy axis
  masked out. Example: keep only the pinning region |E| ≤ 10 meV vs only the branches outside it.
  On zhang2026, also mask its ±22 mV phonon gap. For each mask we record how far the pinned-axis θ
  and `max_p` move, and whether the top-1 cascade changes.

(a) Features, real vs best-fit IPT:

| Panel | pinned windows (real / IPT) | resets (real / IPT) | branch energies (real / IPT) |
|---|---|---|---|
| wong2020/fig1c_low_res | `[pending post-merge C/B run]` | | |
| oh2021/fig1c | `[pending post-merge C/B run]` | | |
| choi2021natphys/fig4a | `[pending post-merge C/B run]` | | |
| zhang2026/fig1b | `[pending post-merge C/B run]` | | |

(b) `bias_mask` ablations:

| Panel | mask | Δθ | Δmax_p | top-1 cascade changes? |
|---|---|---|---|---|
| wong2020/fig1c_low_res | \|E\| ≤ 10 meV only / branches only | `[pending post-merge C/B run]` | | |
| oh2021/fig1c | \|E\| ≤ 10 meV only / branches only | `[pending post-merge C/B run]` | | |
| choi2021natphys/fig4a | \|E\| ≤ 10 meV only / branches only | `[pending post-merge C/B run]` | | |
| zhang2026/fig1b | ±22 mV gap masked; \|E\| ≤ 10 meV only / branches only | `[pending post-merge C/B run]` | | |

Expectation, written down beforehand: §2 shows that pinned-window widths are biased by both solver
and strain, while reset *positions* are biased by only about 0.1. A fit driven by window widths
should be more fragile than one driven by resets.

### 5.2 Posterior-predictive overlays

For each panel: the measured dI/dV map next to the forward-rendered best cascade
(`cascade_hunters.forward` with the fitted axes), plus pinned windows and resets of both overlaid
on ν. Planned figure: `figures/task3/ppc_<dataset>_<panel>.png`, generated by
`scripts/task3_figures.py`.

`[pending post-merge C/B run]`

### 5.3 Summary

`[pending post-merge C/B run]`: one paragraph per criterion J1–J4, ending with a verdict table.
