# B log: features

B's decision log for `src/ch_team/features.py`, kept so the end-of-hackathon decision summary
can be written from it directly. Append-only: entries are only ever added at the bottom. A
reversed decision gets a new entry that says `Supersedes B-n`; the old entry is never edited.

Every entry has the same fields, in this order:

- **Decision.** One sentence: what B decided (or found). The summary quotes this line.
- **Why / alternatives.** The reasoning, and what was ruled out or deferred (said plainly).
- **If wrong.** What breaks, and for whom, if this decision turns out to be wrong.
- **Run.** Exact command and seed. Commands are scripts in the repo, re-runnable as written.
- **Numbers.** Synthetic benchmark metrics (easy/medium/hard near-hit, per-profile, cover2s,
  runtime). Anything not measured is written as *not measured*, never estimated.
- **Breaks / Task 3.** Failure modes seen, and what might not carry over to real STM data.

Decisions that shape the whole team entry also go in `docs/decisions.md` as D-nnn; the entry
here names it. Environment for all runs: `./scripts/setup.sh` venv (Python 3.12), Apple
Silicon Mac.

---

### B-1 · 2026-12-15 · Install `uv` from PyPI, not Homebrew

**Decision.** Work around `setup.sh`'s `brew install uv` by installing `uv` with pip.

**Why / alternatives.** On this machine (macOS 14.8, arm64) Homebrew started building Python
3.15.3 from source as a dependency of `uv`; after ~9 min it was still downloading the source
tarball, so it was stopped. Waiting it out was ruled out (unbounded time). With pip-installed
`uv`, setup completed in ~2 min (dataset: 1649 files in 81 s).

**If wrong.** Low stakes: a different `uv` build could resolve packages differently from
teammates'. Checked: project tests pass (10/10).

**Run.**
```
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
./scripts/setup.sh
./.venv/bin/python -m pytest -q        # 10 passed
```
Seed: n/a.

**Numbers.** n/a (no benchmark run).

**Breaks / Task 3.** Anyone on an older macOS may hit the same stall. `setup.sh` is not B's
file (D owns the repo per README); not changed here. To tell the team.

---

### B-2 · 2026-12-15 · Do not assume resets sit at integer filling

**Decision.** B's reset detection will not assume resets occur at (or near) integer ν.

**Why / alternatives.** Plotted one cascade (`th1.00_w0.7_xi10_eps10`) three ways: clean
theory, easy/noisy-tip, hard/miscalibrated. The cascade is a repeating slide → pin near 0 mV →
jump-back-up pattern. On the clean map, read by eye: pinned windows at roughly
ν ∈ [−1.8, −1.45], [−0.78, −0.4], [0.38, 0.75]; resets at roughly ν ≈ −1.33 and −0.25. Those
are not integers. A independently found the same (D-023: only 17 % of large jumps within 0.1 of
an integer). Ruled out: snapping detected resets to the nearest integer.

**If wrong.** If resets are integer-anchored on most cascades, B is throwing away a strong
prior and detection will be noisier than it needs to be. One cascade only, so this is checked
again when B measures many items.

**Run.** `./.venv/bin/python scripts/b_first_look.py --seed 7001 --out /tmp/ch_plots`
(clean = seed 7001, easy = 7002, hard = 7003).

**Numbers.** None measured; all positions above are by eye, ±0.1 in ν.

**Breaks / Task 3.** Some columns hold two bands of similar brightness (one fading, one
appearing), which any "follow the bright stripe" method has to handle.

---

### B-3 · 2026-12-15 · Build features on a per-column band energy (v1: brightest row)

**Decision.** All three features (resets, pinned windows, branch energies) are derived from one
sequence: the band energy in each gate column. v1 takes the brightest row per column
(`band_energy_per_column`, `src/ch_team/features.py`).

**Why / alternatives.** One shared sequence means the three features can't contradict each
other, and it can be checked by eye against the map. Resets = large upward steps, pinned
windows = runs near 0 mV, branch energies = the values. Brightest-row is the simplest version.
Deferred, not ruled out: smoothed peak-finding per column (handles two bands) and tracking the
stripe from column to column (stops flipping).

**If wrong.** Every B feature inherits the error: fake or shifted resets go into the task-1
figures and into the `Features.vector` that C matches on. The near-0 flipping below is already
an instance.

**Run.** `./.venv/bin/python scripts/b_band_dots.py --level easy --profile noisy-tip --seed 7002`
(true axes, `it.axes.nu`, so detector error is separate from A's axis error).
Jump count: upward steps > 15 mV in the same output (inline, same seed).

**Numbers.** One item only (n=1), so not a benchmark:
- upward steps > 15 mV at ν ≈ −3.00, −2.47, −1.32, −0.05, +0.16, +1.32, +2.47, +3.00
  (sizes 19–28 mV).
- −1.32 agrees with the by-eye reset (−1.33, B-2). The by-eye reset at −0.25 is instead
  reported at −0.05, plus a spurious one at +0.16.
- runtime 0.024 ms for 75 columns.
- near-hit, per-profile, cover2s: *not measured* (features feed no matcher yet).

**Breaks / Task 3.**
- **Flipping near ν = 0**: two equally bright bands; output alternates −12.6 / +15.4 / −18.2 /
  +9.8 mV over ν = −0.1…0.2, creating fake resets and moving the real one by ~0.2 in ν.
- **Far left (ν < −2.5)**: follows the bright blob near 0 mV, not the upper stripe.
- Not yet tried on medium/hard, other profiles, other cascades, or real STM maps. Real maps have
  background slopes and tip artefacts that argmax will pick up; expect worse.
- Next: stop the flipping (stripe tracking or peak-finding), then measure on many items.
