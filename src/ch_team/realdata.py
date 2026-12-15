"""D - real samples, solver, repo.  OWNER: D.  Nobody else edits this file.

Task 3 is judged on the argument, not the numbers. The four things the organisers say they
look for, so build the writeup around them:
  1. which cascade features drive the fit (B's parts dict);
  2. consistency - Wong 2020 and Oh 2021 are the same device and must land at the same point;
  3. solver bias - IPT narrows the pinned windows and moves the resets earlier, so check
     against theory/qmc before reading eps off any fit;
  4. the fit reproduces from the spectra alone (hence the public repo).

Fit blind. twist_angle_deg in each experiment meta.json is the *check*, never an input.

Datasets: wong2020, oh2021, choi2021natphys, hu2025, zhang2026, xiao2026 (quantum twisting
microscope), yu2022 (local compressibility). The last two are a different observable - say so
rather than forcing them through the same pipeline.
"""
import numpy as np
import cascade_hunters as ch

SAME_DEVICE = ("wong2020", "oh2021")     # consistency check for task 3
DIFFERENT_OBSERVABLE = ("xiao2026", "yu2022")


def fit_experiment(name, key=None):
    """Blind fit of one real dataset -> Prediction, plus whatever the argument needs."""
    raise NotImplementedError("D: apply the pipeline to real data")


def qmc_bias():
    """Compare IPT against the CT-QMC reference spectra; quantify the eps bias before fitting."""
    raise NotImplementedError("D: IPT vs QMC on the 11 reference spectra")
