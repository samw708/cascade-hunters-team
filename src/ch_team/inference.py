"""C - inference, uncertainty, submission.  OWNER: C.  Nobody else edits this file.

Scoring facts that should shape the estimator:
  * only NEAR hits count: |dtheta| <= 0.02 deg (two grid steps), |deps| <= 1 (one step), same
    w0w1. Exact hits are reported but never scored - do not optimise for them.
  * sigmas are optional and scored as 2-sigma coverage. A posterior over the 86 grid points
    gives them almost free; the baseline supplies none.
  * because 'near' is a tolerance, the right point estimate is not the argmax cascade but the
    value that maximises the probability of landing inside the tolerance box - for a broad
    posterior those differ, and the second is worth real points.
"""
import csv
import numpy as np
import cascade_hunters as ch
from .interfaces import Prediction


def predict(pe) -> Prediction:
    """axes = A.fit_axes(pe) -> features = B.features(...) -> posterior over the 86 grid points."""
    raise NotImplementedError("C: posterior over the grid, then a tolerance-aware point estimate")


def write_submission(rows, path):
    """rows: iterable of dicts from Prediction.row(pid). Column order is fixed by the scorer."""
    rows = list(rows)
    cols = ["id", "theta", "eps", "w0w1"]
    for c in ("theta_sigma", "eps_sigma", "w0w1_sigma"):
        if any(c in r for r in rows):
            cols.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path
