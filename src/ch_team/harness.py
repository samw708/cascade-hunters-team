"""Evaluation harness. Owned by C; everyone reads it, nobody else reports numbers from it.

Two things the organisers' scorer does not give you:
  * a breakdown by distortion *profile* (dev answers carry it) - that is the real diagnostic,
    because the generator says noise barely matters and miscalibration is what hurts;
  * an honest error bar on the dev score, which is 20 items per level and 5 per (level, profile)
    cell. Four people tuning on that will overfit it four times over. Use `bootstrap`.
"""
import numpy as np
import cascade_hunters as ch
from cascade_hunters.score import score, report, WEIGHTS


def dev_rows():
    """dict id -> answer row (level, profile, theta, eps, w0w1, cascade)."""
    return ch.dev_answers()


def run(predict_fn, split="dev", ids=None):
    """Apply a predict_fn (pe -> Prediction | dict) to a split. Returns dict id -> submission row."""
    out = {}
    for pid in (ids if ids is not None else ch.pseudo_ids(split)):
        p = predict_fn(ch.load_pseudo(pid, split))
        out[pid] = p.row(pid) if hasattr(p, "row") else dict(p, id=pid)
    return out


def by(sub, answers=None, key="profile"):
    """Near/exact-hit breakdown grouped by any answer field ('profile', 'level', 'cascade')."""
    answers = dev_rows() if answers is None else answers
    groups = {}
    for pid, a in answers.items():
        groups.setdefault(a[key], {})[pid] = a
    return {g: score(sub, rows) for g, rows in sorted(groups.items())}


def headroom(per_level):
    """Where the remaining score sits: weight * (1 - near) per level, as a share of the total gap.

    per_level: dict level -> near-hit rate. On the published test baseline
    (easy .99, medium .96, hard .71) this returns ~92 % of the headroom in 'hard'.
    """
    gap = {l: WEIGHTS[l] * (1.0 - n) for l, n in per_level.items()}
    tot = sum(gap.values())
    return {l: dict(gap=g / sum(WEIGHTS.values()), share=(g / tot if tot else 0.0)) for l, g in gap.items()}


def bootstrap(sub, answers=None, n=2000, seed=0):
    """Resampled 95 % interval on the overall dev score. Report this, never the bare point estimate."""
    answers = dev_rows() if answers is None else answers
    ids = np.array(sorted(answers))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids), replace=True)
        rows = {f"{p}#{i}": answers[p] for i, p in enumerate(pick)}
        s = {f"{p}#{i}": sub[p] for i, p in enumerate(pick) if p in sub}
        vals.append(score(s, rows)["overall"])
    v = np.sort(vals)
    return dict(mean=float(v.mean()), lo=float(np.quantile(v, 0.025)), hi=float(np.quantile(v, 0.975)))


def scoreboard(sub, answers=None):
    """One printable block: the organisers' table, the per-profile split, and the dev error bar."""
    answers = dev_rows() if answers is None else answers
    res = score(sub, answers)
    out = [report(res), "", "by profile (near-hit):"]
    for g, r in by(sub, answers, "profile").items():
        out.append(f"  {g:16s} " + "  ".join(f"{l} {r[l]['near']:.2f}" for l in ("easy", "medium", "hard") if l in r))
    b = bootstrap(sub, answers)
    out += ["", f"dev 95% interval: {b['lo']:.3f} - {b['hi']:.3f}  (point {res['overall']:.3f})",
            "baseline dev 0.833 / test 0.842 - the bar is test, dev is only a smoke test."]
    return "\n".join(out)
