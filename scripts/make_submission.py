"""Build a submission CSV for a split.

    python scripts/make_submission.py --split test --out submissions/run1.csv
    python scripts/make_submission.py --split dev            # scores it instead of writing

    python scripts/make_submission.py --split test --pipeline a --out submissions/a.csv   # A's path

--pipeline c (default) calls ch_team.inference.predict, C's pipeline (a stub on a/axis-fit until
c/inference is merged); --pipeline a calls ch_team.a_inference.predict, A's path (log entry 35).
--baseline runs the organisers' matcher so the plumbing stays tested.
"""
import argparse, sys
import cascade_hunters as ch
from ch_team import harness
from ch_team.inference import write_submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline", action="store_true", help="use the organisers' baseline matcher")
    ap.add_argument("--pipeline", default="c", choices=["c", "a"], help="c: ch_team.inference (C); a: ch_team.a_inference (A)")
    a = ap.parse_args()

    if a.baseline:
        from cascade_hunters.baseline import Baseline
        B = Baseline()
        fn = lambda pe: dict(theta=(p := B.predict(pe["didv"], pe["gate"]))["theta"], eps=p["eps"], w0w1=p["w0w1"])
    elif a.pipeline == "c":
        from ch_team.inference import predict as fn
    else:
        # Fit every item in parallel first (cached), so the sequential predict loop is all cache hits.
        import time
        from ch_team import cache
        from ch_team.a_inference import predict as fn
        t0 = time.time()
        cache.fit_many([ch.load_pseudo(pid, a.split) for pid in ch.pseudo_ids(a.split)])
        print(f"fitted {a.split} in {time.time() - t0:.0f} s")

    sub = harness.run(fn, a.split)
    if a.out:
        print("wrote", write_submission(sub.values(), a.out), f"({len(sub)} rows)")
    if a.split == "dev":
        print(harness.scoreboard(sub))
    elif not a.out:
        sys.exit("--out is required for the test split")


if __name__ == "__main__":
    main()
