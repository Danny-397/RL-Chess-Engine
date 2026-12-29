"""The real test. Runs once, on the closed month, after the prediction is written.

    python final.py october.npz november.npz
"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from analyse import compare, verdict
from features import learn, ready


def refuse(plan, results):
    """Why the test may not run yet, or None."""
    m = re.search(r"<!-- PREDICTION START -->(.*?)<!-- PREDICTION END -->", plan, re.S)
    if not m or len(m[1].split()) < 10:
        return "Write your prediction in PLAN.md first."
    if "**Status: LOCKED" not in plan:
        return "Lock the plan first."
    if os.path.exists(results):
        return "This test has already been run. It runs once."


if __name__ == "__main__":
    results = os.path.join(HERE, "results.txt")
    why = refuse(open(os.path.join(HERE, "PLAN.md"), encoding="utf-8").read(), results)
    if why:
        sys.exit(why)
    october, november = (dict(np.load(p)) for p in sys.argv[1:3])
    weights = learn(october)                    # the usual pattern comes from October only
    r = compare(ready(november, weights), draws=5000)
    lines = [f"ANSWER: {verdict(r)}"]
    lines += [f"{k:11} {b:+.1f}%  (95% range {lo:+.1f} to {hi:+.1f})" for k, (b, lo, hi) in r.items()]
    middle = np.median(november["rating"])
    for name, rows in (("lower-rated", november["rating"] < middle), ("higher-rated", november["rating"] >= middle)):
        b, lo, hi = compare(ready(november, weights, rows), draws=2000)["after"]
        lines.append(f"side check, {name}: {b:+.1f}%  ({lo:+.1f} to {hi:+.1f})")
    with open(results, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
