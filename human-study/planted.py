"""What can the study detect? Real October thinking times, with SHUFFLED win/loss
labels and a known effect planted, so it cannot reveal the real answer.

    python planted.py table.npz [runs]
"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from analyse import compare, verdict
from features import learn, ready

CASES = {"nothing": (0, 0, 0), "10% faster, same pattern": (0, .10, 0),
         "pattern 5% weaker": (.05, .03, 0), "pattern 10% weaker": (.10, .03, 0),
         "pattern 15% weaker": (.15, .03, 0), "bad day, losing does nothing": (0, 0, .3)}
data = None


def load(path):
    global data
    t = dict(np.load(path))
    test = t["player"] % 2 == 1
    data = ready(t, learn(t, ~test), test)
    y, v = np.log1p(data["think"]), data["value"]
    z = (v - v.mean()) / v.std()
    data["slope"], data["z"] = np.polyfit(z, y, 1)[0], z
    data["g"] = np.unique(data["player"] * 1e8 + data["game"], return_inverse=True)[1]


def trial(job):
    name, i = job
    weaker, faster, bad = CASES[name]
    rng, g = np.random.default_rng([i, 7]), data["g"]
    n = g.max() + 1
    mood = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(3 * mood if bad else 0 * mood)))
    prev, nxt = ((rng.random(n) < p).astype(float)[g] for _ in range(2))
    y = (np.log1p(data["think"]) - faster * prev
         - data["slope"] * data["z"] * (weaker * prev + bad * mood[g]))
    d = {k: data[k] for k in data if k not in ("slope", "z", "g")}
    d.update(think=np.expm1(np.maximum(y, 0)), prev_loss=prev, next_loss=nxt)
    r = compare(d, draws=300, seed=i)
    return verdict(r), r["after"][0], r["before"][0], (r["after"][2] - r["after"][1]) / 2


if __name__ == "__main__":
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    load(sys.argv[1])
    print(f"{len(data['g']):,} real moves, {data['player'].max() + 1:,} players, "
          f"{data['g'].max() + 1:,} games, {runs} runs each")
    print(f"{'planted':32}{'react':>7}{'badday':>7}{'no':>7}{'unsure':>7}{'after':>8}{'before':>8}{'+/-':>6}")
    with ProcessPoolExecutor(3, initializer=load, initargs=(sys.argv[1],)) as pool:
        for name in CASES:
            out = list(pool.map(trial, [(name, i) for i in range(runs)]))
            said = [o[0] for o in out]
            rate = "".join(f"{said.count(h) / runs:7.0%}" for h in
                           ("YES, reaction", "YES, maybe a bad day", "NO", "INCONCLUSIVE"))
            m = np.mean([o[1:] for o in out], axis=0)
            print(f"{name:32}{rate}{m[0]:8.1f}{m[1]:8.1f}{m[2]:6.1f}", flush=True)
