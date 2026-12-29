"""Looked at AFTER the result was seen. Cannot change the answer in results.txt.

    python exploratory.py october.npz october-full.npz november.npz

1. The October table used for the locked test was built from a file still being
   written, so it held about 70% of the intended moves. Does that matter?
2. Players sped up after a loss. Were they already faster in the game before one?
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from analyse import columns
from features import learn, ready

part, full, nov = (dict(np.load(p)) for p in sys.argv[1:4])
a, b = nov["X"] @ learn(part), nov["X"] @ learn(full)
print(f"October moves used {len(part['think']):,}, intended {len(full['think']):,}")
print(f"usual time for November moves, partial vs full October: correlation {np.corrcoef(a, b)[0, 1]:.5f}")

d = ready(nov, learn(part))
X, y, p = columns(d), np.log1p(d["think"]), d["player"]
n = p.max() + 1
M = np.column_stack([X, y]); count = np.bincount(p, minlength=n)
M = M - (np.column_stack([np.bincount(p, c, n) for c in M.T]) / count[:, None])[p]
k = M.shape[1]
cross = np.empty((n, k * k))
for i in range(k):
    for j in range(k):
        cross[:, i * k + j] = np.bincount(p, M[:, i] * M[:, j], n)
def fit(S):
    S = S.reshape(k, k); c = np.linalg.solve(S[:-1, :-1], S[:-1, -1])
    return 100 * np.expm1([c[3], c[4], c[3] - c[4]])
w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 2000)
lo, hi = np.percentile([fit(S) for S in w @ cross], [2.5, 97.5], axis=0)
for name, m, l, h in zip(("speed after a loss", "speed before a loss", "difference"), fit(cross.sum(0)), lo, hi):
    print(f"{name:20} {m:+.1f}%  (95% range {l:+.1f} to {h:+.1f})")
