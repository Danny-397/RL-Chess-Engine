"""Ordinary thinking times by kind of position (the chart on rlchess.xyz/#people).

    python describe.py october.npz

Uses every October move together, never split by win or loss.
"""
import sys
import numpy as np

t = np.load(sys.argv[1])
X, think = t["X"], t["think"]
moves = np.exp(X[:, 3])
kinds = {"Fewer than 10 legal moves": moves < 9.5, "In check": X[:, 2] == 1, "Can take back": X[:, 0] == 1,
         "Nothing to capture": X[:, 6] == 1, "A piece in danger": X[:, 8] == 1,
         "30 or more legal moves": moves > 29.5, "All moves": think >= 0}
for name, rows in sorted(kinds.items(), key=lambda k: think[k[1]].mean()):
    print(f"{name:28}{think[rows].mean():6.1f}s average{np.median(think[rows]):5.0f}s median{rows.sum():10,} moves")
