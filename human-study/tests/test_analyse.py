import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from analyse import compare, verdict
from simulate import fake_moves


def run(**k):
    return compare(fake_moves(np.random.default_rng(5), players=12000, **k), draws=200)


def test_finds_a_planted_drop():
    r = run(flatter=0.20)
    assert -26 < r["after"][0] < -14 and verdict(r) == "YES, reaction"


def test_faster_everywhere_is_not_worse_judgment():
    r = run(faster=0.10)
    assert verdict(r) == "NO" and r["speed"][2] < 0


def test_bad_day_is_not_called_a_reaction():
    assert verdict(run(bad_day=0.35)) != "YES, reaction"


def test_verdict_rules():
    v = lambda a, d=(-9, -12, -6): verdict({"after": a, "difference": d})
    assert v((-15, -20, -10)) == "YES, reaction"
    assert v((-15, -20, -10), (-2, -6, 2)) == "YES, maybe a bad day"
    assert v((-5, -8, -2)) == "NO"
    assert v((-9, -16, -2)) == v((-15, -31, 1)) == v((12, 5, 19)) == "INCONCLUSIVE"
