"""Practice runs on invented games where the right answer is known.

    python simulate.py [runs] [players] [scenario words]

The noise sizes below are GUESSES. The trial month must replace them.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # workers must not fight for cores
from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from analyse import compare, verdict

SLOPE = 0.35        # extra log time when the value of thinking is one SD higher
GAME_SLOPE = 0.30   # how much that slope varies from game to game (share of SLOPE)
NOISE = 0.80        # what the model cannot explain in one move's log time


def fake_moves(rng, players=3000, games=4, moves=10, flatter=0.0, faster=0.03,
               bad_day=0.0, pull=1.0):
    """flatter: planted drop in slope caused by a loss. bad_day: a hidden mood that
    both flattens the slope and causes losses, while losing itself does nothing."""
    g = games + 2                                     # one game either side
    mood = np.zeros((players, g))
    mood[:, 0] = rng.normal(size=players)
    for t in range(1, g):
        mood[:, t] = 0.9 * mood[:, t - 1] + np.sqrt(1 - .81) * rng.normal(size=players)
    skill = rng.normal(0, 0.3, (players, 1))
    pull = pull if bad_day else 0.0
    loss = rng.random((players, g)) < 1 / (1 + np.exp(skill - pull * mood))
    prev, nxt = loss[:, :-2].astype(float), loss[:, 2:].astype(float)
    slope = SLOPE * (1 + 0.3 * rng.normal(size=(players, 1)) + 0.2 * skill
                     + GAME_SLOPE * rng.normal(size=(players, games))
                     - flatter * prev - bad_day * mood[:, 1:-1])
    level = (np.log(7) + 0.3 * rng.normal(size=(players, 1))
             + 0.2 * rng.normal(size=(players, games)) - faster * prev)

    shape = (players, games, moves)
    full = lambda a: np.broadcast_to(a[..., None], shape).ravel()
    value = rng.gamma(0.7, size=shape)                # mostly small, a few large
    v = (value - 0.7) / np.sqrt(0.7)
    move_no = np.sort(rng.integers(11, 41, shape), axis=2)
    clock = np.maximum(31, 600 - 11 * move_no + 60 * rng.normal(size=shape))
    think = np.exp(level[..., None] + slope[..., None] * v
                   + 0.3 * (np.log(clock) - np.log(350)) + NOISE * rng.normal(size=shape))
    think = np.minimum(think, clock - 1)
    think = np.floor(clock) - np.floor(clock - think)  # whole-second clocks
    order = np.broadcast_to(np.arange(1, games + 1), (players, games))
    return {"player": full(np.broadcast_to(np.arange(players)[:, None], (players, games))),
            "think": think.ravel(), "value": value.ravel(), "clock": clock.ravel(),
            "move_no": move_no.ravel().astype(float), "prev_loss": full(prev),
            "next_loss": full(nxt), "game_in_session": full(order).astype(float),
            "rating_gap": full(rng.normal(0, 60, (players, games))),
            "white": full(rng.integers(0, 2, (players, games))).astype(float),
            "rematch": full(rng.random((players, games)) < 0.2).astype(float)}


SCENARIOS = {
    "nothing at all": {"faster": 0.0},
    "faster everywhere, judgment fine": {"faster": 0.03},
    "much faster (10%), judgment fine": {"faster": 0.10},
    "judgment 5% flatter": {"flatter": 0.05},
    "judgment 10% flatter": {"flatter": 0.10},
    "judgment 15% flatter": {"flatter": 0.15},
    "judgment 20% flatter": {"flatter": 0.20},
    "BAD DAY only, losing does nothing": {"bad_day": 0.20},
    "strong BAD DAY only": {"bad_day": 0.35},
    "extreme BAD DAY only": {"bad_day": 0.60, "pull": 3.0},
}


def one(job):
    name, players, i = job
    r = compare(fake_moves(np.random.default_rng([players, i]), players=players,
                           **SCENARIOS[name]), draws=400, seed=i)
    return verdict(r), r["after"][0], r["before"][0], (r["after"][2] - r["after"][1]) / 2


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    sizes = [int(sys.argv[2])] if len(sys.argv) > 2 else [1000, 2500, 5000]
    chosen = [s for s in SCENARIOS if len(sys.argv) < 4 or sys.argv[3] in s]
    head = ["YES, reaction", "YES, maybe a bad day", "NO", "INCONCLUSIVE"]
    print(f"{runs} runs each; 4 games per player, 10 moves per game")
    with ProcessPoolExecutor(2) as pool:
        for players in sizes:
            print(f"\n{players} players = {players * 40:,} positions for the engine")
            print(f"{'planted':36}{'react':>7}{'badday':>7}{'no':>7}{'unsure':>7}"
                  f"{'after':>8}{'before':>8}{'+/-':>6}")
            for name in chosen:
                out = list(pool.map(one, [(name, players, i) for i in range(runs)]))
                said = [o[0] for o in out]
                rates = "".join(f"{said.count(h) / runs:7.0%}" for h in head)
                nums = np.mean([o[1:] for o in out], axis=0)
                print(f"{name:36}{rates}{nums[0]:8.1f}{nums[1]:8.1f}{nums[2]:6.1f}",
                      flush=True)
