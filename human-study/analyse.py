"""The planned comparison: after a loss, does thinking time follow the usual pattern
less closely? One row per move; "value" is the usual time for that position. See PLAN.md."""
import numpy as np

LINE = 10.0     # percent change in the slope that counts as big enough to matter


def columns(d):
    """Predictors. The slope terms are the ones multiplied by v."""
    z = lambda x: (x - x.mean()) / x.std()
    v, clock = z(d["value"]), z(np.log(d["clock"]))
    after, before = d["prev_loss"] - 0.5, d["next_loss"] - 0.5
    n = d["player"].max() + 1
    count = np.maximum(np.bincount(d["player"], minlength=n), 1)
    usual = lambda x: (np.bincount(d["player"], x, n) / count)[d["player"]]
    gap = z(d["rating_gap"])
    return np.column_stack([
        v, v * after, v * before, after, before,
        clock, v * clock, z(d["move_no"]), gap, v * gap, z(d["game_in_session"]),
        d["white"], d["rematch"],
        # players who lose often may differ in slope: compare each with themselves
        v * usual(after), v * usual(before)])


def compare(d, draws=1000, seed=0):
    """Percent change in slope after a loss, before a loss, and the difference."""
    X, y, p = columns(d), np.log1p(d["think"]), d["player"]
    n = p.max() + 1
    count = np.maximum(np.bincount(p, minlength=n), 1)
    M = np.column_stack([X, y])
    means = np.column_stack([np.bincount(p, col, n) for col in M.T]) / count[:, None]
    M = M - means[p]                                  # each player against themselves
    k = M.shape[1]
    cross = np.empty((n, k * k))
    for i in range(k):
        for j in range(i, k):
            cross[:, i * k + j] = cross[:, j * k + i] = np.bincount(p, M[:, i] * M[:, j], n)

    def fit(S):
        S = S.reshape(k, k)
        b = np.linalg.solve(S[:-1, :-1], S[:-1, -1])
        return np.array([100 * b[1] / b[0], 100 * b[2] / b[0],
                         100 * (b[1] - b[2]) / b[0], 100 * np.expm1(b[3])])

    best = fit(cross.sum(0))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), draws)      # redraw whole players
    sample = np.array([fit(S) for S in weights @ cross])
    low, high = np.percentile(sample, [2.5, 97.5], axis=0)
    names = ["after", "before", "difference", "speed"]
    return {m: (best[i], low[i], high[i]) for i, m in enumerate(names)}


def verdict(r):
    best, low, high = r["after"]
    if high < 0 and best <= -LINE:
        # a reaction to losing must be clearly larger than the bad-day effect
        return "YES, reaction" if r["difference"][2] < 0 else "YES, maybe a bad day"
    if low > -LINE and high < LINE:
        return "NO"
    return "INCONCLUSIVE"
