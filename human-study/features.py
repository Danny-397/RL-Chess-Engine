"""How long do players usually think about this kind of position?

    python features.py moves.csv table.npz     (one row per move, no names)

Uses only what the player can see before moving, never the move they chose.
"""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chess
import numpy as np

WORTH = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def features(fen, took_on):
    """Only what the player sees before moving; never the move they chose."""
    b = chess.Board(fen)
    me, legal = b.turn, list(b.legal_moves)
    caps = [m for m in legal if b.is_capture(m)]
    danger = gain = 0
    for sq, piece in b.piece_map().items():
        hit = b.attackers(not piece.color, sq)
        if not hit or piece.piece_type == 6:
            continue
        cheapest = min(WORTH[b.piece_type_at(h)] or 10 for h in hit)
        guarded = bool(b.attackers(piece.color, sq))
        lose = max(0, WORTH[piece.piece_type] - (cheapest if guarded else 0))
        if piece.color == me: danger = max(danger, lose)
        else: gain = max(gain, lose)
    recapture = bool(took_on) and any(chess.square_name(m.to_square) == took_on for m in caps)
    bal = sum((1 if p.color == me else -1) * WORTH[p.piece_type] for p in b.piece_map().values())
    n = len(legal)
    return [recapture, bool(took_on), b.is_check(), np.log(n), n <= 3, len(caps), len(caps) == 0,
            danger, danger > 0, gain, gain > 0, danger * gain, len(b.piece_map()),
            abs(bal), bal, sum(b.gives_check(m) for m in legal) > 0]


KEEP = ("player game think clock move_no prev_loss next_loss game_in_session "
        "rating_gap rating white rematch base").split()


def one(row):
    return features(row["fen"], row["took_on"])


def build(src, workers=4):
    with open(src, newline="") as f:
        rows = [r for r in csv.DictReader(f) if float(r["think"]) >= 0]
    with ProcessPoolExecutor(workers) as pool:
        X = np.array(list(pool.map(one, rows, chunksize=500)), float)
    X = np.column_stack([X, X[:, 3] ** 2, X[:, 5] ** 2, X[:, 12] ** 2,
                         X[:, [0]] * X[:, [5, 9, 12]]])
    return {"X": X, **{k: np.array([float(r[k]) for r in rows]) for k in KEEP}}


def learn(t, rows=slice(None)):
    """Weights for 'usual time', holding clock, move number, rating and speed fixed."""
    A = np.column_stack([np.ones(len(t["think"])), t["X"], np.log(t["clock"]), t["move_no"],
                         t["move_no"] ** 2, t["rating"], t["base"]])[rows]
    return np.linalg.lstsq(A, np.log1p(t["think"][rows]), rcond=None)[0][1:1 + t["X"].shape[1]]


def ready(t, weights, rows=slice(None)):
    """The table in the form analyse.compare wants."""
    d = {k: t[k][rows] for k in KEEP}
    d["value"] = (t["X"] @ weights)[rows]
    d["player"] = np.unique(d["player"], return_inverse=True)[1]
    return d


if __name__ == "__main__":
    t = build(sys.argv[1])
    np.savez_compressed(sys.argv[2], **t)
    print(f"{len(t['think']):,} moves, {len(np.unique(t['player'])):,} players")
