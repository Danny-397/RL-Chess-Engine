"""Read a slice of a Lichess month and pick moves to score.

    .venv/Scripts/python -I read_games.py data/trial/2026-10-part.pgn.zst data/trial/moves.csv [players]

Pass 1 lists every game so we know what each player did just before and after.
Pass 2 returns to the chosen games for their moves. Usernames are never saved.
Prints counts only, nothing about results.
"""
import csv, io, random, re, sys
from calendar import timegm
from collections import Counter

import chess, chess.pgn, zstandard

GAP = 600                 # seconds allowed between one game and the next
MOVES_PER_GAME, GAMES_PER_PLAYER = 10, 4
CLK = re.compile(rb"%clk (\d+):(\d\d):(\d\d)")
TAG = re.compile(rb'\[(\w+) "([^"]*)"\]')


def games(path):
    """Yield (headers, movetext) as bytes. A cut-off last game is dropped."""
    rest = b""
    with open(path, "rb") as f:
        reader = zstandard.ZstdDecompressor().stream_reader(f)
        while True:
            try:
                chunk = reader.read(1 << 22)
            except zstandard.ZstdError:
                break
            if not chunk:
                break
            parts = (rest + chunk).split(b"\n\n[Event ")
            rest = b"\n\n[Event " + parts.pop() if len(parts) > 1 else parts.pop()
            for p in parts:
                head, _, moves = p.strip().partition(b"\n\n")
                yield (head if head.startswith(b"[Event") else b"[Event " + head), moves


def clocks(moves):
    return [int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in CLK.findall(moves)]


def start_time(t):
    y, mo, d = map(int, t[b"UTCDate"].split(b"."))
    h, mi, s = map(int, t[b"UTCTime"].split(b":"))
    return timegm((y, mo, d, h, mi, s))


def duration(base, inc, clk):
    """Time both sides used, from the last clock each one showed."""
    white, black = clk[0::2], clk[1::2]
    used = base - white[-1] + inc * (len(white) - 1)
    return used + (base - black[-1] + inc * (len(black) - 1) if black else 0)


def index(path):
    """One entry per player per game: (start, end, game number, white?, score)."""
    played, why = {}, Counter()
    for n, (head, moves) in enumerate(games(path)):
        t = dict(TAG.findall(head))
        why["games read"] += 1
        base, _, inc = t.get(b"TimeControl", b"-").partition(b"+")
        clk = clocks(moves)
        if not inc or len(clk) < 2:
            why["no clock or no moves"] += 1
            continue
        base, inc = int(base), int(inc)
        bot = b"BOT" in (t.get(b"WhiteTitle"), t.get(b"BlackTitle"))
        ok = 300 <= base <= 600 and inc <= 5 and not bot and len(clk) >= 30
        why["right speed, long enough, no bots"] += ok
        begin = start_time(t)
        end = begin + duration(base, inc, clk)
        score = {b"1-0": 1, b"0-1": 0}.get(t[b"Result"], .5)
        gap = int(t[b"WhiteElo"]) - int(t[b"BlackElo"])
        for me, you, white in ((t[b"White"], t[b"Black"], 1), (t[b"Black"], t[b"White"], 0)):
            played.setdefault(me, []).append(
                (begin, end, n, white, score if white else 1 - score, ok,
                 gap if white else -gap, int(t[b"WhiteElo" if white else b"BlackElo"]), hash(you)))
    return played, why


def choose(played, players, rng):
    """Middle games: one decisive game close before and one close after."""
    wanted, usable, found = {}, [], 0
    for name, g in played.items():
        g.sort()
        mids, spot = [], 1
        for i in range(1, len(g) - 1):
            a, b, c = g[i - 1:i + 2]
            spot = spot + 1 if 0 <= b[0] - a[1] <= GAP else 1
            if (b[5] and a[4] != .5 and c[4] != .5 and -5 <= b[0] - a[1] <= GAP
                    and -5 <= c[0] - b[1] <= GAP):
                mids.append((b, 1 - a[4], 1 - c[4], spot, int(a[8] == b[8])))
        found += len(mids)
        if mids:
            usable.append(mids)
    rng.shuffle(usable)
    for code, mids in enumerate(usable[:players]):       # the code replaces the name
        for m in rng.sample(mids, min(GAMES_PER_PLAYER, len(mids))):
            wanted.setdefault(m[0][2], []).append((code, *m))
    return wanted, len(usable), found


def positions(moves, white, base, inc):
    """The player's own moves after their 10th, with a real choice and 30+ seconds."""
    game = chess.pgn.read_game(io.StringIO(moves.decode()))
    clk, board, out, took = clocks(moves), game.board(), [], ""
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= len(clk):
            break
        if (ply % 2 == 0) == bool(white) and ply // 2 >= 10:
            before = clk[ply - 2]
            if before >= 30 and board.legal_moves.count() > 1:
                out.append((board.fen(), move.uci(), before - clk[ply] + inc, before, ply // 2 + 1, took))
        took = chess.square_name(move.to_square) if board.is_capture(move) else ""
        board.push(move)
    return out


def main(path, out, players):
    rng = random.Random(1)
    played, why = index(path)
    wanted, usable, found = choose(played, players, rng)
    total = len(played)
    played.clear()
    rows = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("player game fen move think clock move_no took_on prev_loss next_loss "
                   "game_in_session rating_gap rating white rematch base inc".split())
        for n, (head, moves) in enumerate(games(path)):
            for code, b, prev, nxt, spot, again in wanted.get(n, ()):
                base, inc = map(int, dict(TAG.findall(head))[b"TimeControl"].split(b"+"))
                pos = positions(moves, b[3], base, inc)
                for p in rng.sample(pos, min(MOVES_PER_GAME, len(pos))):
                    w.writerow([code, n, *p, int(prev), int(nxt), spot, b[6], b[7], b[3],
                                again, base, inc])
                    rows += 1
    for k, v in why.items():
        print(f"{k:36}{v:>10,}")
    print(f"{'players seen':36}{total:>10,}\n{'players with a usable middle game':36}{usable:>10,}"
          f"\n{'usable middle games':36}{found:>10,}\n{'moves saved':36}{rows:>10,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2500)
