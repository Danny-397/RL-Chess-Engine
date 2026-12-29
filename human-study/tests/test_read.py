import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import random
import zstandard
from read_games import choose, clocks, duration, games, positions

C = "{ [%%clk 0:%02d:%02d] }"


def shuffle_game(n=14, base=300):
    """Knights go out and back; White spends 5s a move, Black 2s."""
    w, b, text = base, base, []
    for i in range(n):
        if i: w -= 5; b -= 2
        a, c = ("Nf3", "Nf6") if i % 2 == 0 else ("Ng1", "Ng8")
        text.append(f"{i+1}. {a} {C % divmod(w, 60)} {i+1}... {c} {C % divmod(b, 60)}")
    return (" ".join(text) + " 1-0").encode()


def test_clock_and_think_time():
    m = shuffle_game()
    assert clocks(m)[:4] == [300, 300, 295, 298]
    assert duration(300, 0, clocks(m)) == 13 * 7
    white, black = positions(m, 1, 300, 0), positions(m, 0, 300, 0)
    assert [p[2] for p in white] == [5] * 4 and [p[2] for p in black] == [2] * 4
    assert white[0][3:] == (300 - 45, 11, "") and " w " in white[0][0]
    assert positions(m, 1, 300, 3)[0][2] == 8           # increment is added back


def test_splits_games_and_drops_cut_off_one(tmp_path):
    g = b'[Event "x"]\n[White "a"]\n\n1. e4 1-0'
    p = tmp_path / "g.zst"
    p.write_bytes(zstandard.compress(b"\n\n".join([g, g, g]) + b"\n\n[Event "))
    got = list(games(p))
    assert len(got) == 3 and all(h.startswith(b'[Event "x"]') and m == b"1. e4 1-0" for h, m in got)


def entry(start, end, n, score, ok=True):
    return (start, end, n, 1, score, ok, 0, 1500, 7)


def test_only_close_decisive_neighbours_count():
    near = [entry(0, 300, 0, 0), entry(310, 600, 1, 1), entry(620, 900, 2, 0)]
    far = [entry(0, 300, 3, 0), entry(5000, 5300, 4, 1), entry(5310, 5600, 5, 0)]
    drawn = [entry(0, 300, 6, .5), entry(310, 600, 7, 1), entry(620, 900, 8, 0)]
    wanted, _, found = choose({b"a": near, b"b": far, b"c": drawn}, 10, random.Random(1))
    assert list(wanted) == [1] and found == 1
    code, b, prev_loss, next_loss, spot, again = wanted[1][0]
    assert (prev_loss, next_loss, spot, again) == (1, 1, 2, 1)
