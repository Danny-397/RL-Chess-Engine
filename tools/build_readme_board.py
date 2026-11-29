"""Build assets/readme_board.svg: the home page's Italian Game line, replayed on a loop.

GitHub READMEs run no JavaScript, but CSS animations inside an SVG image do play,
so each position is a frame that is shown in turn.  Run: python tools/build_readme_board.py
"""
import os
import re

import chess
import chess.svg

# Same line as the hero board in web/static/index.html (Italian Game, Moller Attack).
SAN = ("e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4 exd4 cxd4 Bb4+ Nc3 Nxe4 O-O Bxc3 d5 Bf6 "
       "Re1 Ne7 Rxe4 d6 Bg5 Bxg5 Nxg5 O-O Nxh7").split()
STEP, HOLD = 1.1, 4.0  # seconds per move, and on the start and final positions
COLORS = {"square light": "#e7cd9c", "square dark": "#9b6842",  # the site's maple and walnut
          "square light lastmove": "#d9b77c", "square dark lastmove": "#a87a4e",
          "margin": "#1a1714", "coord": "#c9a368"}
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "readme_board.svg")


def frames():
    board, last = chess.Board(), None
    yield board.copy(), None
    for san in SAN:
        last = board.push_san(san)
        yield board.copy(), last


def build():
    # The squares and coordinates are drawn once; each frame adds only its pieces,
    # last-move squares and check marker, which keeps the file small.
    empty = chess.svg.board(chess.Board(None), size=400, colors=COLORS)
    open_tag = empty[: empty.index(">") + 1]
    base = re.sub(r"<desc>.*?</desc>|<defs>.*?</defs>", "", empty[len(open_tag): empty.rindex("</svg>")], flags=re.S)
    times, bodies, defs = [], [], []
    for i, (b, last) in enumerate(frames()):
        svg = chess.svg.board(b, lastmove=last, check=b.king(b.turn) if b.is_check() else None,
                              size=400, colors=COLORS)
        if i == 0:  # the start position uses all twelve piece shapes
            defs.append(re.search(r"<defs>(.*?)</defs>", svg, re.S).group(1))
        if b.is_check() and len(defs) == 1:
            defs.append(re.search(r"<radialGradient.*?</radialGradient>", svg, re.S).group(0))
        marks = re.findall(r'<rect[^>]*(?:lastmove|check)[^>]*/>', svg)
        pieces = re.findall(r"<use [^>]*/>", svg)
        bodies.append("".join(marks + pieces))
        times.append(HOLD if i in (0, len(SAN)) else STEP)
    total = sum(times)
    css, start = [], 0.0
    for i, t in enumerate(times):
        a, z = 100 * start / total, 100 * (start + t) / total
        # Frame i is visible only in [a, z). Its class is "fr<i>" because python-chess
        # already uses "f1".."f8" for the f-file squares.
        css.append(f"@keyframes fr{i}{{0%{{opacity:0}}{a:.3f}%{{opacity:1}}{z:.3f}%{{opacity:0}}100%{{opacity:0}}}}"
                   f".fr{i}{{animation:fr{i} {total:.1f}s step-end infinite}}")
        start += t
    groups = "".join(f'<g class="fr{i}" opacity="{1 if i == 0 else 0}">{body}</g>' for i, body in enumerate(bodies))
    out = f"{open_tag}<style>{''.join(css)}</style><defs>{''.join(defs)}</defs>{base}{groups}</svg>"
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    return len(bodies), total, len(out)


if __name__ == "__main__":
    n, total, size = build()
    assert n == len(SAN) + 1
    print(f"{n} frames, {total:.1f}s loop, {size / 1024:.0f} KiB -> assets/readme_board.svg")
