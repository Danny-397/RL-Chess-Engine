"""Check the Learn tab's lessons and puzzles (web/static/learn/*.json).

Without an engine it checks what the page relies on: every FEN is a legal
position, every solution line is legal move by move, "mate" lines end in
checkmate, alternative answers are legal and only on the last move, hints,
notes and wrong-move notes point at real moves, and ids are unique. Opening
lines are written in SAN with a note per move: every move must be legal, every
position explained somewhere in the lesson, and every line must end on the
learner's move. The step-by-step lessons get the same care: squares and arrows
are on the board, coins can be collected in exactly the number of moves the page
promises, and questions have one answer and a reply for each choice. The test suite runs exactly this (tests/test_learn_content.py).

With --stockfish it also asks the engine whether the answers are right: each
of your moves must be the engine's choice (or within --margin pawns of it, or
an equally fast mate); in puzzles it must also be the only good move, so a
player is never told a sound alternative is wrong; and the opponent's replies
must be the engine's best defence (or within the margin). Opening lines are
book, not engine choices, so there the learner's moves only have to stay within
--book-margin pawns of the best move.

    python tools/check_learn_content.py
    python tools/check_learn_content.py --stockfish path/to/stockfish.exe
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEARN = os.path.join(ROOT, "web", "static", "learn")
LEVELS = {"beginner", "intermediate", "advanced"}
LESSON_LEVELS = LEVELS | {"basics", "openings", "endgames"}
THEMES = {"Mate in 1", "Mate in 2", "Mate in 3", "Fork", "Pin", "Skewer", "Hanging piece",
          "Discovered attack", "Defence", "Winning material", "Combination", "In-between move",
          "Promotion", "Endgame"}


def load(name: str) -> dict:
    with open(os.path.join(LEARN, name), encoding="utf-8") as f:
        return json.load(f)


def check_exercise(where: str, ex: dict, problems: list[str]) -> None:
    """Rules-only checks for one exercise (a lesson step or a puzzle)."""
    def bad(msg: str) -> None:
        problems.append(f"{where}: {msg}")

    try:
        board = chess.Board(ex["fen"])
    except (KeyError, ValueError) as e:
        bad(f"bad FEN ({e})"); return
    if not board.is_valid():
        bad(f"illegal position ({board.status()!r})"); return
    if board.is_game_over():
        bad("position is already over"); return
    line = ex.get("line") or []
    if not line:
        bad("empty line"); return
    mine = (len(line) + 1) // 2
    last_mine = (mine - 1) * 2
    if len(line) % 2 == 0:
        bad("line must end with your move")
    accept = {int(k): v for k, v in (ex.get("accept") or {}).items()}
    for k in accept:
        if k * 2 != last_mine:
            bad(f"accept on move {k}: alternatives are only allowed on your last move")
    for ply, uci in enumerate(line):
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            bad(f"ply {ply}: not UCI {uci!r}"); return
        if mv not in board.legal_moves:
            bad(f"ply {ply}: illegal move {uci} in {board.fen()}"); return
        if ply % 2 == 0:
            for alt in accept.get(ply // 2, []):
                if chess.Move.from_uci(alt) not in board.legal_moves:
                    bad(f"accept {alt} is illegal at ply {ply}")
            for w in ex.get("wrong") or {}:
                pass
        board.push(mv)
        if board.is_game_over() and ply != len(line) - 1:
            bad(f"game ends at ply {ply} before the line does")
            return
    if ex.get("mate") and not board.is_checkmate():
        bad("marked mate but the line does not end in checkmate")
    hints = ex.get("hints") or []
    if len(hints) > mine:
        bad("more hint groups than moves of yours")
    if not hints or not hints[0]:
        bad("needs at least one hint for the first move")
    for k in (ex.get("notes") or {}):
        if not 0 <= int(k) < mine:
            bad(f"note for move {k} does not exist")
    first = chess.Board(ex["fen"])
    for w in ex.get("wrong") or {}:
        try:
            wm = chess.Move.from_uci(w)
        except ValueError:
            bad(f"wrong-move key {w!r} is not UCI"); continue
        if w == line[0] or w in accept.get(0, []):
            bad(f"wrong-move note for {w}, which is an accepted answer")
        elif wm not in first.legal_moves and mine == 1:
            bad(f"wrong-move note for illegal move {w}")
    if not (ex.get("explain") or "").strip():
        bad("missing explanation")


def check_lines(les: dict, problems: list[str]) -> None:
    """An opening lesson's lines: [[san, note], ...] from the starting position."""
    lid, side = les.get("id"), les.get("side")
    if side not in ("w", "b"):
        problems.append(f"lesson {lid}: lines need a side (w or b)"); return
    starts = les.get("starts")           # plies until the opening is recognisable (Game Review links)
    if not isinstance(starts, int) or not 1 <= starts <= min(len(ln.get("moves") or []) for ln in les["lines"]):
        problems.append(f"lesson {lid}: starts must be a ply number every line reaches")
    ids: set[str] = {"challenges"}       # the route name the challenges use
    noted: set[str] = set()              # positions explained so far in this lesson
    for ln in les["lines"]:
        where = f"lesson {lid} line {ln.get('id')}"
        if not ln.get("id") or ln["id"] in ids:
            problems.append(f"{where}: missing, duplicate or reserved id")
        ids.add(ln.get("id"))
        for key in ("name", "summary", "moves", "explain"):
            if not ln.get(key):
                problems.append(f"{where}: missing {key}")
        board, wrong = chess.Board(), dict(ln.get("wrong") or {})
        for san, note in ln.get("moves") or []:
            num = f"{board.fullmove_number}{'.' if board.turn else '...'}"
            for key in [k for k in wrong if re.fullmatch(re.escape(num) + r"[^.]+", k)]:
                try:
                    if board.san(board.parse_san(key[len(num):])) == san:
                        problems.append(f"{where}: wrong-move note for {key}, which is the line's move")
                except ValueError:
                    problems.append(f"{where}: wrong-move note for illegal move {key}")
                del wrong[key]
            try:
                mv = board.parse_san(san)
            except ValueError:
                problems.append(f"{where}: illegal move {num}{san}"); break
            if board.san(mv) != san:
                problems.append(f"{where}: write {num}{san} as {board.san(mv)}")
            board.push(mv)
            pos = " ".join(m.uci() for m in board.move_stack)
            if note.strip():
                noted.add(pos)
            elif pos not in noted:
                problems.append(f"{where}: {num}{san} has no note, here or in an earlier line")
        else:
            if board.turn == (side == "w"):
                problems.append(f"{where}: must end with your move")
        for key in wrong:
            problems.append(f"{where}: wrong-move note {key} points at no position in the line")


def solo_moves(board: chess.Board, hero: int) -> list[chess.Move]:
    """Moves of the one piece the learner has in a "collect" step (SoloGame in learn.js)."""
    return [m for m in board.legal_moves if m.from_square == hero]


def collect_par(step: dict, limit: int = 8) -> int | None:
    """The fewest moves that collect every target, or None if it takes more than `limit`."""
    start = chess.Board(step["fen"])
    layer = {(start.fen(), chess.parse_square(step["piece"]), frozenset(step["targets"]))}
    seen = set(layer)
    for n in range(1, limit + 1):
        nxt = set()
        for fen, hero, left in layer:
            board = chess.Board(fen)
            for m in solo_moves(board, hero):
                if m.promotion not in (None, chess.QUEEN):
                    continue
                b = board.copy(stack=False)
                b.push(m)
                b.turn, b.ep_square, b.halfmove_clock, b.fullmove_number = chess.WHITE, None, 0, 1
                if step.get("guard") and b.is_attacked_by(chess.BLACK, m.to_square):
                    continue
                rest = left - {chess.square_name(m.to_square)}
                if not rest:
                    return n
                state = (b.fen(), m.to_square, rest)
                if state not in seen:
                    seen.add(state)
                    nxt.add(state)
        layer = nxt
    return None


def check_picture(where: str, pic: dict, problems: list[str], default: str | None = None) -> None:
    """A position with squares and arrows drawn on it, and moves the page plays by itself."""
    try:
        board = chess.Board(pic.get("fen") or default or "")
        for sq in pic.get("squares") or []:
            chess.parse_square(sq)
        for a in pic.get("arrows") or []:
            chess.Move.from_uci(a)
        for uci in pic.get("play") or []:
            if chess.Move.from_uci(uci) not in board.legal_moves:
                problems.append(f"{where}: illegal move {uci} in the picture"); return
            board.push_uci(uci)
    except ValueError as e:
        problems.append(f"{where}: bad picture ({e})")


def check_step(where: str, st: dict, problems: list[str]) -> None:
    """One step of a step-by-step lesson: show, tap, choice, collect or play."""
    kind = st.get("type")
    if kind == "play":
        if not (st.get("objective") or "").strip():
            problems.append(f"{where}: missing objective")
        check_exercise(where, st, problems)
        return
    if not (st.get("text") or "").strip():
        problems.append(f"{where}: missing text")
    if not st.get("fen"):
        problems.append(f"{where}: missing fen"); return
    check_picture(where, st, problems)
    if kind == "tap":
        for sq, text in st.get("find") or [("", "")]:
            if sq not in chess.SQUARE_NAMES or not text:
                problems.append(f"{where}: bad square {sq!r}")
    elif kind == "choice":
        opts = st.get("options") or []
        if len(opts) < 2 or not all(len(o) == 2 and all(o) for o in opts) or st.get("answer") not in range(len(opts)):
            problems.append(f"{where}: needs two or more [answer, reply] options and a valid answer")
    elif kind == "collect":
        par = collect_par(st)
        if par != st.get("par"):
            problems.append(f"{where}: par is {st.get('par')}, but the shortest way takes {par}")
    elif kind != "show":
        problems.append(f"{where}: unknown step type {kind!r}")
    if kind in ("tap", "collect") and not st.get("done"):
        problems.append(f"{where}: missing done text")


def check_rules() -> list[str]:
    problems: list[str] = []
    L = load("lessons.json")
    ids = set()
    level_ids = [lv["id"] for lv in L["levels"]]
    if set(level_ids) != LESSON_LEVELS:
        problems.append(f"lesson levels {level_ids} != {sorted(LESSON_LEVELS)}")
    for les in L["lessons"]:
        lid = les.get("id")
        if lid in ids:
            problems.append(f"duplicate lesson id {lid}")
        ids.add(lid)
        if les.get("level") not in LESSON_LEVELS:
            problems.append(f"lesson {lid}: bad level {les.get('level')}")
        needs = ("steps",) if "steps" in les else ("body", "lines" if les.get("level") == "openings" else "exercises")
        for key in ("title", "summary") + needs:
            if not les.get(key):
                problems.append(f"lesson {lid}: missing {key}")
        if les.get("lines"):
            check_lines(les, problems)
            if les.get("exercises") and not les.get("challengeIntro"):
                problems.append(f"lesson {lid}: challenges need a challengeIntro")
        for i, st in enumerate(les.get("steps") or []):
            check_step(f"lesson {lid} step {i + 1}", st, problems)
        if les.get("exercises") and not les.get("lines"):      # one picture per paragraph; {} is the first exercise's position
            if len(les.get("show") or []) != len(les["body"]):
                problems.append(f"lesson {lid}: needs one entry in show for each paragraph")
            for i, pic in enumerate(les.get("show") or []):
                check_picture(f"lesson {lid} show {i}", pic, problems, les["exercises"][0]["fen"])
        for i, ex in enumerate(les.get("exercises") or []):
            if not (ex.get("objective") or "").strip():
                problems.append(f"lesson {lid} ex {i}: missing objective")
            check_exercise(f"lesson {lid} ex {i}", ex, problems)
    P = load("puzzles.json")
    pids = set()
    for pz in P["puzzles"]:
        pid = pz.get("id")
        if pid in pids:
            problems.append(f"duplicate puzzle id {pid}")
        pids.add(pid)
        if pz.get("level") not in LEVELS:
            problems.append(f"puzzle {pid}: bad level {pz.get('level')}")
        if not pz.get("themes") or not set(pz["themes"]) <= THEMES:
            problems.append(f"puzzle {pid}: bad themes {pz.get('themes')}")
        n = {"Mate in 1": 1, "Mate in 2": 2, "Mate in 3": 3}
        for t, k in n.items():
            if t in pz.get("themes", []):
                if not pz.get("mate"):
                    problems.append(f"puzzle {pid}: {t} without mate: true")
                if (len(pz["line"]) + 1) // 2 != k:
                    problems.append(f"puzzle {pid}: {t} but {(len(pz['line']) + 1) // 2} moves")
        check_exercise(f"puzzle {pid}", pz, problems)
    return problems


# --------------------------------------------------------------------------- #
# Engine checks
# --------------------------------------------------------------------------- #
def _cp(score) -> float:
    s = score.relative
    if s.is_mate():
        m = s.mate()
        return (100000 - abs(m) * 100) * (1 if m > 0 else -1) / 100
    return s.score() / 100


def check_engine(path: str, depth: int, margin: float, unique_gap: float, book_margin: float,
                 only: set[str] | None = None) -> list[str]:
    import chess.engine

    notes: list[str] = []
    eng = chess.engine.SimpleEngine.popen_uci(path)

    def run(where: str, ex: dict, strict: bool) -> None:
        board = chess.Board(ex["fen"])
        line = ex["line"]
        accept = {int(k): v for k, v in (ex.get("accept") or {}).items()}
        for ply, uci in enumerate(line):
            mv = chess.Move.from_uci(uci)
            last = ply == len(line) - 1
            if ply % 2 == 0:
                info = eng.analyse(board, chess.engine.Limit(depth=depth), multipv=5)
                best = info[0]
                scores = {x["pv"][0].uci(): _cp(x["score"]) for x in info}
                if mv.uci() not in scores:
                    one = eng.analyse(board, chess.engine.Limit(depth=depth), root_moves=[mv])
                    scores[mv.uci()] = _cp(one["score"])
                ok = set([uci] + accept.get(ply // 2, []))
                top = _cp(best["score"])
                mine = scores[uci]
                if ex.get("mate") and last:
                    pass  # any mate counts on the last move
                elif top - mine > margin:
                    notes.append(f"{where} ply {ply}: {board.san(mv)} is {mine:+.2f}, engine prefers "
                                 f"{board.san(best['pv'][0])} {top:+.2f}")
                if strict and not (ex.get("mate") and last):
                    rivals = [(m, s) for m, s in scores.items() if m not in ok]
                    if rivals:
                        m2, s2 = max(rivals, key=lambda x: x[1])
                        if mine - s2 < unique_gap and not (s2 > 900 and mine > 900 and s2 < mine):
                            notes.append(f"{where} ply {ply}: not unique, "
                                         f"{board.san(chess.Move.from_uci(m2))} {s2:+.2f} vs {board.san(mv)} {mine:+.2f}")
            else:
                info = eng.analyse(board, chess.engine.Limit(depth=depth), multipv=3)
                top = _cp(info[0]["score"])
                one = eng.analyse(board, chess.engine.Limit(depth=depth), root_moves=[mv])
                mine = _cp(one["score"])
                # Once the defender is lost either way, which losing reply is "best"
                # is noise at this depth; only flag replies that throw away a fight.
                if top - mine > margin and top > -4:
                    notes.append(f"{where} ply {ply}: reply {board.san(mv)} {mine:+.2f} is weaker than "
                                 f"{board.san(info[0]['pv'][0])} {top:+.2f}")
            board.push(mv)

    for les in load("lessons.json")["lessons"]:
        if only and les["id"] not in only:
            continue
        for i, ex in enumerate((les.get("exercises") or []) + [s for s in les.get("steps") or [] if s["type"] == "play"]):
            run(f"lesson {les['id']} ex {i}", ex, strict=False)
        for ln in les.get("lines") or []:
            board = chess.Board()
            for san, _ in ln["moves"]:
                mv = board.parse_san(san)
                if board.turn == (les["side"] == "w"):
                    best = eng.analyse(board, chess.engine.Limit(depth=depth))
                    mine = eng.analyse(board, chess.engine.Limit(depth=depth), root_moves=[mv])
                    if _cp(best["score"]) - _cp(mine["score"]) > book_margin:
                        notes.append(f"lesson {les['id']} line {ln['id']}: {san} is {_cp(mine['score']):+.2f}, engine "
                                     f"prefers {board.san(best['pv'][0])} {_cp(best['score']):+.2f}")
                board.push(mv)
    for pz in load("puzzles.json")["puzzles"] if not only else []:
        run(f"puzzle {pz['id']}", pz, strict=True)
    eng.quit()
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stockfish", help="path to a UCI engine for the answer checks")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--margin", type=float, default=0.6, help="pawns an answer may trail the engine's best")
    ap.add_argument("--unique-gap", type=float, default=1.5, help="pawns a puzzle answer must beat every other move by")
    ap.add_argument("--book-margin", type=float, default=0.8, help="pawns an opening move may trail the engine's best")
    ap.add_argument("--only", nargs="+", metavar="LESSON", help="engine-check just these lessons (ids)")
    args = ap.parse_args()
    problems = check_rules()
    for p in problems:
        print("RULES:", p)
    # The engine pass assumes legal lines, so it only runs once the rules pass.
    notes = check_engine(args.stockfish, args.depth, args.margin, args.unique_gap, args.book_margin,
                         set(args.only or [])) if args.stockfish and not problems else []
    for n in notes:
        print("ENGINE:", n)
    L, P = load("lessons.json"), load("puzzles.json")
    print(f"{len(L['lessons'])} lessons, {sum(len(l.get('lines') or []) for l in L['lessons'])} opening lines, "
          f"{sum(len(l.get('exercises') or []) for l in L['lessons'])} exercises, "
          f"{sum(len(l.get('steps') or []) for l in L['lessons'])} steps, {len(P['puzzles'])} puzzles: {len(problems)} rule problems, {len(notes)} engine notes")
    return 1 if problems or notes else 0


if __name__ == "__main__":
    sys.exit(main())
