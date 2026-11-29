"""The Learn tab's lessons and puzzles must be legal chess, move by move.

Runs the rules half of tools/check_learn_content.py: every FEN is a legal
position, every solution line is legal, mate lines end in mate, and hints,
notes and alternative answers point at real moves. (The engine half, which
checks that the answers are actually best, needs Stockfish and is run by hand.)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import check_learn_content as clc  # noqa: E402


def test_learn_content_is_legal_chess():
    assert clc.check_rules() == []


def test_every_lesson_level_has_lessons():
    lessons = clc.load("lessons.json")["lessons"]
    for level in clc.LESSON_LEVELS:
        assert any(l["level"] == level for l in lessons), level
    openings = [l for l in lessons if l["level"] == "openings"]
    assert {l.get("side") for l in openings} == {"w", "b"}
