"""The web API caps what a request may ask the searcher to do."""

import json
import time
from pathlib import Path

import chess

import search
from web import server


def test_depth_and_top_n_are_capped(monkeypatch):
    seen = {}
    monkeypatch.setattr(search, "analyze",
                        lambda board, depth, top_n, **kw: seen.update(depth=depth, top_n=top_n) or {})
    server._analyse(server.PositionRequest(fen=chess.STARTING_FEN, depth=50, top_n=10_000))
    assert seen == {"depth": server._MAX_DEPTH, "top_n": server._MAX_TOP_N}
    server._analyse(server.PositionRequest(fen=chess.STARTING_FEN, depth=-3, top_n=0))
    assert seen == {"depth": 1, "top_n": 1}


def test_stockfish_is_served_as_wasm():
    """Browsers will not stream-compile it under any other type."""
    assert server.mimetypes.guess_type("stockfish-19-lite-single.wasm")[0] == "application/wasm"


def test_the_ui_depths_pass_through_unchanged(monkeypatch):
    seen = []
    monkeypatch.setattr(search, "analyze", lambda board, depth, top_n, **kw: seen.append(depth) or {})
    for depth in (2, 3, 4):
        server._analyse(server.PositionRequest(fen=chess.STARTING_FEN, depth=depth))
    assert seen == [2, 3, 4]


def test_a_bad_fen_is_a_400_not_a_crash():
    from fastapi.testclient import TestClient

    r = TestClient(server.app).post("/analyze", json={"fen": "not a position"})
    assert r.status_code == 400 and r.json() == {"detail": "invalid FEN"}


def test_analysis_reports_centipawns_and_mate_distance():
    # Back-rank mate: Ra8# is mate in 1 and is reported as such.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    out = search.analyze(board, depth=3, top_n=3)
    assert out["mate"] == 1 and out["suggestions"][0]["san"] == "Ra8#"
    assert out["suggestions"][0]["mate"] == 1
    # The other moves are ordinary scores: a centipawn number and no mate.
    assert out["suggestions"][1]["mate"] is None
    assert isinstance(out["suggestions"][1]["cp"], int)


def test_mate_in_reads_the_score_encoding():
    assert search.mate_in(search._MATE - 1) == 1      # mates at once
    assert search.mate_in(search._MATE - 3) == 2      # mates on its second move
    assert search.mate_in(-(search._MATE - 2)) == -1  # is mated after one reply
    assert search.mate_in(350.0) is None


def test_moves_restricts_the_root_search():
    from fastapi.testclient import TestClient
    client = TestClient(server.app)
    r = client.post("/analyze", json={"fen": chess.STARTING_FEN, "depth": 2, "top_n": 256, "moves": ["e2e4", "a2a3"]})
    assert r.status_code == 200
    assert sorted(s["uci"] for s in r.json()["suggestions"]) == ["a2a3", "e2e4"]
    # Illegal, malformed or too many moves are a 400, not a crash.
    assert client.post("/analyze", json={"fen": chess.STARTING_FEN, "moves": ["e2e5"]}).status_code == 400
    assert client.post("/analyze", json={"fen": chess.STARTING_FEN, "moves": ["zz"]}).status_code == 400
    assert client.post("/analyze", json={"fen": chess.STARTING_FEN, "moves": []}).status_code == 400
    assert client.post("/analyze", json={"fen": chess.STARTING_FEN, "moves": ["e2e4"] * 9}).status_code == 400


def test_impossible_positions_are_refused_before_searching(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(search, "analyze", lambda *a, **k: 1 / 0)
    client = TestClient(server.app)
    for fen in ("8/8/8/8/8/8/8/8 w - - 0 1",                                  # no kings
                "k7/8/8/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/8/K7 w - - 0 1"):          # 25 white pieces
        assert client.post("/analyze", json={"fen": fen, "depth": 4}).status_code == 400


def test_a_position_built_to_be_slow_still_gets_a_move_in_time(monkeypatch):
    monkeypatch.setattr(server, "_MAX_SECONDS", 1.0)
    fen = "k7/3q2q1/1Q3Q2/4Q3/2q2q2/Q2Q4/5q2/K2Q3q w - - 0 1"
    start = time.monotonic()
    out = server._analyse(server.PositionRequest(fen=fen, depth=4))
    assert time.monotonic() - start < 5
    assert chess.Move.from_uci(out["move"]["uci"]) in chess.Board(fen).legal_moves


def test_vercel_allows_longer_than_the_search_limit():
    # Otherwise Vercel ends the request before the shallower fallback can answer.
    config = json.loads((Path(server.__file__).parents[1] / "vercel.json").read_text(encoding="utf-8"))
    assert config["functions"]["api/index.py"]["maxDuration"] >= server._MAX_SECONDS * 2


def test_a_search_that_finishes_in_time_is_unchanged():
    fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    assert (search.analyze(chess.Board(fen), depth=3, seconds=60)
            == search.analyze(chess.Board(fen), depth=3))


def test_the_page_never_takes_its_api_address_from_the_url():
    page = (Path(server.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "get('api')" not in page and "${s.san}" not in page and "${best.san}" not in page
