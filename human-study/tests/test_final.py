import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from features import features
from final import refuse

PLAN = "**Status: LOCKED, 2027** <!-- PREDICTION START -->{}<!-- PREDICTION END -->"
WORDS = "I think players will drift a little because losing gets in their head"


def test_final_test_is_guarded(tmp_path):
    r = str(tmp_path / "results.txt")
    assert "prediction" in refuse(PLAN.format("\n"), r)
    assert "Lock" in refuse(PLAN.format(WORDS).replace("LOCKED", "draft"), r)
    assert refuse(PLAN.format(WORDS), r) is None
    open(r, "w").close()
    assert "already" in refuse(PLAN.format(WORDS), r)


def test_features_see_a_recapture_and_a_check():
    # Black has just taken on e5; the f3 knight can take back
    fen = "rnbqkbnr/pppp1ppp/8/4p3/8/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3"
    assert features(fen, "e5")[0] and not features(fen, "")[0]
    check = "rnb1kbnr/pppp1ppp/8/4p3/4PP1q/8/PPPP2PP/RNBQKBNR w KQkq - 1 3"
    assert features(check, "")[2]
