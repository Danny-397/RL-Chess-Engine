"""Runs the Game Review tests (grading, and the bundled Stockfish) under Node."""

import os
import shutil
import subprocess

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.parametrize("script", ["review_core.test.js", "sf.test.js"])
def test_review_scripts(script):
    out = subprocess.run(["node", os.path.join(_HERE, script)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr or out.stdout
