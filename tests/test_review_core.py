"""Runs the Game Review grading tests (tests/review_core.test.js) under Node."""

import os
import shutil
import subprocess

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_review_grading_core():
    out = subprocess.run(["node", os.path.join(_HERE, "review_core.test.js")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr or out.stdout
