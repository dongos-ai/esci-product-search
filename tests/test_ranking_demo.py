"""The offline example should work from another directory without any installed packages."""

import subprocess
import sys
from pathlib import Path


def test_ranking_demo_uses_the_public_results_without_dependencies(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "ranking_demo.py"
    result = subprocess.run(
        [sys.executable, "-IS", str(script)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()
    assert [line.split()[-1] for line in lines[1:4]] == ["100%", "50%", "0%"]
    assert "8,956 held-out queries" in result.stdout
    assert "25.09% -> 20.55%" in result.stdout
    assert "0.83653 -> 0.86666" in result.stdout
