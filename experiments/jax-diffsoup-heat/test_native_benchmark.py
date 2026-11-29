"""Check what the repeated-evaluation timer charges to a parameter fit."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import eqiora


def test_default_benchmark_reuses_one_program_at_a_nondefault_point(monkeypatch, capsys):
    script = Path(__file__).with_name("models") / "benchmark.py"
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.setattr(sys, "argv", [str(script), "A", "--cells", "16", "--steps", "16",
                                      "--workers", "1", "--repeats", "2"])
    with patch.object(eqiora.diff, "compile", wraps=eqiora.diff.compile) as compile_program:
        runpy.run_path(str(script), run_name="__main__")

    compile_program.assert_called_once()
    report = json.loads(capsys.readouterr().out)
    assert report["program_defaults"] != report["parameters"]
    assert report["max_temperature_change_from_cached_default_K"] > 0
    assert report["within_error_limits"]
    assert len(report["warm_s"]) == 2
