"""Lean vector producers can run before any waveform implementation is installed."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


_GUARD = """
import sys

class RejectWaveformImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"sympy", "diffgw_reference", "jaxwave", "torchwave"}:
            raise AssertionError(f"Lean vector generation imported {fullname}")

sys.meta_path.insert(0, RejectWaveformImports())
"""


def run_without_candidates(entry_point):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-S", "-c", _GUARD + entry_point],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        check=True,
    )


def test_all_vector_producers_import_without_candidates():
    run_without_candidates(
        "from importlib import import_module\n"
        "from scripts.check_lean_test_vectors import GENERATORS\n"
        "for name in GENERATORS:\n    import_module(f'scripts.{name}')"
    )


@pytest.mark.usefixtures("lean_toolchain")
def test_all_vectors_regenerate_without_candidates():
    run_without_candidates("from scripts.check_lean_test_vectors import main\nmain()")
