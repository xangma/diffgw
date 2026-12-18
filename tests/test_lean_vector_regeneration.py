"""Lean vector producers can run before any waveform implementation is installed."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import phenom_test_vectors as vectors


_GUARD = """
from importlib.machinery import ModuleSpec
import sys

class RejectWaveformImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "diffgw_core":
            # The package initializer re-exports fits and conversions. Load
            # just the approved data modules from this checkout instead.
            spec = ModuleSpec(fullname, loader=None, is_package=True)
            spec.submodule_search_locations.append("src/diffgw_core")
            return spec
        if fullname in {"diffgw_core.constants", "diffgw_core.kerr_qnm_220_data",
                        "diffgw_core.qnm_data", "diffgw_core.hm_qnm_n61_data"}:
            return
        if fullname.partition(".")[0] in {"sympy", "diffgw", "diffgw_core", "diffgw_reference",
                                          "jaxwave", "torchwave", "jax", "torch"}:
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


def test_generator_guard_rejects_shared_fit_implementations():
    run_without_candidates("""
try:
    import diffgw_core.fits
except AssertionError as error:
    assert "diffgw_core.fits" in str(error)
else:
    raise AssertionError("the shared fit implementation was available to the generators")
""")


@pytest.mark.parametrize("record", ["ID alpha", "ROW alpha 1/2", "PD alpha 4607182418800017408"])
def test_duplicate_lean_results_are_rejected(record):
    from scripts.lean_phenomd_authority import _parse_expectations

    with pytest.raises(ValueError, match="duplicate.*alpha"):
        _parse_expectations(f"{record}\n{record}\n")


def test_archived_vectors_cannot_hide_a_duplicate_key(monkeypatch, tmp_path):
    monkeypatch.setattr(vectors, "DIRECTORY", tmp_path)
    (tmp_path / "case.json").write_text('{"mode": {"phase": 1, "phase": 2}}')
    with pytest.raises(ValueError, match="duplicate.*phase"):
        vectors.read("case")


@pytest.mark.parametrize("word", [0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000])
def test_lean_float_reader_rejects_nonfinite_values(word):
    with pytest.raises(ValueError, match="non-finite"):
        vectors.binary64(word)


@pytest.mark.usefixtures("lean_toolchain")
def test_all_vectors_regenerate_without_candidates():
    run_without_candidates("from scripts.check_lean_test_vectors import main\nmain()")
