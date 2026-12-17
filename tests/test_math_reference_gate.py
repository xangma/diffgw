"""Exercise the required CI mode, including ways a suite can pass without running.

These subprocess checks use the real conftest, rather than duplicating its gate
logic. Optional local installations can skip this module; required CI cannot.
"""

from fnmatch import fnmatchcase
from pathlib import Path

import pytest

for dependency in ("sympy", "mpmath", "torch", "jax"):
    pytest.importorskip(dependency)

pytest_plugins = ["pytester"]
CONFTEST = Path(__file__).with_name("conftest.py").read_text()
MANIFEST = Path(__file__).with_name("math_reference_files.txt").read_text()


def prepare(pytester, body, extra_conftest="", extra_filename=None):
    pytester.makeconftest(CONFTEST + "\n" + extra_conftest)
    directory = pytester.path / "tests"
    directory.mkdir()
    probe = "test_probe_math_reference.py"
    (directory / probe).write_text(body)
    names = [f"tests/{name}" for name in (probe, extra_filename) if name]
    patterns = [p for p in MANIFEST.split() if p == "[lean]" or any(fnmatchcase(name, p) for name in names)]
    (directory / "math_reference_files.txt").write_text("\n".join(patterns) + "\n")


@pytest.mark.parametrize("body,args,summary", [
    ("def test_probe(): pass", (), "1/1 passed; 0 skipped/xfail; 0 deselected"),
    ("import pytest\ndef test_probe(): pytest.skip('missing evidence')", (),
     "0/1 passed; 1 skipped/xfail; 0 deselected"),
    ("import pytest\n@pytest.mark.xfail\ndef test_probe(): assert False", (),
     "0/1 passed; 1 skipped/xfail; 0 deselected"),
    ("import pytest\n@pytest.mark.xfail\ndef test_probe(): pass", (),
     "0/1 passed; 1 skipped/xfail; 0 deselected"),
    ("def test_probe(): pass", ("--collect-only",),
     "0/1 passed; 0 skipped/xfail; 0 deselected"),
    ("def test_probe(): pass\ndef test_other(): pass", ("-k", "not test_other"),
     "1/1 passed; 0 skipped/xfail; 1 deselected"),
])
def test_gate_requires_executed_checks(pytester, body, args, summary):
    prepare(pytester, body)
    result = pytester.runpytest_subprocess("--require-math-reference", *args, "-q")
    assert summary in result.stdout.str()
    assert (result.ret == 0) == (summary == "1/1 passed; 0 skipped/xfail; 0 deselected")


def test_gate_rejects_missing_reference_module(pytester):
    prepare(pytester, "def test_probe(): pass")
    (pytester.path / "tests" / "test_other_math_reference.py").write_text("def test_other(): pass")
    result = pytester.runpytest_subprocess(
        "tests/test_probe_math_reference.py", "--require-math-reference", "-q"
    )
    assert result.ret != 0
    assert "Required math reference modules were not collected" in result.stderr.str()


def test_selected_gate_checks_complete_files_only(pytester):
    prepare(pytester, "def test_probe(): pass")
    (pytester.path / "tests" / "test_other_math_reference.py").write_text("def test_other(): pass")
    path = "tests/test_probe_math_reference.py"
    flag = "--require-selected-reference"
    result = pytester.runpytest_subprocess(path, flag, "-q")
    assert result.ret == 0
    assert "selected PR reference: 1/1 passed" in result.stdout.str()
    for args in ((path, "--require-math-reference"), (path + "::test_probe",), ("tests",)):
        rejected = pytester.runpytest_subprocess(*args, flag, "-q")
        assert rejected.ret == pytest.ExitCode.USAGE_ERROR


@pytest.mark.parametrize("body,args", [
    ("import pytest\ndef test_probe(): pytest.skip('missing evidence')", ()),
    ("import pytest\n@pytest.mark.xfail\ndef test_probe(): assert False", ()),
    ("def test_probe(): pass\ndef test_other(): pass", ("-k", "not test_other")),
    ("def test_probe(): pass", ("--collect-only",)),
    ("", ()),
])
def test_selected_gate_rejects_incomplete_checks(pytester, body, args):
    prepare(pytester, body)
    result = pytester.runpytest_subprocess(
        "tests/test_probe_math_reference.py", "--require-selected-reference", *args, "-q"
    )
    assert result.ret != 0


def test_gate_requires_formal_modules_only_with_lean(pytester):
    filename = "test_lean_probe.py"
    prepare(pytester, "def test_probe(): pass", extra_filename=filename)
    (pytester.path / "tests" / filename).write_text("def test_formal(): pass")
    args = ("tests/test_probe_math_reference.py", "--require-math-reference", "-q")
    numerical = pytester.runpytest_subprocess(*args)
    numerical.assert_outcomes(passed=1)
    assert numerical.ret == 0
    both = pytester.runpytest_subprocess(*args, "--with-lean")
    assert both.ret != 0
    assert filename in both.stderr.str()


def test_formal_fixture_waits_for_explicit_opt_in(pytester):
    prepare(pytester, "def test_probe(lean_toolchain): assert False")
    result = pytester.runpytest_subprocess("-q", "-rs")
    result.assert_outcomes(skipped=1)
    assert "opt in to formal verification with --with-lean" in result.stdout.str()


def test_formal_gate_rejects_empty_lean_inventory(pytester):
    prepare(pytester, "def test_probe(): pass")
    result = pytester.runpytest_subprocess("--require-math-reference", "--with-lean", "-q")
    assert result.ret != 0
    assert "Empty Lean test inventory" in result.stderr.str()


@pytest.mark.parametrize("filename", (
    "test_nsbh_probe_reference.py",
    "test_emri_newtonian_quadrupole_reference.py",
    "test_xp_msa_remnant_boundary_policy.py",
    "test_waveform_definitions.py",
    "test_xphm_rotation_reference.py",
    "test_xphm_nnlo_clean_room.py",
    "test_spintaylor_reference_angle.py",
))
def test_gate_requires_named_reference_module(pytester, filename):
    prepare(pytester, "def test_probe(): pass", extra_filename=filename)
    (pytester.path / "tests" / filename).write_text(
        "import pytest\ndef test_reference(): pytest.skip('missing evidence')"
    )
    result = pytester.runpytest_subprocess("--require-math-reference", "-q")
    assert result.ret != 0
    assert "1/2 passed; 1 skipped/xfail; 0 deselected" in result.stdout.str()


@pytest.mark.parametrize("filename", (
    "test_emri_newtonian_quadrupole_reference.py",
    "test_xp_msa_remnant_boundary_policy.py",
))
def test_gate_rejects_omitted_named_reference_module(pytester, filename):
    prepare(pytester, "def test_probe(): pass", extra_filename=filename)
    (pytester.path / "tests" / filename).write_text("def test_reference(): pass")
    result = pytester.runpytest_subprocess(
        "tests/test_probe_math_reference.py", "--require-math-reference", "-q"
    )
    assert result.ret != 0
    assert filename in result.stderr.str()
    assert "Required math reference modules were not collected" in result.stderr.str()


def test_gate_rejects_missing_dependency(pytester):
    prepare(pytester, "def test_probe(): pass", """
original_import = importlib.import_module
def missing_sympy(name, *args, **kwargs):
    if name == 'sympy':
        raise ImportError('simulated absent dependency')
    return original_import(name, *args, **kwargs)
importlib.import_module = missing_sympy
""")
    result = pytester.runpytest_subprocess("--require-math-reference", "-q")
    assert result.ret != 0
    assert "Required math reference dependency 'sympy' could not load" in result.stderr.str()
