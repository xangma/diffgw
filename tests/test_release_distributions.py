"""Inspect actual release artifacts, including a wheel rebuilt from the sdist."""

import ast
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).parents[1]
PROTOTYPE_SYMBOLS = {
    "SEOBNR_ODE", "SEOBNRv4Published", "SEOBNRv4PublishedNonspinning",
    "reconstruct_seobnrv4_22", "reconstruct_seobnrv4_22_adaptive",
    "conditioned_seobnrv4_fd", "generate_eob_training_grid",
    "train_and_export_surrogate", "TEOBResumS", "SpinPrecessionODE",
    "conditioned_teob_fd",
    "EOBHamiltonian", "EOBRadiationReaction",
    "load_xhm_amplitude_coefficients", "load_xpnr_angle_coefficients",
}


def _inspect_member(name, content):
    parts = Path(name).parts
    assert "dev" not in parts, name
    assert ".lake" not in parts, name
    assert "seobnr_surrogate" not in name, name
    assert not {"scripts", "refit"}.issubset(parts), name
    assert not {"diffgw_core", "data"}.issubset(parts), name
    # Tests and documentation can record retired model names. Shipped Python
    # implementations must not contain the actual prototype entry points.
    if name.endswith(".py") and {"torchwave", "jaxwave", "diffgw_core"}.intersection(parts):
        definitions = {
            node.name for node in ast.walk(ast.parse(content, filename=name))
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert not definitions.intersection(PROTOTYPE_SYMBOLS), name


def test_derivative_proof_cache_includes_imports_from_each_source(tmp_path, monkeypatch):
    from scripts import check_derivative_proof as checker

    mathlib = tmp_path / ".lake/packages/mathlib"
    shared = mathlib / "Mathlib/Tactic/Ring.lean"
    extra = mathlib / "Mathlib/Analysis/SpecialFunctions/Trigonometric/Deriv.lean"
    sources = {
        "AuditDerivativeProof.lean": [tmp_path / "WaveformDerivativeProof.lean"],
        "WaveformDerivativeProof.lean": [shared],
        "AdditionalProof.lean": [extra, shared],
    }
    for name in sources:
        (tmp_path / name).touch()

    lake_calls = []

    def source_deps(args, *, cwd, env, text):
        assert cwd == tmp_path
        if args == ["lake", "env"]:
            lake_calls.append(args)
            return "LEAN_SRC_PATH=/some/path=with_equals\n"
        assert args[:-1] == ["lean", "--src-deps"]
        assert env["LEAN_SRC_PATH"] == "/some/path=with_equals"
        return "\n".join(map(str, sources[args[-1]]))

    monkeypatch.setattr(checker, "PROJECT", tmp_path)
    monkeypatch.setattr(checker.subprocess, "check_output", source_deps)
    assert checker.mathlib_imports(["lake"], {}) == [
        "Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv", "Mathlib.Tactic.Ring",
    ]
    assert len(lake_calls) == 1


def test_release_archives_exclude_unvalidated_models(tmp_path):
    # build is a required dev dependency: this gate must fail rather than skip
    # when the release validation environment is incomplete.
    output = tmp_path / "dist"
    env = {**os.environ, "PATH": "", "ELAN_HOME": str(tmp_path / "elan")}
    result = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(output), str(ROOT)],
        text=True, capture_output=True, env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list(output.glob("*.whl"))
    sdists = list(output.glob("*.tar.gz"))
    assert len(wheels) == len(sdists) == 1
    # Load the wheel itself with only Python's standard library on the path.
    smoke = """
import sys
sys.path.insert(0, sys.argv[1])
from importlib.metadata import version
from diffgw import __version__
from diffgw.waveforms import list_waveforms
from diffgw_reference.lean_expressions import authority
assert version("diffgw") == __version__
ids = {c.id for model in list_waveforms() for c in model.components}
assert ids == authority()["components"].keys() and authority()["expressions"]
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", smoke, str(wheels[0])],
                   cwd=tmp_path, env=env, check=True)
    # Evaluate a derivative from the wheel in isolation with the optional
    # mpmath dependency and the checked-in Lean tables.
    gradient_smoke = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["sympy"] = None
from diffgw_reference.taylor_gradients import waveform
from mpmath import almosteq
values, jac = waveform(dict(M_sec="0.0003", D_sec=100, eta="0.24", f=45), axes=("D_sec",))
assert values["h_plus"] and almosteq(jac["h_plus"]["D_sec"], -values["h_plus"]/100)
"""
    subprocess.run([sys.executable, "-I", "-c", gradient_smoke, str(wheels[0])],
                   cwd=tmp_path, env=env, check=True)
    index_path = "diffgw_core/waveform_definitions/lean_evidence.json"
    source_index = (ROOT / "src" / index_path).read_bytes()
    authority_path = "diffgw_core/waveform_definitions/lean_authority.json"
    source_authority = (ROOT / "src" / authority_path).read_bytes()
    gradient_path = "diffgw_reference/taylor_gradient_equations.json"
    with zipfile.ZipFile(wheels[0]) as wheel:
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            [member] = [path for path in wheel.namelist() if path.endswith(".dist-info/licenses/" + name)]
            assert wheel.read(member) == (ROOT / name).read_bytes()
        assert wheel.read(authority_path) == source_authority
        assert wheel.read(index_path) == source_index
        assert wheel.read(gradient_path) == (ROOT / "src" / gradient_path).read_bytes()
        for name in wheel.namelist():
            _inspect_member(name, wheel.read(name))
        assert "torchwave/approximants/rom/official_wrapper.py" in wheel.namelist()
        assert "jaxwave/approximants/rom/official_wrapper.py" in wheel.namelist()
    with tarfile.open(sdists[0]) as sdist:
        [index_member] = [m for m in sdist.getmembers() if m.name.endswith("/src/" + index_path)]
        assert sdist.extractfile(index_member).read() == source_index
        prefix = Path(index_member.name).parts[0]
        assert sdist.extractfile(f"{prefix}/src/{authority_path}").read() == source_authority
        required_sources = [
            ROOT / "LICENSE", ROOT / "THIRD_PARTY_NOTICES.md",
            ROOT / "scripts/check_installed_backend.py",
            ROOT / "examples/01_quickstart_and_parity.py", ROOT / "examples/02_fisher_analysis.py",
            ROOT / "examples/03_parameter_estimation_nuts.py", ROOT / "examples/04_public_parameter_estimation.py",
            ROOT / "src" / gradient_path,
            ROOT / "formal/lakefile.toml", ROOT / "scripts/check_waveform_authority.py",
            *sorted((ROOT / "formal").glob("*.lean")), ROOT / "formal/lean-toolchain",
            *sorted((ROOT / "formal/verification").glob("*.lean")),
            ROOT / "formal/verification/lakefile.toml", ROOT / "formal/verification/lake-manifest.json",
            ROOT / "formal/verification/lean-toolchain", ROOT / "scripts/check_derivative_proof.py",
            ROOT / "scripts/check_waveform_lean.py", ROOT / "scripts/check_taylorf2_lean.py",
            *sorted((ROOT / "scripts").glob("lean_*.py")),
            ROOT / "scripts/check_lean_test_vectors.py", ROOT / "scripts/phenom_test_vectors.py",
            ROOT / "scripts/verify_xas_author_fits.py", *sorted((ROOT / "scripts").glob("phenomxas_*.py")),
            ROOT / "tests/data/lean_taylor_carriers.json",
            *sorted((ROOT / "tests/data/lean_phenom").glob("*.json")),
            *sorted((ROOT / "tests/data/lean_phenom").glob("*.lean")),
        ]
        for source in required_sources:
            member = (Path(prefix) / source.relative_to(ROOT)).as_posix()
            assert sdist.extractfile(member).read() == source.read_bytes()
        for member in sdist.getmembers():
            if member.isfile():
                _inspect_member(member.name, sdist.extractfile(member).read())
