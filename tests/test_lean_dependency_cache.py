"""A cache can supply dependencies, never the result of this checkout's audit."""

import sys
from unittest.mock import Mock, call

import pytest

from scripts import check_derivative_proof as checker


@pytest.mark.parametrize("change", ["../lean-toolchain", "../lakefile.toml", "lakefile.toml",
                                    "lake-manifest.json", "existing", None])
def test_image_packages_require_matching_pins(tmp_path, monkeypatch, change):
    source = tmp_path / "source/verification"
    image = tmp_path / "seed/verification"
    for root in (source, image):
        root.mkdir(parents=True)
        for name in ("../lean-toolchain", "../lakefile.toml", "lakefile.toml", "lake-manifest.json"):
            (root / name).write_text("pinned")
    (image / ".lake/packages").mkdir(parents=True)
    packages = source / ".lake/packages"
    if change == "existing":
        packages.mkdir(parents=True)
    elif change:
        (source / change).write_text("new")
    monkeypatch.setattr(checker, "PROJECT", source)
    checker.use_image_packages(image)
    assert packages.is_symlink() == (change is None)
    assert packages.exists() == (change in (None, "existing"))
    assert not (source / ".lake/build").exists()


@pytest.mark.parametrize("warm", [False, True])
def test_audit_always_runs_for_current_sources(tmp_path, monkeypatch, warm):
    library = tmp_path / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib"
    library.mkdir(parents=True)
    (library / "One.olean").touch()
    if warm:
        (library / "Two.olean").touch()
    monkeypatch.setattr(sys, "argv", ["check_derivative_proof"])
    monkeypatch.setattr(checker, "PROJECT", tmp_path)
    monkeypatch.delenv("DIFFGW_LEAN_SEED", raising=False)
    monkeypatch.setattr(checker, "installed_lean_toolchain", lambda: "pinned")
    modules = ["Mathlib.One", "Mathlib.Two"]
    monkeypatch.setattr(checker, "mathlib_imports", lambda *args: modules)
    execute = Mock()
    monkeypatch.setattr(checker.subprocess, "run", execute)
    checker.main()
    lake = ["elan", "run", "pinned", "lake"]
    kwargs = dict(cwd=tmp_path, env=dict(checker.os.environ, MATHLIB_NO_CACHE_ON_UPDATE="1"), check=True)
    expected = [] if warm else [call([*lake, "exe", "cache", "get", *modules], **kwargs)]
    assert execute.call_args_list == [*expected, call([*lake, "build", "+AuditDerivativeProof"], **kwargs)]
