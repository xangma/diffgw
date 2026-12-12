"""Build the optional mathlib derivative proofs and audit their axioms."""

import os
from pathlib import Path
import subprocess

from scripts.check_waveform_authority import installed_lean_toolchain


PROJECT = Path(__file__).resolve().parents[1] / "formal/verification"


def mathlib_imports(lake, env):
    """Find direct mathlib imports before any local proof has an .olean."""
    mathlib = (PROJECT / ".lake/packages/mathlib").resolve()
    modules = set()
    for proof in sorted(PROJECT.glob("*.lean")):
        deps = subprocess.check_output(
            [*lake, "env", "lean", "--src-deps", proof.name], cwd=PROJECT, env=env, text=True,
        )
        for line in deps.splitlines():
            source = (PROJECT / line).resolve()
            if source.is_relative_to(mathlib):
                modules.add(".".join(source.relative_to(mathlib).with_suffix("").parts))
    return sorted(modules)


def main():
    lake = ["elan", "run", installed_lean_toolchain(), "lake"]
    env = dict(os.environ, MATHLIB_NO_CACHE_ON_UPDATE="1")
    # The cache tool resolves the transitive upstream closure in one request.
    modules = mathlib_imports(lake, env)
    if modules:
        subprocess.run([*lake, "exe", "cache", "get", *modules], cwd=PROJECT, env=env, check=True)
    subprocess.run([*lake, "build", "+AuditDerivativeProof"], cwd=PROJECT, env=env, check=True)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
