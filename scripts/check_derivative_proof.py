"""Build the optional mathlib derivative theorem and audit its axioms."""

import os
from pathlib import Path
import subprocess

from scripts.check_waveform_authority import installed_lean_toolchain


PROJECT = Path(__file__).resolve().parents[1] / "formal/verification"


def main():
    lake = ["elan", "run", installed_lean_toolchain(), "lake"]
    env = dict(os.environ, MATHLIB_NO_CACHE_ON_UPDATE="1")
    # Ask Lean for the direct source imports before their .oleans exist.
    # Mathlib's cache tool resolves their transitive upstream dependencies.
    deps = subprocess.check_output(
        [*lake, "env", "lean", "--src-deps", "WaveformDerivativeProof.lean"],
        cwd=PROJECT, env=env, text=True,
    )
    mathlib = (PROJECT / ".lake/packages/mathlib").resolve()
    modules = []
    for line in deps.splitlines():
        source = (PROJECT / line).resolve()
        if source.is_relative_to(mathlib):
            modules.append(".".join(source.relative_to(mathlib).with_suffix("").parts))
    if modules:
        subprocess.run([*lake, "exe", "cache", "get", *modules], cwd=PROJECT, env=env, check=True)
    subprocess.run([*lake, "build", "+AuditDerivativeProof"], cwd=PROJECT, env=env, check=True)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
