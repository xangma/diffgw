"""Run the CPU reference qualification from the checkout with both frontends installed."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys

from tests.conftest import math_reference_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-lean", action="store_true",
                        help="also rebuild the Lean definitions and run the formal verification suite")
    with_lean = parser.parse_args().with_lean
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    # An editable install can point to a different worktree than this command.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root / "src"), env.get("PYTHONPATH"))))
    modules = (
        "artifacts", "aligned_spin_artifacts", "tidal_artifacts", "spin_quadrupole_artifacts",
        "traceability", "aligned_spin_traceability", "tidal_traceability",
    )
    files = math_reference_files(root, with_lean=with_lean)
    print({name: version(name) for name in ("numpy", "scipy", "sympy", "mpmath", "torch", "jax", "jaxlib")},
          flush=True)
    commands = []
    pytest_args = ["-m", "pytest", *files, "--require-math-reference", "--reference-device=cpu", "-ra"]
    if with_lean:
        commands.extend((["-S", "scripts/check_waveform_authority.py"],
                         ["-S", "-m", "scripts.check_derivative_proof"],
                         ["-S", "-m", "scripts.check_lean_test_vectors"],
                         ["-m", "scripts.check_waveform_lean"]))
        pytest_args.append("--with-lean")
    commands += [
        *(["-m", f"diffgw_reference.{module}", "--check"] for module in modules),
        ["scripts/generate_waveform_library_table.py", "--check"],
        ["scripts/generate_waveform_coverage.py", "--check"],
        ["examples/01_quickstart_and_parity.py"],
        pytest_args,
    ]
    for args in commands:
        result = subprocess.run([sys.executable, *args], cwd=root, env=env)
        if result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
