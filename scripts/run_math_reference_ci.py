"""Run CPU reference checks with both frontends. Only PRs may request a subset."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.conftest import math_reference_files


ROOT = Path(__file__).resolve().parents[1]


def commands(plan):
    full, lean = plan["full"], plan["lean"]
    inventory = math_reference_files(ROOT, with_lean=lean)
    files = inventory if full else plan["files"]
    if not set(files) <= set(inventory) or (not files and not plan["proof"]):
        raise ValueError("Expected complete reference files or a derivative proof check")
    if full and lean:
        yield ["-S", "scripts/check_waveform_authority.py"]
    if plan["proof"]:
        yield ["-S", "-m", "scripts.check_derivative_proof"]
    if full and lean:
        yield ["-S", "-m", "scripts.check_lean_test_vectors"]
        yield ["-m", "scripts.check_waveform_lean"]
    if full or plan["docs"]:
        for module in (
            "artifacts", "aligned_spin_artifacts", "tidal_artifacts", "spin_quadrupole_artifacts",
            "traceability", "aligned_spin_traceability", "tidal_traceability",
        ):
            yield ["-m", f"diffgw_reference.{module}", "--check"]
    if full:
        yield ["scripts/generate_waveform_library_table.py", "--check"]
        yield ["scripts/generate_waveform_coverage.py", "--check"]
        yield ["examples/01_quickstart_and_parity.py"]
    elif plan["package"]:
        yield ["-m", "pytest", "tests/test_release_distributions.py", "-ra"]
    if files:
        gate = "--require-math-reference" if full else "--require-selected-reference"
        yield ["-m", "pytest", *files, gate, "--reference-device=cpu", "-ra",
               *(["--with-lean"] if lean else [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-lean", action="store_true",
                      help="also rebuild the Lean definitions and run the formal verification suite")
    mode.add_argument("--pr-plan", type=json.loads, help="targeted checks from scripts.ci_scope (CI only)")
    args = parser.parse_args()
    plan = args.pr_plan or dict(full=True, lean=args.with_lean, proof=args.with_lean)
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    # An editable install can point to a different worktree than this command.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    print({name: version(name) for name in ("numpy", "scipy", "sympy", "mpmath", "torch", "jax", "jaxlib")},
          flush=True)
    for command in commands(plan):
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env)
        if result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
