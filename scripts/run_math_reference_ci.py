"""Run the CPU reference checks together or in independent CI jobs."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.conftest import math_reference_files


ROOT = Path(__file__).resolve().parents[1]


# Approximate seconds from GitHub Actions run 50176602614. The two long
# HM files (446 and 301 seconds) are apportioned across their new modules
# until individual timings are available. Only the manifest controls coverage.
WEIGHTS = {
    "test_lean_phenomhm_carrier.py": 295,
    "test_taylorf2_family_lean.py": 266,
    "test_phenomhm_boundaries_math_reference.py": 151,
    "test_lean_xas_hm_authority.py": 136,
    "test_xp_msa_remnant_boundary_policy.py": 134,
    "test_lean_vector_regeneration.py": 123,
    "test_imrphenomhm_waveform_spa_math_reference.py": 121,
    "test_xp_phi0_frame_map_math_reference.py": 116,
    "test_imrphenomhm_waveform_math_reference.py": 97,
    "test_imrphenomhm_waveform_orbital_math_reference.py": 83,
    "test_math_reference_gate.py": 67,
    "test_imrphenomd_waveform_math_reference.py": 65,
    "test_phenomt_inspiral_time_adapter_math_reference.py": 34,
    "test_imrphenomxas_waveform_math_reference.py": 32,
    "test_taylorf2_tidal_math_reference.py": 30,
    "test_imrphenomhm_projection_math_reference.py": 30,
    "test_lean_phenomd_authority.py": 30,
    "test_taylorf2_aligned_spin_math_reference.py": 28,
    "test_phenomt_ringdown_amplitude_math_reference.py": 28,
    "test_imrphenomhm_amplitude_ratio_math_reference.py": 26,
}
CPU_PARTS = tuple(f"cpu-{n}" for n in range(1, 7))
REGEN = "tests/test_lean_vector_regeneration.py"


def parts(plan):
    """Keep small PRs on one worker. Split full runs and large vector replays."""
    if not plan["full"] and len(plan["files"]) < 12:
        return ["all"]
    jobs = ["proofs"] if plan["proof"] else []
    if plan["full"] or plan["docs"] or plan["package"]:
        jobs.append("preflight")
    return [*jobs, *CPU_PARTS]


def partition(files):
    """Assign each complete module to the least loaded worker, deterministically."""
    groups = {name: [] for name in CPU_PARTS}
    loads = dict.fromkeys(CPU_PARTS, 0)

    def weight(path):
        return WEIGHTS.get(Path(path).name, 6)

    for path in sorted(files, key=lambda f: (-weight(f), f)):
        name = min(loads, key=loads.get)
        groups[name].append(path)
        loads[name] += weight(path)
    return groups


def commands(plan, part="all"):
    if part != "all" and part not in parts(plan):
        raise ValueError(f"Unexpected job {part!r} for this plan")
    preflight = part in ("all", "preflight")
    full, lean = plan["full"], plan["lean"]
    inventory = math_reference_files(ROOT, with_lean=lean)
    files = inventory if full else plan["files"]
    if not set(files) <= set(inventory) or (not files and not plan["proof"]):
        raise ValueError("Expected complete reference files or a derivative proof check")
    # The required regeneration test runs check_lean_test_vectors under -S
    # with an extra import guard. Don't rebuild every vector a second time.
    if full and lean and REGEN not in files:
        raise ValueError(f"Missing required Lean regeneration test: {REGEN}")
    if preflight and full and lean:
        yield ["-S", "scripts/check_waveform_authority.py"]
        yield ["-m", "scripts.check_waveform_lean"]
    if plan["proof"] and part in ("all", "proofs"):
        yield ["-S", "-m", "scripts.check_derivative_proof"]
    if preflight and (full or plan["docs"]):
        for module in (
            "artifacts", "aligned_spin_artifacts", "tidal_artifacts", "spin_quadrupole_artifacts",
            "traceability", "aligned_spin_traceability", "tidal_traceability",
        ):
            yield ["-m", f"diffgw_reference.{module}", "--check"]
    if preflight and full:
        yield ["scripts/generate_waveform_library_table.py", "--check"]
        yield ["scripts/generate_waveform_coverage.py", "--check"]
        yield ["examples/01_quickstart_and_parity.py"]
    elif preflight and plan["package"]:
        yield ["-m", "pytest", "tests/test_release_distributions.py", "-ra"]
    if part in ("proofs", "preflight"):
        return
    if part in CPU_PARTS:
        files = partition(files)[part]
        if not files:
            raise ValueError(f"Empty reference shard {part}")
    if files:
        gate = "--require-math-reference" if full and part == "all" else "--require-selected-reference"
        yield ["-m", "pytest", *files, gate, "--reference-device=cpu", "-ra",
               *(["--durations=10"] if part in CPU_PARTS else []),
               *(["--with-lean"] if lean else [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-lean", action="store_true",
                      help="also rebuild the Lean definitions and run the formal verification suite")
    mode.add_argument("--pr-plan", type=json.loads, help="targeted checks from scripts.ci_scope (CI only)")
    parser.add_argument("--part", default="all", choices=("all", "proofs", "preflight", *CPU_PARTS),
                        help="run one CI job (default: run the entire plan serially)")
    args = parser.parse_args()
    plan = args.pr_plan or dict(full=True, lean=args.with_lean, proof=args.with_lean)
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    # An editable install can point to a different worktree than this command.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    if args.part != "proofs":
        packages = ("numpy", "scipy", "sympy", "mpmath", "torch", "jax", "jaxlib")
        print({name: version(name) for name in packages}, flush=True)
    for command in commands(plan, args.part):
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env)
        if result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
