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


# Approximate seconds from GitHub runs 50180580191 and 50186521881.
# Use the measured post-split HM times and the slower timings for the
# previously co-located SPA and regeneration checks. Only the manifest
# controls coverage.
WEIGHTS = {
    "test_lean_vector_regeneration.py": 212,
    "test_imrphenomhm_waveform_spa_math_reference.py": 203,
    "test_imrphenomhm_waveform_orbital_math_reference.py": 176,
    "test_xp_phi0_frame_map_math_reference.py": 173,
    "test_lean_phenomhm_joins.py": 166,
    "test_lean_phenomhm_derivatives.py": 152,
    "test_taylorf2_family_lean.py": 145,
    "test_xp_msa_remnant_boundary_policy.py": 136,
    "test_imrphenomd_waveform_math_reference.py": 104,
    "test_phenomhm_boundaries_math_reference.py": 91,
    "test_imrphenomhm_waveform_math_reference.py": 84,
    "test_lean_xas_hm_authority.py": 77,
    "test_math_reference_gate.py": 68,
    "test_lean_phenomhm_carrier.py": 57,
    "test_imrphenomxas_waveform_math_reference.py": 56,
    "test_taylorf2_tidal_math_reference.py": 53,
    "test_imrphenomhm_amplitude_ratio_math_reference.py": 38,
    "test_xhm_projection_math_reference.py": 30,
    "test_phenomt_inspiral_time_adapter_math_reference.py": 28,
    "test_kerr_qnm_math_reference.py": 27,
    "test_phenomt_ringdown_amplitude_math_reference.py": 27,
    "test_lean_phenomd_authority.py": 26,
    "test_spintaylor_reference_angle.py": 24,
    "test_taylorf2_aligned_spin_math_reference.py": 22,
    "test_imrphenomd_remnant_math_reference.py": 20,
    "test_kerr_angular_math_reference.py": 19,
    "test_imrphenomxas_amplitude_math_reference.py": 18,
    "test_taylorf2_math_reference.py": 17,
    "test_phenomd_published_calibration_math_reference.py": 16,
    "test_lean_phenom_families.py": 15,
    "test_imrphenomhm_projection_math_reference.py": 15,
    "test_kerr_ringdown_class_math_reference.py": 14,
    "test_imrphenomhm_frequency_map_math_reference.py": 14,
    "test_lean_radiation.py": 13,
    "test_emri_newtonian_quadrupole_reference.py": 12,
    "test_lean_xas_assembly.py": 11,
    "test_ppe_supported_equations_math_reference.py": 11,
    "test_nsbh_polarization_composition_math_reference.py": 10,
}
# Forgejo run 83 and isolated measurements on the same host. The remaining
# files took about 1.6 times as long in aggregate as on GitHub. Keep the
# SPA estimate from the successful Forgejo run 84 layout.
FORGEJO_WEIGHTS = {
    "test_lean_phenomhm_derivatives.py": 359,
    "test_taylorf2_family_lean.py": 340,
    "test_lean_vector_regeneration.py": 308,
    "test_lean_phenomhm_joins.py": 287,
    "test_imrphenomhm_waveform_spa_math_reference.py": 141,
    "test_lean_phenomhm_carrier.py": 67,
}
CPU_PARTS = tuple(f"cpu-{n}" for n in range(1, 11))
FORGEJO_PARTS = tuple(f"cpu-{n}" for n in range(1, 13))
REGEN = "tests/test_lean_vector_regeneration.py"


def parts(plan, *, forgejo=False):
    """Keep small PRs on one worker. Split full runs and large vector replays."""
    if not plan["full"] and len(plan["files"]) < len(FORGEJO_PARTS):
        return ["all"]
    jobs = ["proofs"] if plan["proof"] else []
    if plan["full"] or plan["docs"] or plan["package"]:
        jobs.append("preflight")
    return jobs + list(FORGEJO_PARTS if forgejo else CPU_PARTS)


def partition(files, *, forgejo=False):
    """Assign each complete module to the least loaded worker, deterministically."""
    groups = {name: [] for name in (FORGEJO_PARTS if forgejo else CPU_PARTS)}
    loads = dict.fromkeys(groups, 0)

    def weight(path):
        name = Path(path).name
        seconds = WEIGHTS.get(name, 3)
        return FORGEJO_WEIGHTS.get(name, round(1.6 * seconds)) if forgejo else seconds

    for path in sorted(files, key=lambda f: (-weight(f), f)):
        name = min(loads, key=loads.get)
        groups[name].append(path)
        loads[name] += weight(path)
    return groups


def commands(plan, part="all", *, forgejo=False):
    if part != "all" and part not in parts(plan, forgejo=forgejo):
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
    if part != "all":
        files = partition(files, forgejo=forgejo)[part]
        if not files:
            raise ValueError(f"Empty reference shard {part}")
    if files:
        gate = "--require-math-reference" if full and part == "all" else "--require-selected-reference"
        yield ["-m", "pytest", *files, gate, "--reference-device=cpu", "-ra",
               *(["--durations=10"] if part != "all" else []),
               *(["--with-lean"] if lean else [])]


def bind_forgejo_worker(part):
    """Limit JAX's thread pools to one four-core block per CPU job on the large runner."""
    if part not in FORGEJO_PARTS or not hasattr(os, "sched_getaffinity"):
        return
    cores = sorted(os.sched_getaffinity(0))
    width = 4
    if len(cores) >= width * len(FORGEJO_PARTS):
        start = width * FORGEJO_PARTS.index(part)
        os.sched_setaffinity(0, cores[start:start + width])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-lean", action="store_true",
                      help="also rebuild the Lean definitions and run the formal verification suite")
    mode.add_argument("--pr-plan", type=json.loads, help="targeted checks from scripts.ci_scope (CI only)")
    parser.add_argument("--forgejo", action="store_true", help="use the private runner's CPU groups")
    parser.add_argument("--part", default="all", choices=("all", "proofs", "preflight", *FORGEJO_PARTS),
                        help="run one CI job (default: run the entire plan serially)")
    args = parser.parse_args()
    if args.forgejo:
        bind_forgejo_worker(args.part)
    plan = args.pr_plan or dict(full=True, lean=args.with_lean, proof=args.with_lean)
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    # An editable install can point to a different worktree than this command.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    if args.part != "proofs":
        packages = ("numpy", "scipy", "sympy", "mpmath", "torch", "jax", "jaxlib")
        print({name: version(name) for name in packages}, flush=True)
    for command in commands(plan, args.part, forgejo=args.forgejo):
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env)
        if result.returncode:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
