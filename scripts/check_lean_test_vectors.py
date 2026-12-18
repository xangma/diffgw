"""Rebuild the versioned waveform test expectations with the pinned Lean toolchain."""

import argparse
from importlib import import_module

from scripts.check_waveform_authority import installed_lean_toolchain


GENERATORS = (
    "lean_taylor_carriers",
    "lean_phenomd_authority",
    "lean_phenomd_waveform_vectors",
    "lean_phenomd_component_vectors",
    "lean_phenomhm_carrier",
    "lean_phenomhm_boundaries",
    "lean_phenomhm_waveform_vectors",
    "lean_phenomhm_component_vectors",
    "lean_phenomxas_expressions",
    "lean_phenomxas_probes",
    "lean_xas_calibration",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the checked-in data with fresh Lean output")
    args = parser.parse_args()
    installed_lean_toolchain()
    for name in GENERATORS:
        import_module(f"scripts.{name}").check_vectors(write=args.write)
        print(f"{name} {'regenerated' if args.write else 'matches Lean'}", flush=True)


if __name__ == "__main__":
    main()
