"""Build the optional mathlib derivative proofs and audit their axioms."""

import argparse
import os
from pathlib import Path
import subprocess

from scripts.check_waveform_authority import installed_lean_toolchain


PROJECT = Path(__file__).resolve().parents[1] / "formal/verification"


def use_image_packages(seed):
    """Link only pinned dependencies from a disposable runner container."""
    packages = PROJECT / ".lake/packages"
    cached = seed / ".lake/packages"
    inputs = ("../lean-toolchain", "../lakefile.toml", "lakefile.toml", "lake-manifest.json")
    if packages.exists() or not cached.is_dir():
        return
    if any((seed / name).read_bytes() != (PROJECT / name).read_bytes() for name in inputs):
        print("Lean pins changed. Fetching dependencies for this checkout.", flush=True)
        return
    packages.parent.mkdir(exist_ok=True)
    packages.symlink_to(cached, target_is_directory=True)


def mathlib_imports(lake, env):
    """Ask Lean for each source's direct imports in one shared Lake environment."""
    mathlib = (PROJECT / ".lake/packages/mathlib").resolve()
    settings = subprocess.check_output([*lake, "env"], cwd=PROJECT, env=env, text=True)
    lean_env = {**env, **dict(line.split("=", 1) for line in settings.splitlines() if "=" in line)}
    modules = set()
    for proof in sorted(PROJECT.glob("*.lean")):
        deps = subprocess.check_output(
            ["lean", "--src-deps", proof.name], cwd=PROJECT, env=lean_env, text=True,
        )
        for line in deps.splitlines():
            source = (PROJECT / line).resolve()
            if source.is_relative_to(mathlib):
                modules.add(".".join(source.relative_to(mathlib).with_suffix("").parts))
    return sorted(modules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependencies-only", action="store_true",
                        help="prepare a runner image without compiling local proofs")
    args = parser.parse_args()
    lake = ["elan", "run", installed_lean_toolchain(), "lake"]
    env = dict(os.environ, MATHLIB_NO_CACHE_ON_UPDATE="1")
    if env.get("DIFFGW_LEAN_SEED"):
        use_image_packages(Path(env["DIFFGW_LEAN_SEED"]))
    modules = mathlib_imports(lake, env)
    compiled = PROJECT / ".lake/packages/mathlib/.lake/build/lib/lean"
    if any(not compiled.joinpath(*name.split(".")).with_suffix(".olean").is_file()
           for name in modules):
        subprocess.run([*lake, "exe", "cache", "get", *modules], cwd=PROJECT, env=env, check=True)
    else:
        print(f"Reusing {len(modules)} compiled mathlib imports.", flush=True)
    # Lake still checks the transitive build graph and the current proof sources.
    if not args.dependencies_only:
        subprocess.run([*lake, "build", "+AuditDerivativeProof"], cwd=PROJECT, env=env, check=True)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
