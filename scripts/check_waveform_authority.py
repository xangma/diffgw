"""Build the standalone Lean specifications and check the packaged, one-way export.

Run with Python's -S flag to exclude every installed scientific package.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
INDEX = ROOT / "src/diffgw_core/waveform_definitions/lean_authority.json"


def installed_lean_toolchain(formal=FORMAL):
    """Check the local toolchain inventory without asking elan to install anything."""
    toolchain = (formal / "lean-toolchain").read_text().strip()
    if shutil.which("elan"):
        installed = subprocess.run(["elan", "toolchain", "list"], capture_output=True, text=True, check=True)
        if toolchain in installed.stdout.split():
            return toolchain
    raise RuntimeError(f"Optional Lean verification requires elan and {toolchain}. "
                       f"Install elan, then run: elan toolchain install {toolchain}")


@contextmanager
def standalone_build(*targets, formal=FORMAL):
    """Build only from the supplied sources and pin, isolated from any existing .lake."""
    lake = ["elan", "run", installed_lean_toolchain(formal), "lake"]
    with TemporaryDirectory(prefix="diffgw-lean-") as directory:
        staging = Path(directory)
        for path in (*formal.glob("*.lean"), formal / "lakefile.toml", formal / "lean-toolchain"):
            shutil.copyfile(path, staging / path.name)
        subprocess.run([*lake, "build", *targets], cwd=staging, check=True)
        yield lake, staging


def build_export():
    with standalone_build() as (lake, staging):
        raw = subprocess.check_output([*lake, "env", "lean", "--run", "ExportAuthority.lean"],
                                      cwd=staging, text=True)
    data = json.loads(raw)
    bindings = {}
    for component, declaration, source in data["components"]:
        if component in bindings:
            raise ValueError(f"duplicate Lean component: {component}")
        if not declaration or not (ROOT / source).is_file():
            raise ValueError(f"unresolved Lean binding: {component}, {declaration}, {source}")
        bindings[component] = {"declaration": declaration, "source": source}
    data["components"] = bindings
    expressions = {}
    for group in data.pop("expression_groups"):
        duplicates = group.keys() & expressions.keys()
        if duplicates:
            raise ValueError(f"duplicate Lean expressions: {sorted(duplicates)}")
        expressions.update(group)
    data["expressions"] = expressions
    return data


def validate_catalog_bindings(bindings, models):
    ids = {component.id for model in models for component in model.components}
    missing, extra = ids - bindings.keys(), bindings.keys() - ids
    if missing or extra:
        raise ValueError(f"Lean/catalog component mismatch: missing={sorted(missing)}, extra={sorted(extra)}")


def render(data):
    """One line per binding or expression keeps generated diffs reviewable."""
    sections = []
    for key, value in sorted(data.items()):
        if isinstance(value, dict):
            rows = [f"    {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
                    for k, v in sorted(value.items())]
            encoded = "{\n" + ",\n".join(rows) + "\n  }"
        else:
            encoded = json.dumps(value)
        sections.append(f"  {json.dumps(key)}: {encoded}")
    return "{\n" + ",\n".join(sections) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the export from the current Lean source")
    opts = parser.parse_args()
    data = build_export()
    sys.path.insert(0, str(ROOT / "src"))
    from diffgw.waveforms import list_waveforms

    models = list_waveforms()
    validate_catalog_bindings(data["components"], models)
    output = render(data)
    if opts.write:
        with TemporaryDirectory(dir=INDEX.parent) as directory:
            tmp = Path(directory) / INDEX.name
            tmp.write_text(output, encoding="utf-8")
            tmp.replace(INDEX)
    elif INDEX.read_text(encoding="utf-8") != output:
        raise SystemExit("Stale Lean export. Run python -S scripts/check_waveform_authority.py --write")
    print(f"Lean defines {len(data['components'])} versioned components across {len(models)} waveform specifications.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
