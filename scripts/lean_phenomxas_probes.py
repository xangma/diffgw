"""Re-evaluate the fixed synthetic XAS probes in the paper-based Lean source.

The recipes consist only of Lean declarations, fixed test geometry and analytic
test functions. Neither the candidate waveform nor its collocation outputs
participate in refreshing the checked-in answers.
"""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from scripts.phenom_test_vectors import read, check

FORMAL = Path(__file__).resolve().parents[1] / "formal"
RECIPES = Path(__file__).resolve().parents[1] / "tests" / "data" / "lean_phenom" / "xas_probes.lean"


def key(component, expression):
    return component + "." + sha256(expression.encode()).hexdigest()[:16]


def _produce():
    source = (FORMAL / "PhenomXASHMAuthority.lean").read_text() + "\n" + RECIPES.read_text()
    toolchain = (FORMAL / "lean-toolchain").read_text().strip()
    result = subprocess.run(
        ["elan", "run", toolchain, "lean", "-DwarningAsError=true", "--stdin"],
        cwd=FORMAL,
        input=source,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            "\n".join(v for v in (result.stdout + result.stderr).splitlines() if not v.startswith("XAS "))
        )
    data = {}
    for line in result.stdout.splitlines():
        prefix, case, words = line.split(" ", 2)
        if prefix != "XAS" or case in data:
            raise ValueError(f"unexpected Lean output: {line[:120]}")
        data[case] = [struct.unpack(">d", w.to_bytes(8, "big"))[0] for w in json.loads(words)]
    return data


def check_vectors(*, write=False):
    check("phenomxas_probes", _produce, write)


@lru_cache(maxsize=1)
def records():
    return read("phenomxas_probes")
