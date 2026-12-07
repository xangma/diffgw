"""Transport checked-in Lean binary64 expectations to ordinary Python tests."""
from __future__ import annotations

import json
import math
from pathlib import Path

HM_TRANSITIONS = ("london_2018", "phenomd_runtime")
DIRECTORY = Path(__file__).resolve().parents[1] / "tests" / "data" / "lean_phenom"


def read(name):
    return json.loads((DIRECTORY / (name + ".json")).read_text())


def compare_values(left, right, key):
    if isinstance(right, dict):
        if left.keys() != right.keys():
            raise ValueError(f"stale {key} keys")
        for k in right:
            compare_values(left[k], right[k], f"{key}.{k}")
    elif isinstance(right, list):
        if len(left) != len(right):
            raise ValueError(f"stale {key} shape")
        for i, (a, b) in enumerate(zip(left, right)):
            compare_values(a, b, f"{key}[{i}]")
    elif isinstance(right, float):
        # Binary64 libm can vary across host libcs. All fixture tolerances
        # are substantially tighter than the physical comparison gates.
        if not math.isfinite(right) or not math.isfinite(left) or not math.isclose(left, right, rel_tol=5e-12):
            raise ValueError(f"stale {key}: {left!r} != {right!r}")
    elif left != right:
        raise ValueError(f"stale {key}: {left!r} != {right!r}")


def check(name, produce, write=False, *, compare=compare_values):
    data = produce()
    if write:
        # One line per case keeps changed inputs/outputs visible in a diff.
        lines = [json.dumps(k) + ": " + json.dumps(data[k], sort_keys=True, allow_nan=False)
                 for k in sorted(data)]
        (DIRECTORY / (name + ".json")).write_text("{\n" + ",\n".join("  " + line for line in lines) + "\n}\n")
    else:
        compare(read(name), data, name)
