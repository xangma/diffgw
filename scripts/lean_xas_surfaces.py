"""Refresh numerical XAS fit jets from the pinned external Pratten deposit.

Run python -m scripts.lean_xas_surfaces --asset FILE [--write]. Parse only
the selected arithmetic subset. Pass the trees to Lean on stdin and keep
only binary64 values and slopes. No symbolic or native waveform dependency.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import re

from scripts import verify_xas_author_fits as deposit
from scripts.lean_xas_calibration import AXES, CASES, EXTRA, HEADER, probes, run_lean, tangents
from scripts.phenom_test_vectors import check

VARIABLES = {"eta", "delta", "m1", "m2", "chi1", "chi2", "spin"}


def _tree(formula: str, *, qnm=False) -> str:
    """Translate decimal literals, arithmetic, implicit products and square roots."""
    tokens = iter(re.findall(r"[0-9]+(?:\.[0-9]*)?|[A-Za-z][A-Za-z0-9]*|\S",
                              deposit._normalize(formula)))
    token = next(tokens, "")
    variables = {"spin"} if qnm else VARIABLES

    def take():
        nonlocal token
        current = token
        token = next(tokens, "")
        return current

    def factor():
        if token == "-":
            take()
            return f"(.neg {factor()})"
        name = take()
        if name in variables:
            a = f"(.arg .{name})"
        elif name and name[0].isdigit():
            r = Fraction(name)
            a = f"(.literal ({r.numerator}/{r.denominator}))"
        elif name in ("(", "Sqrt"):
            if name == "Sqrt" and take() != "[":
                raise ValueError("expected square-root argument")
            a = expression()
            if take() != (")" if name == "(" else "]"):
                raise ValueError("unbalanced fit expression")
            if name == "Sqrt":
                a = f"(.sqrt {a})"
        else:
            raise ValueError(f"unknown fit argument {name!r}")
        if token == "^":
            take()
            exponent = take()
            if exponent == "0.5":
                return f"(.sqrt {a})"
            if not exponent.isdecimal():
                raise ValueError("expected natural or half power")
            return f"(.pow {a} {int(exponent)})"
        return a

    def product():
        a = factor()
        while token in ("*", "/", "(", "Sqrt") or token in variables:
            op = "mul"
            if token in ("*", "/"):
                op = "div" if take() == "/" else "mul"
            a = f"(.{op} {a} {factor()})"
        return a

    def expression():
        a = product()
        while token in ("+", "-"):
            op = "add" if take() == "+" else "sub"
            a = f"(.{op} {a} {product()})"
        return a

    tree = expression()
    if token:
        raise ValueError(f"trailing fit token {token!r}")
    return tree


def _rows(asset):
    contents = Path(asset).read_bytes()
    if hashlib.sha256(contents).hexdigest() != deposit.SHA256:
        raise ValueError("wrong XAS author fit deposit")
    source = contents.decode()
    blocks = deposit._blocks(source)
    rows = {}
    for method, (name, version) in deposit.FITS.items():
        block = blocks[name]
        # Carrier midpoint variant in docs/math/imrphenomxas.md.
        spin = "sTotR" if method == "fit_int_amp_va" else deposit._spin_kind(block)
        tree = _tree(deposit._formula(block, version))
        rows[method.removeprefix("fit_")] = f"(.{spin}, {tree})"
    for key in ("re", "im"):
        start = source.index(key + r"\[Omega][2,2,")
        formula = source[source.index(":=", start) + 2:source.index(";", start)]
        # rowSpin ignores the source-spin selector on both QNM rows.
        rows[key] = f"(.sTotR, {_tree(formula, qnm=True)})"
    return rows


def check_asset(asset, write=False):
    """Check both the fit samples and the end-to-end derivative from the same rows."""
    rows = _rows(asset)
    lines = [HEADER, "set_option maxRecDepth 4096"]
    for k, row in rows.items():
        lines.append(f"def row_{k} : SpinKind × SurfaceExpr := {row}")
    lines.append("def table : SurfaceTable")
    lines.extend(f"  | .{k} => row_{k}" for k in rows if k not in EXTRA)
    lines.extend([
        "def emitFit (x : Jet Float) : IO Unit :=",
        "  IO.println (Lean.toJson [x.val.toBits.toNat,x.slope.toBits.toNat]).compress",
        "def probe (s : Source (Jet Float)) : IO Unit := do",
    ])
    for k in rows:
        expr = f"sourceSurface s row_{k}" if k in EXTRA else f"surfaces table s .{k}"
        lines.append(f"  emitFit ({expr})")
    lines.append("#eval do")
    sources = {f"{label}_{axis}": case.source(axis) for label, case in CASES.items() for axis in AXES}
    lines.extend(f"  probe {source}" for source in sources.values())
    lines.append(probes(direct=True))
    outputs = run_lean("\n".join(lines))
    fit_count = len(rows) * len(sources)
    data = {name: {} for name in sources}
    keys = [(name, key) for name in sources for key in rows]
    for (name, key), pair in zip(keys, outputs[:fit_count], strict=True):
        if len(pair) != 2:
            raise ValueError("unexpected Lean fit result")
        data[name][key] = pair
    waveform = tangents(outputs[fit_count:])
    check("phenomxas_fit_jets", lambda: {"source_sha256": deposit.SHA256, **data}, write)
    check("phenomxas_calibration", lambda: waveform, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    check_asset(args.asset, args.write)
