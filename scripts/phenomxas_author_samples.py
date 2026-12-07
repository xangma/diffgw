"""Optional refresh of empirical inputs, using the SHA-pinned Pratten author deposit.

The checked-in data contain numerical evaluations, not author formula rows. Time
origin fits linb/psi4 are additional project calibration inputs pinned at diffGW
5542bb0c, src/torchwave/approximants/imrphenom_xas.py:51–85. They can be
regenerated without importing any waveform, carrier or SymPy reference module.
"""

import argparse
from functools import lru_cache
import hashlib
from pathlib import Path

from scripts.phenom_test_vectors import check, read

POINTS = [(1.0, 0.0, 0.0), (5.0, 0.5, -0.3), (47 / 16, 0.42, -0.17), (45 / 20, 0.35, 0.6), (90 / 30, -0.4, -0.6)]
for j in range(3):
    for sign in (-1, 1):
        point = list(POINTS[1])
        point[j] += sign * 2e-5
        POINTS.append(tuple(point))


def key(q, x, y):
    return ",".join(format(float(a), ".14g") for a in (q, x, y))


@lru_cache(maxsize=1)
def data():
    return read("phenomxas_fit_inputs")


def _produce(asset):
    import sympy as sp
    from scripts import verify_xas_author_fits as deposit

    contents = Path(asset).read_bytes()
    if hashlib.sha256(contents).hexdigest() != deposit.SHA256:
        raise ValueError("wrong XAS author fit deposit")
    source = contents.decode()
    blocks = deposit._blocks(source)
    symbols = sp.symbols("eta chi1 chi2 spin delta m1 m2")
    qnm = {}
    for name, source_name in (("re", r"re\[Omega]"), ("im", r"im\[Omega]")):
        start = source.index(source_name + "[2,2,")
        eq = source[source.index(":=", start) + 2 : source.index(";", start)]
        qnm[name] = sp.lambdify(sp.Symbol("spin"), deposit._parse(eq), "math")
    fits = {}
    for name, (source_name, version) in deposit.FITS.items():
        block = blocks[source_name]
        eq = deposit._parse(deposit._formula(block, version))
        if eq.free_symbols - set(symbols):
            raise ValueError(f"unresolved symbols in {source_name}")
        # Explicit carrier variant in docs/math/imrphenomxas.md.
        kind = "sTotR" if name == "fit_int_amp_va" else deposit._spin_kind(block)
        fits[name.removeprefix("fit_")] = (kind, sp.lambdify(symbols, eq, "math"))
    result = {"source_sha256": deposit.SHA256}
    for q, x, y in POINTS:
        e = q / (1 + q) ** 2
        d = (q - 1) / (q + 1)
        numbers = {
            name: float(fn(e, x, y, deposit._spin(kind, e, x, y), d, (1 + d) / 2, (1 - d) / 2))
            for name, (kind, fn) in fits.items()
        }
        numbers.update({name: fn(numbers["final_spin"]) for name, fn in qnm.items()})
        result[key(q, x, y)] = numbers
    return result


def check_author_inputs(asset, *, write=False):
    check("phenomxas_fit_inputs", lambda: _produce(asset), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    check_author_inputs(args.asset, write=args.write)
