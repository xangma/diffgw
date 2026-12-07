"""Physical, branch-adapted test vectors emitted by the complete Lean HM authority."""
from functools import lru_cache
import cmath
import math

from scripts.phenom_test_vectors import HM_TRANSITIONS as TRANSITIONS, check, compare_values, read

CASES = ((35.,20.,.2,-.1),(30.,30.,.35,-.2))
OPTIONS = (("legacy","legacy",.93), ("orbital","legacy",.93), ("legacy","spa_sxs_v1",.93),
           ("legacy","spa_sxs_v1",2.2), ("orbital","spa_sxs_v1",.93), ("orbital","spa_sxs_v1",2.2))


def _produce():
    from scripts import lean_phenomhm_carrier as authority

    source = (authority.FORMAL / "PhenomHMTestGrid.lean").read_text().removeprefix("import PhenomHMCarrier")
    program = [source,authority._PROBE,authority._assets(),"#eval do"]
    for i,c in enumerate(CASES):
        program.append(f"  PhenomHMTestGrid.one assets {authority.dominant._source(c)} {i}")
    program += ["end PhysicalHMProbe", ""]
    result = authority._compile_expectations("\n".join(program))
    return {k: list(v) for k,v in result.values.items()}


def _compare_waveforms(stored, generated, name):
    if stored.keys() != generated.keys():
        raise ValueError(f"stale {name} keys")
    for key, values in stored.items():
        new = generated[key]
        path = f"{name}.{key}"
        try:
            compare_values(values, new, path)
        except ValueError:
            # A single-mode grid row contains the two projected polarizations
            # and their raw carrier. A tiny common phase change can rotate a
            # near-zero quadrature by many of its own ulps.
            fields = key.split(".")
            if (len(fields) != 6 or not all(field.isdecimal() for field in fields)
                    or len(values) != 6 or len(new) != 6):
                raise
            compare_values(values[4:], new[4:], f"{path}.raw")
            if not all(math.isfinite(x) for x in (*values, *new)):
                raise
            if any((a == 0) != (b == 0) for a, b in zip(values, new)):
                raise
            plus, cross, raw = strain(values)
            _, _, new_raw = strain(new)
            if not raw or not new_raw:
                raise
            ratio = new_raw / raw
            # The (4,4) carrier at the affected bin is -103.97 radians. Cap
            # the measured common rotation at four ulps on that phase scale.
            if abs(cmath.phase(ratio)) > 4 * math.ulp(100.):
                raise
            rotation = ratio / abs(ratio)
            aligned = (plus * rotation, cross * rotation)
            compare_values([x for z in aligned for x in (z.real, z.imag)], new[:4], path)


def check_vectors(*, write=False):
    check("phenomhm_waveforms", _produce, write, compare=_compare_waveforms)


@lru_cache(maxsize=1)
def records():
    return read("phenomhm_waveforms")


def key(case, transition, anchor, group):
    return ".".join(map(str, (CASES.index(case), TRANSITIONS.index(transition), int(anchor is not None), group)))


def strain(floats):
    return tuple(complex(a,b) for a,b in zip(floats[::2], floats[1::2], strict=True))
