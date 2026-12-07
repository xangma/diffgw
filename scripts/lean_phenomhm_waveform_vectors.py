"""Physical, branch-adapted test vectors emitted by the complete Lean HM authority."""
from functools import lru_cache
from scripts.phenom_test_vectors import HM_TRANSITIONS as TRANSITIONS, read, check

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


def check_vectors(*, write=False):
    check("phenomhm_waveforms", _produce, write)


@lru_cache(maxsize=1)
def records():
    return read("phenomhm_waveforms")


def key(case, transition, anchor, group):
    return ".".join(map(str, (CASES.index(case), TRANSITIONS.index(transition), int(anchor is not None), group)))


def strain(floats):
    return tuple(complex(a,b) for a,b in zip(floats[::2], floats[1::2], strict=True))
