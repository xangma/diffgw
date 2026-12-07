"""Fixed native unit-test inputs for both London transition variants and their derivatives."""
from functools import lru_cache
from scripts.phenom_test_vectors import HM_TRANSITIONS as TRANSITIONS, check, read

CASES = ((35.,20.,.2,-.1),(35.,20.,0.,0.),(30.,30.,.2,-.1),(50.,10.,.7,-.3),(30.,30.,.2,.2))
MODES = ((2,2),(2,1),(3,3),(3,2),(4,4),(4,3))
RING = ((.22,-10.,.9,.080,.100,.010,.015,.080,.010),
        (.16,6.5,1.1,.077,.113,.009,.017,.073,.008),(.25,-3.2,.8,.082,.094,.012,.011,.079,.010))
# Preserve π/2 as a high-precision geometric value on the Lean side.
ANGLES = ((0.,.27),(1.5707963267948966,-.41),(.83,.37),(2.47,-.63),(.83,0.))


def _produce():
    from scripts import lean_phenomhm_carrier as authority
    from scripts.lean_phenomd_waveform_vectors import _calibration_setup
    head = (authority.FORMAL/"PhenomHMComponentGrid.lean").read_text().removeprefix("import PhenomHMCarrier")
    # The complete authority consumes archived N61 and D interpolation data.
    # Only the inherited calibration subset is used by this component driver.
    setup = _calibration_setup()
    src = [head,authority._PROBE,authority._assets(),*setup[2:-1],"#eval do"]
    for i,((ell,m),rd) in enumerate(zip(MODES,(.05,.035,.072,.06,.09,.08),strict=True)):
        src.append(f"  PhenomHMComponentGrid.synth .m{ell}{m} {rd} {i}")
        for j,(inc,phi) in enumerate(ANGLES):
            src.append(f'  PhenomHMComponentGrid.weights .m{ell}{m} "weight.{i}.{j}" {inc} ({phi})')
    for j,c in enumerate(CASES):
        src.append(f"  @PhenomHMComponentGrid.physical {{ binary64 with calibration := inherited }} assets {authority.dominant._source(c)} {j}")
    for i,c in enumerate(RING):
        src.append(f"  PhenomHMComponentGrid.ring {i} #v["+",".join(map(str,c))+"]")
    src.extend(["end PhysicalHMProbe",""])
    return {k:list(v) for k,v in authority._compile_expectations("\n".join(src)).values.items()}


def check_vectors(*, write=False):
    check("phenomhm_components",_produce,write)


@lru_cache(maxsize=1)
def records():
    return read("phenomhm_components")


def physical(case,mode,transition,part):
    return records()[f"{CASES.index(tuple(case))}.{MODES.index(mode)}.{TRANSITIONS.index(transition)}.{part}"]


def projection(mode,i,az):
    z = records()[f"weight.{MODES.index(mode)}.{ANGLES.index((i,az))}"]
    return complex(*z[:2]),complex(*z[2:])
