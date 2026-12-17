"""Published PhenomHM equal-mass and support probes from the Lean carrier.

London et al., arXiv:1708.00404v4, (4)–(8), with the project's signed-mode
extension and the D amplitude cutoff at Mf = 0.2. Only strictly ordered
masses and frequencies off the cutoffs supply derivative expectations.
"""
from __future__ import annotations

from scripts import lean_phenomhm_carrier as hm
from scripts.phenom_test_vectors import check, read

FIXTURE = "phenomhm_boundaries"
FREQUENCIES = (29, 75, 153, 347)
# Exchange spins at equal mass. In addition to the symmetric odd-mode
# zeros, (3,3) vanishes at equal mass even with unequal spins.
EQUAL = ((30, 30, .35, -.2), (30, 30, -.2, .35),
         (30, 30, .20001, .19999), (30, 30, .19999, .20001),
         (30, 30, .35, .35), (30, 30, 0, 0), (30, 30, -.65, -.65))
# Approach with delta = 1e-3 and 1e-6 from the ordered side. When the
# spins differ, the sign convention at equality uses chi_a instead of delta.
NEAR = tuple((a, b, s, t) for a, b in ((30.03, 29.97), (30.00003, 29.99997))
             for s, t in ((.35, -.2), (-.2, .35), (.35, .35)))
SUPPORT = ((48, 12, .73, .42), (40, 20, -.65, .12))
OBSERVER = (260, 0, 1.2, .006, .7, 52, .3)
DIRECTION = hm.JOIN_DIRECTIONS["mixed"]

# On the third amplitude branch g = rd22 + (u - rd). Inverting the
# cutoff only chooses probe locations. The actual support and all returned
# values come from the unmodified carrier, including the individual modes.
_PROBE = """
def sample (assets : Assets) (mapping : Transition) (label : String)
    (p : Physical J) (f : Float) (deriv : Bool) : IO Unit := do
  let x := { p with observer := { p.observer with frequency := ⟨f,p.observer.frequency.slope⟩ } }
  let mut row := [f]
  for modes in allModes :: allModes.map (fun mode => [mode]) do
    let some z := strain true false assets mapping x modes
      | throw (IO.userError "undefined HM strain")
    row := row ++ pol (some (readStrain false z))
    if deriv then row := row ++ pol (some (readStrain true z))
  emit label row

def support (assets : Assets) (mapping : Transition) (label : String) (p : Physical J) :
    IO Unit := do
  let s := p.source
  let some c := makeCarrier assets s p.observer | throw (IO.userError "missing HM carrier")
  for (mode,i) in allModes.zipIdx do
    let rd := (poleValue assets mode c.rem.spin (s.m1+s.m2) c.rem.mass).1.val
    let edge := rd + (0.2-c.rd22.val)
    for (scale,j) in ([0.999999,1.000001] : List Float).zipIdx do
      sample assets mapping s!"{label}.{i}.{j}" p (edge*scale/c.mSec.val) true
  sample assets mapping s!"{label}.exact22" p (0.2/c.mSec.val) false
"""


def _payload():
    lines = [hm._PROBE, hm._assets(), _PROBE, "#eval do"]
    for mapping, transition in enumerate(hm._MAPS):
        for name, sources in (("equal", EQUAL), ("near", NEAR), ("support", SUPPORT)):
            for index, source in enumerate(sources):
                point = hm.physical_jet((*source, *OBSERVER), DIRECTION)
                label = f"{name}.{mapping}.{index}"
                if name == "support":
                    lines.append(f'  support assets {transition} "{label}" {point}')
                else:
                    deriv = "true" if name == "near" else "false"
                    for f in FREQUENCIES:
                        lines.append(f'  sample assets {transition} "{label}.{f}" {point} {f} {deriv}')
    lines.append("end PhysicalHMProbe")
    return {key: list(row) for key, row in hm._compile_expectations("\n".join(lines)).values.items()}


def check_vectors(*, write=False):
    check(FIXTURE, _payload, write)


def _batches():
    yield "equal", EQUAL, FREQUENCIES, False
    yield "near", NEAR, FREQUENCIES, True
    yield "support", SUPPORT, tuple(f"{i}.{side}" for i in range(len(hm.MODES)) for side in (0, 1)), True
    yield "support", SUPPORT, ("exact22",), False


def channels(row, deriv):
    """Read frequency-prefixed rows, total first, then each projected mode."""
    z = hm._complexes(row[1:])
    stride = 4 if deriv else 2
    if len(z) != stride * (1 + len(hm.MODES)):
        raise AssertionError("missing HM polarization or tangent")
    return tuple(tuple(v for i in range(0, len(z), stride) for v in z[i+n:i+n+2])
                 for n in range(0, stride, 2))


def check_native(backend):
    """Compare total strain and each projected mode in batched CPU spectra."""
    data = read(FIXTURE)
    with hm.native_backend(backend) as (array, stack, jvp, _, evaluate):
        for mapping in range(len(hm.TRANSITIONS)):
            for name, sources, keys, deriv in _batches():
                rows = [[data[f"{name}.{mapping}.{i}.{key}"] for key in keys]
                        for i in range(len(sources))]
                grid = array([[row[0] for row in batch] for batch in rows])
                points = array([(*source, *OBSERVER) for source in sources]).T

                def forward(z):
                    hp, hc, modes = evaluate(z, grid + z[5, :, None], mapping, 1, True, projected=True)
                    return stack((hp, hc, *(v for mode in hm.MODES for v in modes[mode])))

                if deriv:
                    direction = array([DIRECTION] * len(sources)).T
                    values, slopes = jvp(forward, (points,), (direction,))
                    results = (values.tolist(), slopes.tolist())
                else:
                    results = (forward(points).tolist(),)

                for i, batch in enumerate(rows):
                    for j, row in enumerate(batch):
                        expected = channels(row, deriv)
                        for n, result in enumerate(results):
                            label = f"{backend} {name} {mapping} {i} {keys[j]} {'JVP' if n else 'value'}"
                            hm.dominant._equal(label, (v[i][j] for v in result), expected[n],
                                               rtol=2e-7 if n else 5e-8)
