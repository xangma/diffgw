"""Check the physical published IMRPhenomHM carrier, both maps and seven HM contracts.

Run PYTHONPATH=src:. python -m scripts.lean_phenomhm_carrier --native all.
The supplied numeric inputs are the archived D Kerr grid/splines and HM N61
coefficients. All expected model values and tangents are computed in Lean.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from diffgw_core.hm_qnm_n61_data import N61_COEFFICIENTS
from scripts import lean_phenomd_authority as dominant
from scripts.phenom_test_vectors import HM_TRANSITIONS as TRANSITIONS

FORMAL = dominant.FORMAL
MODES = ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (4, 3))
SOURCES = ((35, 20, .2, -.1), (30, 30, .35, -.2), (30, 30, .35, .35))
FREQUENCIES = (29, 75, 150, 365, 590, 790, 1050)
GAUGES = (("legacy", "legacy"), ("orbital", "legacy"),
          ("legacy", "spa_sxs_v1"), ("orbital", "spa_sxs_v1"))
NAMES = ("mass1", "mass2", "chi1", "chi2", "distance", "frequency",
         "inclination", "tc", "phic", "f_ref", "phi0")
POINT = (*SOURCES[0], 100., 174., .93, .008, .37, 40., .27)
# Each of the eleven physical partials is checked at a smooth positive frequency.
# The choice rotates between maps and reference/SPA gauges.
DERIVATIVES = ((0, 0), (1, 1), (0, 2), (1, 3), (0, 0), (1, 0),
               (0, 3), (1, 2), (0, 1), (1, 1), (0, 2))


# (transition, gauge, physical point). Frequency is an additive perturbation
# of each Lean-generated grid point. A zero reference denotes no anchor.
JOIN_CASES = (
    (0, 0, (31, 29, .45, -.35, 180, 0, .55, .002, .1, 0, -.2)),
    (0, 1, (36, 18, -.65, .12, 540, 0, .87, -.003, -.2, 33, .7)),
    (0, 2, (48, 12, .73, .42, 260, 0, 1.2, .006, .7, 52, .3)),
    (0, 3, (56, 7, -.48, -.55, 830, 0, 2.16, .004, -.5, 25, -.6)),
    (1, 0, (28, 21, -.21, .71, 350, 0, 1.05, -.005, -.4, 62, .25)),
    (1, 1, (60, 20, .36, -.62, 720, 0, 2.3, .007, .8, 32, -.8)),
    (1, 2, (40, 8, -.72, .62, 135, 0, .68, -.002, .4, 0, .15)),
    (1, 3, (63, 9, .8, -.5, 480, 0, 1.37, .001, -.7, 44, -.4)),
)
JOIN_DIRECTIONS = {
    "intrinsic": (-.8, .6, .13, -.2, 0, 0, 0, 0, 0, 0, 0),
    "mixed": (1.7, -.4, .11, .07, -3, 2.1, 1, -.002, .4, 1.2, -.09),
}
JOIN_NAMES = ("amp", "phase", "rd")
# At q=4, the (2,1) amplitude is still active when the *phase* map
# reaches the D cutoff. Check both sides of this jump, never its center.
PHASE_CUTOFF_CASE = 2


@dataclass(frozen=True)
class Output:
    components: frozenset[str]
    values: dict[str, tuple[float, ...]]


def _assets():
    data = dominant.qnm_inputs()
    arr = dominant._rat_array
    s = []
    for label in ("positive", "negative"):
        knots, pairs = data["generated_splines"][label]
        re, im = zip(*pairs)
        s.append(f"def {label} : KerrSpline := ⟨{arr(knots)},{arr(re)},{arr(im)},"
                 f"{data['generated_splines']['degree']}⟩")
    re, im = zip(*data["cyclic_ordinates"])
    s.append(f"def kerrData : QNMData := ⟨{arr(data['knot_spins'])},{arr(re)},{arr(im)},"
             "some (positive,negative)⟩")
    s.append("def n61 : Multipole → List (Rat × Rat)")
    for ell, m in MODES:
        re, im = zip(*N61_COEFFICIENTS[(ell, m)])
        s.append(f"  | .m{ell}{m} => ({arr(re)}).toList.zip ({arr(im)}).toList")
    s.append("def assets : Assets := ⟨kerrData,n61⟩")
    return "\n".join(s)


_PROBE = """
open PhenomDAuthority PhenomHMCarrier
namespace PhysicalHMProbe
def rats (text : String) : Array Rat := (text.splitOn ",").toArray.map fun s =>
  match s.splitOn "/" with
  | [n,d] => (n.toInt! : Rat)/(d.toNat! : Rat)
  | _ => panic! "bad rational data"
def emit (key : String) (v : List Float) : IO Unit :=
  IO.println ("HM " ++ key ++ " " ++ String.intercalate " " (v.map (fun x => toString x.toBits.toNat)))
def pol : Option PhenomXASHMAuthority.Pol → List Float
  | some ((a,b),(c,d)) => [a,b,c,d]
  | none => []
def raw : Option (PhenomXASHMAuthority.Gauge × List PhenomXASHMAuthority.Mode) → List Float
  | some (_,modes) => modes.flatMap (fun t => [t.base.1,t.base.2])
  | none => []
def poles (assets : Assets) (s : Source Float) : List Float :=
  match remnantQNM assets.dominant s with
  | none => []
  | some r => allModes.flatMap (fun mode =>
    (modeQNM assets mode r.spin (s.m1+s.m2) r.mass).toList.flatMap
      (fun (p : Float × Float) => [p.1,p.2]))
"""

_WRAPPERS = ("legacyPolarizations", "orbitalPolarizations",
             "spaPolarizations false", "spaPolarizations true")
_DERIV = ("legacyDerivatives", "orbitalDerivatives", "spaDerivatives false", "spaDerivatives true")
_MAPS = (".london2018", ".phenomDRuntime")


# London (5), (8). The Lean carrier supplies every anchor. Only the
# evaluation frequencies are offset, keeping the tangent independent of
# the motion of the boundary. Compare the selected mode as well as the sum.
_JOIN_PROBE = """
def around (assets : Assets) (mapping : Transition) (orbital spa : Bool)
    (checkCut : Bool) (label : String) (p : Physical J) : IO Unit := do
  let s := p.source
  let some c := makeCarrier assets s p.observer | throw (IO.userError "missing HM carrier")
  for (mode,i) in allModes.zipIdx do
    let rd := (poleValue assets mode c.rem.spin (s.m1+s.m2) c.rem.mass).1
    let (a,b) := cutoffs mapping rd c.rd22
    let extra := if checkCut && mode == .m21 then [q (1/5)*rd/c.rd22] else []
    for (k,j) in ([a,b,rd] ++ extra).zipIdx do
      let center := k.val / c.mSec.val
      for (offset,n) in ([0.99999,1.00001] : List Float).zipIdx do
        let f := center*offset
        let x := { p with observer := { p.observer with frequency := ⟨f,p.observer.frequency.slope⟩ } }
        let some total := strain orbital spa assets mapping x allModes
          | throw (IO.userError "missing HM strain")
        let some single := strain orbital spa assets mapping x [mode]
          | throw (IO.userError "missing HM mode")
        emit s!"join.{label}.{i}.{j}.{n}" ([center,f] ++ [total,single].flatMap fun z =>
          pol (some (readStrain false z)) ++ pol (some (readStrain true z)))
"""


def physical_jet(point, direction):
    x = [f"⟨{v},{d}⟩" for v, d in zip(point, direction, strict=True)]
    ref = "some " + x[9] if point[9] else "none"
    source = "⟨" + ",".join(x[:4]) + "⟩"
    obs = "⟨" + ",".join([x[5], x[4], x[6], x[7], x[8], ref]) + "⟩"
    return f"⟨{source},{obs},{x[10]}⟩"


def _join_lines():
    for i, (mapping, gauge, point) in enumerate(JOIN_CASES):
        orbital = str(GAUGES[gauge][0] == "orbital").lower()
        spa = str(GAUGES[gauge][1] == "spa_sxs_v1").lower()
        cutoff = str(i == PHASE_CUTOFF_CASE).lower()
        for name, direction in JOIN_DIRECTIONS.items():
            yield (f'  around assets {_MAPS[mapping]} {orbital} {spa} {cutoff} "{i}.{name}" '
                   f'{physical_jet(point, direction)}')


def _program():
    lines = [_PROBE, _assets(), _JOIN_PROBE]
    for i, source in enumerate(SOURCES):
        lines.append(f"def s{i} : Source Float := {dominant._source(source)}")
    _, _, _, _, dist, _, inc, tc, phic, ref, az = POINT
    lines += [f"def point (s : Source Float) (f : Float) (r : Option Float) : Physical Float := "
              f"⟨s,⟨f,{dist},{inc},{tc},{phic},r⟩,{az}⟩", "#eval do",
              '  for (key,_) in PhenomHMCarrier.components do IO.println ("ID " ++ key)']
    for i in range(len(SOURCES)):
        lines.append(f'  emit "poles{i}" (poles assets s{i})')
    for i, mapping in enumerate(_MAPS):
        for has_ref in (0, 1):
            anchor = f"(some {ref})" if has_ref else "none"
            for f in FREQUENCIES:
                key = f"{i}.{has_ref}.{f}"
                lines += [f"  let p := point s0 {f} {anchor}",
                          f'  emit "raw.{key}" (raw (prepare assets {mapping} p.constant allModes))']
                for gauge, fn in enumerate(_WRAPPERS):
                    lines.append(f'  emit "pol.{key}.{gauge}" (pol ({fn} assets {mapping} p))')
                if has_ref and f in (29, 150, 365):
                    lines.append(f'  emit "cov.{key}" (pol (orbitalCovariance assets {mapping} p))')
    for i in (1, 2):
        lines.append(f'  emit "sym{i}" (raw (prepare assets .london2018 (point s{i} 75 none).constant allModes))')
    for j, (mapping, gauge) in enumerate(DERIVATIVES):
        # The binding only chooses a physical tangent direction. Products,
        # joins, remnant and frequency derivatives are computed by the authority.
        x = [f"⟨{v},{int(i == j)}⟩" for i, v in enumerate(POINT)]
        s = "⟨" + ",".join(x[:4]) + "⟩"
        o = "⟨" + ",".join([x[5],x[4],x[6],x[7],x[8],"some " + x[9]]) + "⟩"
        lines += [f"  let p : Physical J := ⟨{s},{o},{x[10]}⟩",
                  f'  emit "d.{NAMES[j]}" (pol ({_DERIV[gauge]} assets {_MAPS[mapping]} p))']
    return "\n".join([*lines, *_join_lines(), "end PhysicalHMProbe", ""])


def _compile_expectations(program=None):
    toolchain = (FORMAL / "lean-toolchain").read_text().strip()
    compiler = ["elan", "run", toolchain, "lean", "-DwarningAsError=true"]
    with TemporaryDirectory(prefix="diffgw-hm-lean-") as build:
        env = dict(os.environ, LEAN_PATH=os.pathsep.join(filter(None, (build, os.environ.get("LEAN_PATH")))))
        for name in ("PhenomDAuthority", "PhenomXASHMAuthority"):
            subprocess.run([*compiler, "-o", str(Path(build)/f"{name}.olean"), f"{name}.lean"],
                           cwd=FORMAL, check=True, env=env)
        src = (FORMAL / "PhenomHMCarrier.lean").read_text() + "\n" + (_program() if program is None else program)
        proc = subprocess.run([*compiler, "--stdin"], cwd=FORMAL, text=True, input=src,
                              capture_output=True, env=env)
    rows, ids = {}, set()
    if proc.returncode:
        rest = "\n".join(s for s in proc.stdout.splitlines() if not s.startswith(("HM ", "ID ")))
        raise RuntimeError(proc.stderr + rest[:4500])
    for line in proc.stdout.splitlines():
        prefix, key, *words = line.split()
        if prefix == "ID" and key not in ids:
            ids.add(key)
        elif prefix == "HM" and key not in rows:
            rows[key] = tuple(struct.unpack(">d", int(w).to_bytes(8, "big"))[0] for w in words)
        else:
            raise RuntimeError(f"invalid Lean output: {line[:160]}")
    return Output(frozenset(ids), rows)


def _vector_payload():
    e = _compile_expectations()
    return {"components": sorted(e.components), **{k: list(v) for k, v in e.values.items()}}


def check_vectors(*, write=False):
    from scripts.phenom_test_vectors import check
    check("phenomhm", _vector_payload, write)


@lru_cache(maxsize=1)
def expectations():
    from scripts.phenom_test_vectors import read
    data = read("phenomhm")
    return Output(frozenset(data.pop("components")), {k: tuple(v) for k, v in data.items()})


def _complexes(values):
    if len(values) % 2:
        raise ValueError("incomplete complex sample")
    return tuple(complex(*values[i:i+2]) for i in range(0, len(values), 2))


def _options(mapping, gauge):
    return dict(transition=TRANSITIONS[mapping], hm_reference_phase=GAUGES[gauge][0],
                hm_phase_convention=GAUGES[gauge][1])


def _evaluate(x, mapping, gauge, anchor=True, zero_angles=False):
    from diffgw_reference import imrphenomhm_waveform as reference

    m1, m2, s1, s2, dist, f, inc, tc, phic, ref, az = x
    model = reference.compose(m1, m2, s1, s2, dist)
    return model.evaluate(f, **_options(mapping, gauge), f_ref_hz=ref if anchor else None,
                          inclination=inc, phi0=0 if zero_angles else az,
                          tc=0 if zero_angles else tc, phic=0 if zero_angles else phic)


def check_raw(expected, source, mapping, has_ref, f, key):
    x = list(POINT)
    x[:4] = source
    x[5] = f
    # An orbital gauge with zero external rotations exposes the finite-reference
    # base modes, including the N61 frequencies and Mishra PN envelopes.
    _, _, modes = _evaluate(x, mapping, 1, bool(has_ref), zero_angles=True)
    dominant._equal(key, (modes[lm] for lm in MODES), _complexes(expected.values[key]), rtol=5e-9)


def check_reference(e):
    from diffgw_core.waveform_definitions.catalog import IMRPHENOMHM
    from diffgw_reference import imrphenomhm_waveform as reference

    catalog = {c.id for c in IMRPHENOMHM.components if c.id.startswith("hm.waveform.")}
    if catalog != e.components or len(catalog) != 7:
        raise AssertionError(f"physical HM coverage differs by {e.components ^ catalog}")
    for i, case in enumerate(SOURCES):
        model = reference.compose(*case, POINT[4])
        dominant._equal("N61 poles", (v for lm in MODES for v in model.hm_qnm[lm]),
                        e.values[f"poles{i}"])
    for mapping in range(2):
        for has_ref in (0, 1):
            for f in FREQUENCIES:
                key = f"{mapping}.{has_ref}.{f}"
                check_raw(e, SOURCES[0], mapping, has_ref, f, f"raw.{key}")
                for gauge in range(len(GAUGES)):
                    x = list(POINT)
                    x[5] = f
                    actual = _evaluate(x, mapping, gauge, bool(has_ref))[:2]
                    dominant._equal(f"polarizations {key}.{gauge}", actual,
                                    _complexes(e.values[f"pol.{key}.{gauge}"]), rtol=5e-9)
                    if gauge == 1 and f"cov.{key}" in e.values:
                        dominant._equal("physical orbital covariance", actual,
                                        _complexes(e.values[f"cov.{key}"]), rtol=5e-9)
    for i in (1, 2):
        check_raw(e, SOURCES[i], 0, 0, 75, f"sym{i}")
    for j, (mapping, gauge) in enumerate(DERIVATIVES):
        h = 3e-5 * max(.01, abs(POINT[j]))
        samples = []
        for n in (-2, -1, 1, 2):
            x = list(POINT)
            x[j] += n*h
            samples.append(_evaluate(x, mapping, gauge)[:2])
        tangent = [(a-8*b+8*c-d)/(12*h) for a,b,c,d in zip(*samples)]
        dominant._equal(f"physical {NAMES[j]} derivative", tangent,
                        _complexes(e.values[f"d.{NAMES[j]}"]), rtol=2e-6)


def _join_rows(e, i, direction):
    for mode_index, mode in enumerate(MODES):
        extra = ("phase cutoff",) if i == PHASE_CUTOFF_CASE and mode == (2, 1) else ()
        for join_index, join in enumerate(JOIN_NAMES + extra):
            key = f"join.{i}.{direction}.{mode_index}.{join_index}"
            left, right = (e.values[f"{key}.{side}"] for side in (0, 1))
            if not (len(left) == len(right) == 18 and left[0] == right[0]
                    and 0 < left[1] < left[0] < right[1]):
                raise AssertionError(f"{key}: invalid Lean join bracket")
            for side, row in zip(("below", "above"), (left, right)):
                yield mode, f"case {i} {direction} {mode} {join} {side}", row[1], _complexes(row[2:])


def _check_native_joins(e, backend, array, stack, jvp, evaluate):
    for i, (mapping, gauge, point) in enumerate(JOIN_CASES):
        for name, direction in JOIN_DIRECTIONS.items():
            samples = list(_join_rows(e, i, name))
            grid = array([f for _, _, f, _ in samples])

            def forward(z):
                hp, hc, modes = evaluate(z, grid + z[5], mapping, gauge, bool(point[9]), projected=True)
                return stack((hp, hc, *(v for mode in MODES for v in modes[mode])))

            values, slopes = jvp(forward, (array(point),), (array(direction),))
            # Transfer once per spectrum to avoid per-scalar device dispatch.
            values, slopes = values.tolist(), slopes.tolist()
            for j, (mode, label, _, expected) in enumerate(samples):
                for channel, offset, tag in ((0, 0, "sum"), (2 + 2*MODES.index(mode), 4, "mode")):
                    for result, start, tol, kind in ((values, offset, 5e-8, "value"),
                                                     (slopes, offset+2, 2e-7, "JVP")):
                        dominant._equal(f"{backend} {label} {tag} {kind}",
                                        (result[channel][j], result[channel+1][j]),
                                        expected[start:start+2], rtol=tol)


@contextmanager
def native_backend(backend):
    if backend == "torch":
        import torch
        from torchwave import get_fd_waveform
        context = nullcontext()
        array = partial(torch.as_tensor, dtype=torch.float64)
        stack = torch.stack
        jacobian = torch.autograd.functional.jacobian
        jvp = torch.autograd.functional.jvp
    elif backend == "jax":
        import jax
        import jax.numpy as jnp
        from jaxwave import get_fd_waveform
        context = dominant._jax_x64(jax)
        array = partial(jnp.asarray, dtype=jnp.float64)
        stack = jnp.stack
        jvp = jax.jvp

        def jacobian(fn, x):
            return jax.jacrev(fn)(x)
    else:
        raise ValueError(f"unknown backend {backend}")

    def evaluate(x, f, mapping, gauge, anchor, raw=False, projected=False):
        return get_fd_waveform(
            approximant="IMRPhenomHM", modes=MODES, sample_frequencies=f, mass1=x[0], mass2=x[1],
            spin1z=x[2], spin2z=x[3], distance=x[4], inclination=x[6],
            tc=0. if raw else x[7], phic=0. if raw else x[8], phi0=0. if raw else x[10],
            f_ref=x[9] if anchor else None, calibration="published",
            hm_mapping_transitions=TRANSITIONS[mapping], hm_reference_phase=GAUGES[gauge][0],
            hm_phase_convention=GAUGES[gauge][1], hm_21_pn_variant="mishra_eq12b",
            hm_32_pn_variant="mishra_eq12d", hm_43_pn_variant="mishra_eq12g",
            return_unprojected_modes=raw, return_modes=projected)

    with context:
        yield array, stack, jvp, jacobian, evaluate


def check_native_values(e, backend):
    with native_backend(backend) as (array, _, _, _, evaluate):
        x = array(POINT)
        grid = array(FREQUENCIES)
        for mapping in range(2):
            for anchor in (0, 1):
                _, _, modes = evaluate(x, grid, mapping, 1, anchor, raw=True)
                for i, f in enumerate(FREQUENCIES):
                    key = f"raw.{mapping}.{anchor}.{f}"
                    dominant._equal(f"{backend} {key}", (complex(modes[lm][i]) for lm in MODES),
                                    _complexes(e.values[key]), rtol=5e-8)
                for gauge in range(len(GAUGES)):
                    hp, hc = evaluate(x, grid, mapping, gauge, anchor)
                    for i, f in enumerate(FREQUENCIES):
                        key = f"pol.{mapping}.{anchor}.{f}.{gauge}"
                        dominant._equal(f"{backend} {key}", (complex(hp[i]), complex(hc[i])),
                                        _complexes(e.values[key]), rtol=5e-8)


def check_native_derivatives(e, backend):
    with native_backend(backend) as (array, stack, _, jacobian, evaluate):
        x = array(POINT)
        groups = defaultdict(list)
        for j, options in enumerate(DERIVATIVES):
            groups[options].append(j)
        for (mapping, gauge), axes in groups.items():
            def forward(z):
                hp, hc = evaluate(z, z[5:6], mapping, gauge, True)
                return stack((hp[0].real, hp[0].imag, hc[0].real, hc[0].imag))
            jac = jacobian(forward, x)
            for j in axes:
                key = f"d.{NAMES[j]}"
                actual = _complexes([float(jac[k, j]) for k in range(4)])
                dominant._equal(f"{backend} {key}", actual, _complexes(e.values[key]), rtol=2e-7)


def check_native_joins(e, backend):
    with native_backend(backend) as (array, stack, jvp, _, evaluate):
        _check_native_joins(e, backend, array, stack, jvp, evaluate)


def check_native(e, backend):
    check_native_values(e, backend)
    check_native_derivatives(e, backend)
    check_native_joins(e, backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", choices=("torch", "jax", "all"))
    args = parser.parse_args()
    e = expectations()
    check_reference(e)
    print("7 physical IMRPhenomHM contracts passed for both maps, six unprojected modes, "
          "four gauge conventions and eleven physical partial derivatives", flush=True)
    for backend in (("torch", "jax") if args.native == "all" else (args.native,) if args.native else ()):
        check_native(e, backend)
        print(f"{backend} published physical carrier, derivatives and {len(JOIN_CASES)} "
              "binary configurations around HM joins and the mapped phase cutoff passed", flush=True)


if __name__ == "__main__":
    main()
