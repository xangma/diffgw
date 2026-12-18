"""Compare the live IMRPhenomD implementations with the standalone Lean model.

Run PYTHONPATH=src:. python -m scripts.lean_phenomd_authority --native all.
Only the numerical Kerr data and evaluation points are supplied to Lean. The
published calibration, equations, interpolation and derivatives live in Lean.
"""
from __future__ import annotations

import argparse
import cmath
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache, partial
import json
from pathlib import Path
import subprocess

from diffgw_core import kerr_qnm_220_data as kerr
from diffgw_core import qnm_data
from scripts.phenom_test_vectors import binary64, check, read

FORMAL = Path(__file__).resolve().parents[1] / "formal"
PREAMBLE = "PhenomDAuthority.lean"
FITS = ("rho1", "rho2", "rho3", "v2", "gamma1", "gamma2", "gamma3",
        "sigma1", "sigma2", "sigma3", "sigma4", "beta1", "beta2", "beta3",
        "alpha1", "alpha2", "alpha3", "alpha4", "alpha5")
SOURCES = ((37, 23, .31, -.27), (17, 3, -.71, .81))
HIGH_SPIN = ((150, 1, .999, .999), (1000, 1, 1, 1), (2000, 1, -1, -1))
FREQUENCIES = (32, 43, 55, 85, 190, 340, 700)
PHASE_POINTS = (.005, .013, .029, .076)
PEAK_SHAPES = (-1.2, -.9, 0., .9, 1., 1.2)
HELD_PARAMETERS = ("frequency_hz", "distance_mpc", "inclination", "tc", "phic", "mass_scale")
INTRINSIC_PARAMETERS = ("mass_ratio", "chi1", "chi2")
RD, DAMP = .085, .013
DISTANCE, IOTA, TC, PHIC, REF = 350, .7, .0013, .23, 43

# Test-side presentation only. Every value and derivative emitted below is
# obtained by calling the named authority definitions. No model expressions
# or printed calibration inputs are reconstructed by this bridge.
_PRELUDE = """
open PhenomDAuthority
namespace PhenomDProbe
def emit (key : String) (values : List Float) : IO Unit :=
  IO.println ("PD " ++ key ++ " " ++ String.intercalate " "
    (values.map (fun x => toString x.toBits.toNat)))
def row (name : String) (p : Parameter) : IO Unit :=
  IO.println ("ROW " ++ name ++ " " ++ String.intercalate " "
    ((printedRow p).toList.map (fun r => toString r.num ++ "/" ++ toString r.den)))
def rats (text : String) : Array Rat := (text.splitOn ",").toArray.map fun s =>
  match s.splitOn "/" with
  | [n,d] => (n.toInt! : Rat)/(d.toNat! : Rat)
  | _ => panic! "bad rational test input"
def strain (x : Strain Float) := [x.plusRe,x.plusIm,x.crossRe,x.crossIm,x.phase]
def rems (x : Option (Remnant Float)) : List Float :=
  match x with | some r => [r.mass,r.spin,r.rd,r.damp] | none => []
def remSlopes (x : Option (Remnant (Jet Float))) : List Float :=
  match x with
  | some r => [r.mass.slope,r.spin.slope,r.rd.slope,r.damp.slope]
  | none => []
def liftSource (s ds : Source Float) : Source (Jet Float) :=
  ⟨⟨s.m1,ds.m1⟩,⟨s.m2,ds.m2⟩,⟨s.chi1,ds.chi1⟩,⟨s.chi2,ds.chi2⟩⟩
def liftObs (o : Observer Float) (df dd di dt dp : Float) : Observer (Jet Float) :=
  ⟨⟨o.frequency,df⟩,⟨o.distance,dd⟩,⟨o.inclination,di⟩,⟨o.tc,dt⟩,
   ⟨o.phic,dp⟩,o.referenceHz.map frozen⟩
"""


def qnm_inputs():
    return dict(knot_spins=qnm_data.KNOT_SPINS,
                cyclic_ordinates=qnm_data.ROUNDED_CYCLIC_ORDINATES,
                generated_splines=dict(degree=kerr.DEGREE,
                                       positive=(kerr.KNOTS_220, kerr.COEFFS_220),
                                       negative=(kerr.KNOTS_2M20, kerr.COEFFS_2M20)))


def _rat_array(values):
    def encoding(x):
        f = Fraction(str(x))
        return f"{f.numerator}/{f.denominator}"
    return 'rats ' + json.dumps(','.join(map(encoding, values)))


def _source(values):
    return "⟨" + ",".join(map(str, values)) + "⟩"


def _program():
    data = qnm_inputs()
    observations = ','.join(map(str, (DISTANCE, IOTA, TC, PHIC)))
    s = [_PRELUDE, f"def obs (f : Float) (ref : Option Float) : Observer Float := "
                   f"⟨f,{observations},ref⟩"]
    for label in ("positive", "negative"):
        knots, pairs = data["generated_splines"][label]
        re, im = zip(*pairs)
        s.append(f"def {label} : KerrSpline := ⟨{_rat_array(knots)},"
                 f"{_rat_array(re)},{_rat_array(im)},{kerr.DEGREE}⟩")
    re, im = zip(*data["cyclic_ordinates"])
    s.append(f"def data : QNMData := ⟨{_rat_array(data['knot_spins'])},{_rat_array(re)},"
             f"{_rat_array(im)},some (positive,negative)⟩")
    for i, source in enumerate(SOURCES + HIGH_SPIN):
        s.append(f"def s{i} : Source Float := {_source(source)}")
    s.append("#eval do")
    for field in ("spinEta", "spinLinear", "spinQuadratic", "energyNS", "energyNum", "energyDen"):
        s.append(f'  emit "calibration.{field}" (binary64.calibration.{field}.toList.map (fun x => (q x : Float)))')
    s.append('  for (key,_) in components do IO.println ("ID " ++ key)')
    for name in FITS:
        s.append(f'  row "{name}" .{name}')
    # Fixed QNM inputs isolate waveform algebra from the independent remnant path.
    s += [f"  let rd : Float := {RD}", f"  let damp : Float := {DAMP}"]
    for i in range(len(SOURCES + HIGH_SPIN)):
        s.append(f'  emit "qnm{i}" (rems (remnantQNM data s{i}))')
        if i >= len(SOURCES):
            s.append(f'  emit "qnmTangent{i}" (remSlopes (remnantQNM data '
                     f'(liftSource s{i} ⟨1,0,0,0⟩)))')
            continue
        s += [f"  let c := s{i}.coords",
              f'  emit "coords{i}" [c.eta,c.delta,c.chiS,c.chiA,c.chiPN]',
              f"  let (m,e,spin,h) := remnantCoordinates s{i}",
              f'  emit "remcoords{i}" [m,e,spin,h]',
              f'  emit "remnant{i}" [finalSpin e spin,radiated e h,finalMass m (radiated e h)]',
              f'  emit "ampPN{i}" (amplitudePN c).toList',
              f'  emit "scaleQNM{i}" [qnmTotalMass m (finalMass m (radiated e h)) rd]']
        for name in FITS:
            s.append(f'  emit "fit{i}.{name}" [{name}Fit c.eta c.chiPN]')
        for j, u in enumerate(PHASE_POINTS):
            s += [f"  let u : Float := {u}",
                  f'  emit "pieces{i}.{j}" [amplitudeInspiral c u,'
                  "amplitudeMR u rd damp (gamma1Fit e c.chiPN) (gamma2Fit e c.chiPN) "
                  "(gamma3Fit e c.chiPN),phasePN c u,phaseInspiral c u,phaseIntermediate c u,"
                  "phaseMR c rd damp u]"]
        s.append(f'  emit "gauge{i}" [peakGauge c rd damp]')
    for i, g in enumerate(PEAK_SHAPES):
        s.append(f'  emit "peak{i}" [amplitudePeak rd damp ({g}) 1.17]')
    s += ['  emit "scale" [physicalScale 51 0.0003 2.5e16 0.217]',
          '  emit "adapter" [phaseAdapter 1.3 0.04 29 51 0.003 0.24 none,'
          'phaseAdapter 1.3 0.04 29 51 0.003 0.24 (some (0.025,0.9))]',
          '  emit "polarizations" (strain (polarizations 0.5 1.27 0.71))',
          '  emit "cutoff" (([0.199999,0.2,0.200001] : List Float).map '
          '(fun u => if withinCutoff u then 1 else 0))',
          '  let knots : Array Rat := #[-0.97,-0.64,-0.1,0.42,0.62,0.93]',
          '  let ord : Array Rat := #[0.08,0.14,0.11,0.34,0.38,0.9]',
          '  let queries : List Float := [-0.97,-0.8,-0.1,0.1,0.75,0.93]',
          '  emit "spline" (queries.filterMap (naturalCubic knots ord))',
          '  let schwarzschild : Float × Float := schwarzschildQNM',
          '  emit "schwarzschild" [schwarzschild.1,schwarzschild.2]',
          '  emit "zeroSpinGrid" ((cyclicQNM data (0.0 : Float)).toList.flatMap '
          '(fun (v : Float × Float) => [v.1,v.2]))']
    for kind, ref in enumerate(("none", f"(some {REF})")):
        for f in FREQUENCIES:
            s += [f"  let o := obs {f} {ref}",
                  f'  emit "wave{kind}.{f}" (strain (waveform s0 o rd damp))',
                  f'  emit "full{kind}.{f}" ((intrinsicWaveform data s0 o).toList.flatMap strain)']
    s += [f"  let o := obs 85 (some {REF})", "  let z : Source Float := ⟨0,0,0,0⟩"]
    for i, name in enumerate(HELD_PARAMETERS):
        obs_seeds = " ".join("1" if i == j else "0" for j in range(5))
        src_seed = "⟨s0.m1,s0.m2,0,0⟩" if name == "mass_scale" else "z"
        s.append(f'  emit "held.{name}" (strain (polarizationDerivative '
                 f'(liftSource s0 {src_seed}) (liftObs o {obs_seeds}) rd damp))')
    s += ["  let ratio := s0.m1/s0.m2",
          "  let dq := (s0.m1+s0.m2)/((1+ratio)*(1+ratio))"]
    for name, seed in zip(INTRINSIC_PARAMETERS, ("⟨dq,-dq,0,0⟩", "⟨0,0,1,0⟩", "⟨0,0,0,1⟩")):
        s.append(f'  emit "intrinsic.{name}" ((intrinsicDerivative data (liftSource s0 {seed}) '
                 '(liftObs o 0 0 0 0 0)).toList.flatMap strain)')
    return "\n".join([*s, "end PhenomDProbe", ""])


@dataclass(frozen=True)
class Expectations:
    components: frozenset[str]
    rows: dict[str, tuple[Fraction, ...]]
    values: dict[str, tuple[float, ...]]


def _compile_expectations(program=None):
    source = (FORMAL / PREAMBLE).read_text() + "\n" + (_program() if program is None else program)
    toolchain = (FORMAL / "lean-toolchain").read_text().strip()
    proc = subprocess.run(["elan", "run", toolchain, "lean", "-DwarningAsError=true", "--stdin"], input=source,
                          capture_output=True, text=True, cwd=FORMAL, check=False)
    if proc.returncode:
        diagnostics = "\n".join(line for line in proc.stdout.splitlines()
                                if not line.startswith(("PD ", "ROW ", "ID ")))
        raise RuntimeError("Lean evaluation failed:\n" + proc.stderr + diagnostics[:5000])
    return _parse_expectations(proc.stdout)


def _parse_expectations(output):
    ids, rows, values = set(), {}, {}
    for line in output.splitlines():
        prefix, key, *nums = line.split()
        if ((prefix == "ID" and key in ids) or (prefix == "ROW" and key in rows)
                or (prefix == "PD" and key in values)):
            raise ValueError(f"duplicate Lean {prefix} key: {key}")
        if prefix == "ID":
            ids.add(key)
        elif prefix == "ROW":
            rows[key] = tuple(map(Fraction, nums))
        elif prefix == "PD":
            values[key] = tuple(binary64(int(n)) for n in nums)
        else:
            raise ValueError(f"unexpected Lean output {line[:200]}")
    return Expectations(frozenset(ids), rows, values)


def _vector_payload():
    e = _compile_expectations()
    return {"components": sorted(e.components),
            "printed_rows": {k: list(map(str, v)) for k, v in e.rows.items()},
            **{k: list(v) for k, v in e.values.items()}}


def check_vectors(*, write=False):
    check("phenomd", _vector_payload, write)


@lru_cache(maxsize=1)
def expectations():
    data = read("phenomd")
    components = frozenset(data.pop("components"))
    rows = {k: tuple(map(Fraction, v)) for k, v in data.pop("printed_rows").items()}
    return Expectations(components, rows, {k: tuple(v) for k, v in data.items()})


def _equal(label, actual, expected, rtol=3e-11, atol=0.):
    a, b = tuple(actual), tuple(expected)
    if len(a) != len(b):
        raise AssertionError(f"{label}: {len(a)} outputs, expected {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        if not cmath.isclose(complex(x), complex(y), rel_tol=rtol, abs_tol=atol):
            raise AssertionError(f"{label}[{i}]: actual {x!s}, Lean {y!s}")


def _strain(values):
    a, b, c, d, p = values
    return complex(a, b), complex(c, d), p


def _options(kind):
    return dict(inclination=IOTA, tc=TC, phic=PHIC,
                convention="reference_frequency" if kind else "coalescence",
                f_ref_hz=REF if kind else None)


def check_rows(e):
    """Reject a shared error in either published calibration copy, before fitting."""
    from diffgw_core.phenomd_published_fits import TABLE_V_COEFFS
    from diffgw_reference import imrphenomd_amplitude as amp, imrphenomd_phase as phase
    for module in (amp, phase):
        for name in module.FIT_NAMES:
            for origin, data in (("reference", module.PUBLISHED_ROWS), ("native", TABLE_V_COEFFS)):
                row = tuple(Fraction(str(x)) for x in data[name])
                if row != e.rows[name]:
                    raise AssertionError(f"{name} {origin} differs from the exact printed Lean row")
    if set(FITS) != set(e.rows) or set(FITS) != set(amp.FIT_NAMES) | set(phase.FIT_NAMES):
        raise AssertionError("published calibration row inventory differs")


def fit_proofs(names=FITS):
    """Export actual symbolic polynomials for a universal, kernel-checked identity over ℚ."""
    from diffgw_reference import imrphenomd_amplitude as amp, imrphenomd_phase as phase
    from scripts.lean_waveform_tools import Proof, term

    proofs = []
    for name in names:
        module, family = (amp, "amp") if name in amp.FIT_NAMES else (phase, "phase")
        candidate = term(module.fit_expr(name), {module.ETA: "eta", module.CHI_PN: "chi"})
        theorem = f"PhenomDAuthority.reference_{name}"
        lines = [f"theorem {theorem} (eta chi : Rat) :",
                 f"    {candidate} = PhenomDAuthority.rationalFit .{name} eta chi := by"]
        # Each 'change' must be definitionally equal to the indexed Lean row.
        # These decimal hints only discharge the vector projections. The kernel
        # checks them before the polynomial normalization can use them.
        for i, value in enumerate(module.PUBLISHED_ROWS[name]):
            decimal = format(Decimal(value), "f")
            exact = term(amp.exact(value), {})
            lines.extend([f"  have h{i} : (PhenomDAuthority.printedRow .{name})[({i} : Fin 11)]"
                          f" = ({exact} : Rat) := by",
                          f"    change ({decimal} : Rat) = _", "    grind"])
        projections = ", ".join(f"h{i}" for i in range(11))
        lines += ["  unfold PhenomDAuthority.rationalFit PhenomDAuthority.fitPolynomial",
                  f"  simp only [{projections}]", "  grind"]
        proofs.append(Proof("IMRPhenomD", (f"phenomd.{family}.fit.{name}.v1",), theorem,
                            f"The live {name} polynomial equals Khan Table V and Eq. (31).",
                            "All rational symmetric mass ratios and unscaled reduced spins.",
                            "\n".join(lines)))
    return proofs


def proofs():
    return fit_proofs()


def check_adapters(e):
    from diffgw_reference import imrphenomd_amplitude as amp, imrphenomd_waveform as waveform

    scale = waveform.physical_scale(51, .0003, 2.5e16, .217)
    _equal("physical scale", [scale], e.values["scale"])
    adapters = [waveform.phase_adapter(1.3, .9, .04, .025, 29, 51, .003, .24, choice)
                for choice in ("coalescence", "reference_frequency")]
    _equal("phase adapter", adapters, e.values["adapter"])
    _equal("polarizations", waveform.polarizations(.5, 1.27, .71),
           _strain(e.values["polarizations"])[:2])
    cutoffs = [int(bool(waveform.default_cutoff(amp.exact(x))))
               for x in (.199999, .2, .200001)]
    _equal("cutoff", cutoffs, e.values["cutoff"], rtol=0)
    return {"waveform.physical_scale", "waveform.phase_adapter", "waveform.polarizations",
            "waveform.default_cutoff"}


def check_reference(e):
    from diffgw_core.waveform_definitions.catalog import IMRPHENOMD
    from diffgw_reference import imrphenomd_amplitude as amp, imrphenomd_intrinsic as intrinsic
    from diffgw_reference import imrphenomd_phase as phase, imrphenomd_remnant as remnant
    from diffgw_reference import imrphenomd_waveform as waveform

    check_rows(e)
    checked = check_adapters(e)

    def check(component, actual, expected, **tolerance):
        _equal(component, actual, expected, **tolerance)
        checked.add(component)

    opts = qnm_inputs()
    for i, case in enumerate(SOURCES + HIGH_SPIN):
        source = tuple(map(amp.exact, case))
        observed_remnant = intrinsic.remnant_qnm(*source, **opts)
        check("intrinsic.remnant_qnm", observed_remnant, e.values[f"qnm{i}"])
        if i >= len(SOURCES):
            # Stay on the signed high-spin interpolation or capped branch and
            # difference the independent reference's *values*, holding m2 fixed.
            h = source[0]/10000
            low = intrinsic.remnant_qnm(source[0]-h, *source[1:], **opts)
            high = intrinsic.remnant_qnm(source[0]+h, *source[1:], **opts)
            check("intrinsic.remnant_qnm", [(b-a)/(2*h) for a, b in zip(low, high)],
                  e.values[f"qnmTangent{i}"], rtol=4e-6, atol=2e-12)
            continue
        coords = amp.spin_coordinates(*source)
        check("amp.spin_coordinates", coords, e.values[f"coords{i}"])
        pars = {}
        for module, family in ((amp, "amp"), (phase, "phase")):
            for name in module.FIT_NAMES:
                pars[name] = module.fit_expr(name, coords[0], coords[4])
                check(f"{family}.fit.{name}", [pars[name]], e.values[f"fit{i}.{name}"])
        check("amp.pn", amp.pn_coefficients(*coords[:4]), e.values[f"ampPN{i}"])
        total, eta, spin, norm_spin = remnant.coordinates(*source)
        check("remnant.coordinates", (total, eta, spin, norm_spin), e.values[f"remcoords{i}"])
        raw = remnant.final_spin_expr(eta, spin)
        energy = remnant.radiated_fraction_expr(eta, norm_spin)
        mass = remnant.final_mass_expr(total, energy)
        for label, value, expected in zip(("spin", "energy", "mass"),
                                          (raw, energy, mass), e.values[f"remnant{i}"]):
            check(f"remnant.{label}", [value], [expected])
        check("qnm.total_mass_scaling", [remnant.qnm_total_mass_expr(total, mass, amp.exact(RD))],
              e.values[f"scaleQNM{i}"])
        rd, damp = map(amp.exact, (RD, DAMP))
        gamma = [pars[f"gamma{j}"] for j in range(1, 4)]
        alpha = [pars[f"alpha{j}"] for j in range(2, 6)]
        for j, freq in enumerate(PHASE_POINTS):
            u = amp.exact(freq)
            probes = (
                ("amp.inspiral", amp.inspiral_expr(u, *coords[:4], *(pars[f"rho{k}"] for k in (1, 2, 3)))),
                ("amp.merger_ringdown", amp.merger_ringdown_expr(u, rd, damp, *gamma)),
                ("phase.pn", phase.taylorf2_expr(u, *coords[:4])),
                ("phase.inspiral", phase.inspiral_expr(u, *coords[:4], *(pars[f"sigma{k}"] for k in (1, 2, 3, 4)))),
                ("phase.intermediate", phase.intermediate_shape(u, pars["beta2"], pars["beta3"])/eta),
                ("phase.merger_ringdown", phase.merger_ringdown_shape(u, rd, damp, *alpha)/eta),
            )
            for (component, actual), expected in zip(probes, e.values[f"pieces{i}.{j}"], strict=True):
                check(component, [actual], [expected])
        peak = amp.peak_compatibility(rd, damp, gamma[1], gamma[2])
        slope = phase.peak_gauge_slope(eta=eta, alpha1_raw=pars["alpha1"],
                                     **{f"alpha{j}": pars[f"alpha{j}"] for j in range(2, 6)},
                                     f_peak=peak, f_rd=rd, f_damp=damp)
        check("phase.frontend_gauge", [slope], e.values[f"gauge{i}"])

    for i, g in enumerate(PEAK_SHAPES):
        check("amp.peak", [amp.peak_compatibility(RD, DAMP, g, 1.17)], e.values[f"peak{i}"])
    # Deliberately irregular knots, including both endpoints and interior points.
    knots = (-.97, -.64, -.1, .42, .62, .93)
    ords = (.08, .14, .11, .34, .38, .9)
    probes = (-.97, -.8, -.1, .1, .75, .93)
    check("qnm.natural_cubic_compatibility",
          [remnant.natural_cubic_qnm(knots, ords, u) for u in probes], e.values["spline"])
    # The rounded project ordinates near these two poles have a 1e-7 unit of last place.
    zero_spin = remnant.natural_cubic_qnm(opts["knot_spins"], opts["cyclic_ordinates"], 0.)
    check("qnm.natural_cubic_compatibility", zero_spin, e.values["zeroSpinGrid"])
    check("qnm.natural_cubic_compatibility", zero_spin, e.values["schwarzschild"], rtol=0, atol=5e-8)
    fixed = waveform.compose(*SOURCES[0], DISTANCE, RD, DAMP)
    full = intrinsic.compose(*SOURCES[0], DISTANCE, **opts)
    for kind in (0, 1):
        options = _options(kind)
        for f in FREQUENCIES:
            for model, key, component in ((fixed, "wave", "waveform.polarizations"),
                                          (full, "full", "intrinsic.polarizations")):
                check(component, model.evaluate(f, **options),
                      _strain(e.values[f"{key}{kind}.{f}"]), rtol=5e-10)
    for which in HELD_PARAMETERS:
        check("waveform.polarization_derivatives", fixed.evaluate_derivative(85, which, **_options(1)),
              _strain(e.values[f"held.{which}"])[:2], rtol=8e-9)
    for which in INTRINSIC_PARAMETERS:
        deriv = intrinsic.polarization_derivative(*SOURCES[0], DISTANCE, 85, which, **opts, **_options(1))
        check("intrinsic.derivatives", deriv, _strain(e.values[f"intrinsic.{which}"])[:2], rtol=3e-6)
    result = frozenset(f"phenomd.{name}.v1" for name in checked)
    # These two components have separate algebraic Lean certificates.
    catalog = {c.id for c in IMRPHENOMD.components} - {
        "phenomd.amp.intermediate.v1", "phenomd.phase.joins.v1"}
    if e.components != result or catalog != result:
        raise AssertionError(f"component inventories differ: Lean {e.components ^ result}, catalog {catalog ^ result}")
    return result


@contextmanager
def _jax_x64(jax):
    previous = jax.config.x64_enabled
    try:
        jax.config.update('jax_enable_x64', True)
        yield
    finally:
        jax.config.update('jax_enable_x64', previous)


def check_native(e, backend):
    """Exercise the public dispatcher, the printed fits, and the intrinsic JVP."""
    if backend == "torch":
        import torch
        from torchwave import get_fd_waveform
        from torchwave.approximants.imrphenomd import IMRPhenomD
        context = nullcontext()
        array = partial(torch.as_tensor, dtype=torch.float64)
        jvp = torch.autograd.functional.jvp
    elif backend == "jax":
        import jax
        import jax.numpy as jnp
        from jaxwave import get_fd_waveform
        from jaxwave.approximants.imrphenomd import IMRPhenomD
        context = _jax_x64(jax)
        array = partial(jnp.asarray, dtype=jnp.float64)
        jvp = jax.jvp
    else:
        raise ValueError(f"unknown backend {backend}")
    with context:
        for i in range(len(SOURCES)):
            eta, _, _, _, chi = e.values[f"coords{i}"]
            for name in FITS:
                actual = IMRPhenomD.eval_table_v(name, array(eta), array(chi), calibration="published")
                _equal(f"{backend} {name}", [float(actual)], e.values[f"fit{i}.{name}"])
        for i, source in enumerate(SOURCES + HIGH_SPIN):
            actual = IMRPhenomD.remnant_properties(*map(array, source), calibration="published")
            _equal(f"{backend} remnant {i}", map(float, actual), e.values[f"qnm{i}"], rtol=4e-10)
        m1, m2, chi1, chi2 = SOURCES[0]
        base = dict(approximant="IMRPhenomD", distance=DISTANCE, inclination=IOTA,
                    tc=TC, phic=PHIC, calibration="published")
        for kind in (0, 1):
            hp, hc, psi = get_fd_waveform(
                **base, mass1=m1, mass2=m2, spin1z=chi1, spin2z=chi2,
                sample_frequencies=array(FREQUENCIES), return_phase=True,
                phasing_convention=_options(kind)["convention"], f_ref=REF if kind else None)
            for j, f in enumerate(FREQUENCIES):
                expected = _strain(e.values[f"full{kind}.{f}"])
                _equal(f"{backend} polarizations {kind}.{f}",
                       [complex(hp[j]), complex(hc[j])], expected[:2], rtol=3e-8)
                if expected[0] != 0:  # The native diagnostic phase is defined outside the strain support.
                    _equal(f"{backend} phase {kind}.{f}", [float(psi[j])], expected[2:],
                           rtol=3e-8, atol=2e-8)

        def fn(ratio, spin1, spin2):
            mass2 = (m1 + m2)/(1 + ratio)
            return get_fd_waveform(**base, mass1=ratio*mass2, mass2=mass2,
                                   spin1z=spin1, spin2z=spin2, f_ref=REF,
                                   sample_frequencies=array([85]))
        inputs = tuple(map(array, (m1/m2, chi1, chi2)))
        for i, name in enumerate(INTRINSIC_PARAMETERS):
            direction = tuple(array(float(i == j)) for j in range(3))
            _, tangent = jvp(fn, inputs, direction)
            _equal(f"{backend} derivative {name}", [complex(channel[0]) for channel in tangent],
                   _strain(e.values[f"intrinsic.{name}"])[:2], rtol=5e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", choices=("torch", "jax", "all"),
                        help="also check the named FP64 native dispatcher(s) and intrinsic JVPs")
    args = parser.parse_args()
    expected = expectations()
    checked = check_reference(expected)
    print(f"{len(checked)} published-calibration IMRPhenomD components checked against Lean, including all 19 printed fits", flush=True)
    for backend in (("torch", "jax") if args.native == "all" else (args.native,) if args.native else ()):
        check_native(expected, backend)
        print(f"{backend} public polarizations, 19 fits, remnant/QNM and intrinsic derivatives passed", flush=True)


if __name__ == "__main__":
    main()
