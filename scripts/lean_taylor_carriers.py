"""Evaluate the closed Lean Taylor carriers against the scalar reference and native FP64 strain.

Run PYTHONPATH=src python -m scripts.lean_taylor_carriers --native all using the
checked-in Lean outputs. Use --check-vectors or --write-vectors to run Lean.
PhysicalTaylorAuthority.lean supplies the phase and both complex polarizations.
Only physical binary/observer inputs and named corrections enter Lean. Its field
operations are rational; positive fractional powers, logarithms and trigonometry
are evaluated in binary64. The Fourier-minus strain uses real quadratures. The
comparison uses raw phases and complex strain, with no fitted time or phase shift.
The scalar baseline consumes selected exported expressions; each native backend
computes its own strain from binary parameters. Independent source and theorem
locators are recorded in formal/PhysicalTaylorAuthority.lean, TaylorF2Family.lean,
and the model specifications under docs/math/.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from importlib import import_module
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from diffgw_core.constants import C_SI, MPC_SI, MSUN_SEC


FORMAL = Path(__file__).resolve().parents[1] / "formal"
MODES = ((2, 2), (2, 1), (3, 1), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4))
FAMILIES = {
    "circular": "taylorf2",
    "blackHole": "taylorf2_aligned_spin",
    "tides": "taylorf2_tidal",
    "quadrupole": "taylorf2_spin_quadrupole",
    "hm": "taylorf2_hm",
    "ecc": "taylorf2_eccentric",
}
PREFIX = {"circular": "ns", "blackHole": "spin", "tides": "tidal", "quadrupole": "quad"}
REF_HZ, E0, EPOCH_HZ = 51, 0.072, 27
QUADRATURES = ("plusRe", "plusIm", "crossRe", "crossIm")


@dataclass(frozen=True)
class Source:
    m1: float
    m2: float
    chi1: float
    chi2: float
    lambda1: float
    lambda2: float
    cq1: float
    cq2: float
    distance: float
    inclination: float
    azimuth: float
    tc: float
    phic: float

    @property
    def mass(self):
        return (rational(self.m1) + rational(self.m2)) * rational(MSUN_SEC)

    @property
    def delta(self):
        m1, m2 = rational(self.m1), rational(self.m2)
        return (m1 - m2) / (m1 + m2)

    @property
    def distance_seconds(self):
        return rational(self.distance) * rational(MPC_SI) / rational(C_SI)


def rational(x):
    return Fraction(str(x))


STAR = Source(1.8, 1.25, 0.29, -0.17, 187, 731, 3.1, 7.2, 104, 0.93, 0.41, -0.0041, 0.37)
HOLE = Source(14.5, 6.75, -0.39, 0.24, 0, 0, 1, 1, 327, 2.07, -0.53, 0.007, -0.31)


@dataclass(frozen=True)
class Profile:
    name: str
    spin: tuple[str, ...]
    tide: tuple[str, ...]
    quad: tuple[str, ...]
    # A reference-only selection need not have a native integer selector.
    orders: tuple[int, int] | None


FULL = Profile("full", ("SO3", "SS4", "SO5", "SO6", "SS6", "SO7", "SS7", "SSS7"),
               ("T10", "T12", "T13"), ("Q4", "Q6", "Q7_tail", "Q7_cubic"), (8, 13))
LOW = Profile("low", ("SO3", "SS4"), ("T10",), ("Q4",), (4, 10))
MIXED = Profile("mixed", ("SS6", "SSS7"), ("T12",), ("Q7_cubic",), None)


@dataclass(frozen=True)
class Case:
    family: str
    source: Source
    frequency: int
    ref: int | None
    profile: Profile = FULL
    modes: tuple[tuple[int, int], ...] = ()

    @property
    def label(self):
        modes = "".join(f"-{l}{m}" for l, m in self.modes)
        return f"{self.family}/{self.profile.name}/{self.frequency}/{self.ref}{modes}"


def cases():
    for ref in (None, REF_HZ):
        yield Case("circular", STAR, 147, ref)
        for family in ("blackHole", "tides", "quadrupole"):
            source, f = (HOLE, 73) if family == "blackHole" else (STAR, 147)
            for profile in (FULL, LOW):
                yield Case(family, source, f, ref, profile)
        yield Case("quadrupole", STAR, 147, ref, MIXED)
        # A single harmonic has an identifiable phase. The complete and mixed
        # sums exercise the list selection as well as interference between modes.
        for modes in [*((mode,) for mode in MODES), MODES, ((2, 1), (3, 3), (4, 2))]:
            yield Case("hm", HOLE, 73, ref, FULL if ref is None else LOW, modes)
    for f in (REF_HZ, 147):
        yield Case("ecc", STAR, f, REF_HZ)


# Scientific operations on the real field Rat. Mantissa scaling is necessary:
# unreduced Float.ofNat numerator/denominator can overflow on composed phases.
PRELUDE = r"""
import PhysicalTaylorAuthority
open PhysicalTaylorAuthority

def binary (q : Rat) : Float := Id.run do
  if q == 0 then return 0
  let n := q.num.natAbs
  let k : Int := 60 + (q.den.log2 : Int) - n.log2
  let mantissa := (n <<< k.toNat) / (q.den <<< (-k).toNat)
  let y := (Float.ofNat mantissa).scaleB (-k)
  return if q < 0 then -y else y

def exactBinary (f : Float) : Rat := Id.run do
  if !f.isFinite then panic! "Taylor analytic function produced a nonfinite value"
  let (m,e) := f.frExp
  let n : Rat := ((m.abs.scaleB 53).toUInt64.toNat : Nat)
  let value := n*(2^(e-53).toNat : Rat)/(2^(53-e).toNat : Rat)
  return if f < 0 then -value else value

def trans (g : Float → Float) (q : Rat) := exactBinary (g (binary q))
def realOps : Analytic Rat where
  π := 3.141592653589793238462643383279502884
  γ := 0.577215664901532860606512090082402431
  i := 0 -- the real-quadrature declarations never request the imaginary unit
  pow x n d := trans (fun f => f.pow (Float.ofInt n / Float.ofNat d)) x
  cos := trans Float.cos
  sin := trans Float.sin
  exp _ := panic! "complex exponentials must use their explicit real quadratures"
  log := trans Float.log
  floor x := x.floor

def output (key : String) (scalars : List Rat) (h : Polarizations Rat) : IO Unit := do
  let values := scalars ++ [h.1.1,h.1.2,h.2.1,h.2.2]
  IO.println ("TF2 " ++ key ++ " " ++ String.intercalate " "
    (values.map fun x => toString x.num ++ "/" ++ toString x.den))
"""


def lean_number(x):
    q = rational(x)
    return f"({q.numerator}/{q.denominator})"


def lean_source(s):
    binary = [s.delta, s.mass, s.chi1, s.chi2, s.lambda1, s.lambda2, s.cq1, s.cq2]
    observer = [s.distance_seconds, s.inclination, s.azimuth, s.tc, s.phic]
    return "⟨⟨" + ",".join(map(lean_number, binary)) + "⟩," + ",".join(map(lean_number, observer)) + "⟩"


def lean_program(selected):
    lines = [PRELUDE]
    sources = list(dict.fromkeys(c.source for c in selected))
    for i, s in enumerate(sources):
        lines.append(f"def src{i} : Source Rat := {lean_source(s)}")
    for profile in dict.fromkeys(c.profile for c in selected):
        enabled = json.dumps(profile.spin + profile.tide + profile.quad)
        lines.append(f"def {profile.name} (name : String) := ({enabled} : List String).contains name")
    lines.append("#eval do")
    for i, case in enumerate(selected):
        s, on, f = f"src{sources.index(case.source)}", case.profile.name, case.frequency
        ref = "none" if case.ref is None else f"(some {case.ref})"
        if case.family == "hm":
            modes = "[" + ",".join(f"({l},{m})" for l, m in case.modes) + "]"
            scalars = ([f"harmonicPhase realOps {s} {on} {case.modes[0][1]} {f} {ref}"]
                       if len(case.modes) == 1 else [])
            strain = f"higherModes realOps {s} {on} {f} {ref} {modes}"
        elif case.family == "ecc":
            args = f"realOps {s} {lean_number(E0)} {EPOCH_HZ} {f} {case.ref}"
            correction = f"eccentricReference {args} 6"
            scalars = [correction, f"nsReference realOps {s} {on} {f} {case.ref} + {correction}"]
            strain = f"eccentricStrain {args}"
        else:
            name = PREFIX[case.family]
            v = f"(realOps.pow (realOps.π*{s}.binary.mass*{f}) 1 3)"
            eta = f"((1-{s}.binary.delta^2)/4)"
            intrinsic = (f"circularPhase realOps {v} {eta}" if case.family == "circular" else
                         f"{name}Intrinsic realOps {s}.binary {on} {v}")
            gauge = (f"{name}Coalescence realOps {s} {on} {f}" if case.ref is None else
                     f"{name}Reference realOps {s} {on} {f} {case.ref}")
            scalars = [intrinsic, gauge]
            if case.family == "circular":
                scalars.append(f"circularPaperPhase realOps {v} {eta}")
            strain = f"{name}Strain realOps {s} {on} {f} {ref}"
        lines.append(f'  output "{i}" [{",".join(scalars)}] ({strain})')
    return "\n".join(lines) + "\n"


VECTORS = FORMAL.parent / "tests/data/lean_taylor_carriers.json"
GRADIENTS = FORMAL.parent / "src/diffgw_reference/taylor_gradient_equations.json"


def _tape(expressions):
    """Share identical Lean subexpressions without changing any arithmetic."""
    indices, operations = {}, []

    def intern(expr):
        if isinstance(expr, list):
            op, *args = expr
            node = ((op, intern(args[0]), *args[1:]) if op == "pow"
                    else (op, *(intern(arg) for arg in args)))
        else:
            node = expr
        if node not in indices:
            indices[node] = len(operations)
            operations.append(node)
        return indices[node]

    value, direction = map(intern, expressions)
    return {"value": value, "direction": direction, "operations": operations}


def _checked_tape(name, expressions):
    """Recover both Lean trees from the instructions consumed by the Python evaluator."""
    tape = _tape(expressions)
    registers = []

    def read(index):
        if type(index) is not int or not 0 <= index < len(registers):
            raise ValueError(f"{name}: invalid Taylor instruction reference {index!r}")
        return registers[index]

    for instruction in tape["operations"]:
        tree = instruction
        if isinstance(instruction, (list, tuple)):
            op, *args = instruction
            if op == "pow":
                base, numerator, denominator = args
                tree = [op, read(base), numerator, denominator]
            else:
                tree = [op, *(read(i) for i in args)]
        registers.append(tree)
    for field, source in zip(("value", "direction"), expressions, strict=True):
        if read(tape[field]) != source:
            raise ValueError(f"{name}: packed {field} differs from its Lean expression")
    return tape


def _run_lean(selected, formal, equations=False):
    with TemporaryDirectory(prefix="diffgw-taylor-") as tmp:
        staging = Path(tmp)
        for path in (*formal.glob("*.lean"), formal / "lakefile.toml", formal / "lean-toolchain"):
            shutil.copyfile(path, staging / path.name)
        lake = ["elan", "run", (formal / "lean-toolchain").read_text().strip(), "lake"]
        targets = ["+PhysicalTaylorAuthority"]
        if equations:
            targets.extend(["+ExpressionDerivative", "+SourceCompositions", "+TaylorCoefficientRows", "+TaylorModeRows", "+TaylorQuadRows"])
        subprocess.run([*lake, "build", *targets], cwd=staging, check=True,
                       stdout=subprocess.DEVNULL)
        result = subprocess.run([*lake, "env", "lean", "-DwarningAsError=true", "--stdin"],
                                input=lean_program(selected), cwd=staging, text=True, capture_output=True)
        if result.returncode or result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
        trees = {}
        gradients = {}
        if equations:
            emitted = subprocess.check_output([*lake, "env", "lean", "-DwarningAsError=true",
                                               "TaylorTestOracle.lean"], cwd=staging, text=True)
            for line in emitted.splitlines():
                tag, name, body = line.split(" ", 2)
                target = {"TF2": trees, "TF2G": gradients}.get(tag)
                if target is None or name in target:
                    raise ValueError(f"unexpected Taylor equation: {line[:100]}")
                expression = json.loads(body)
                target[name] = _checked_tape(name, expression) if tag == "TF2G" else expression
    records = {}
    for line in result.stdout.splitlines():
        tag, case, *values = line.split()
        if tag != "TF2" or int(case) in records:
            raise ValueError(f"unexpected Lean output: {line[:120]}")
        records[int(case)] = tuple(float(Fraction(q)) for q in values)
    if set(records) != set(range(len(selected))):
        raise ValueError("Lean returned an incomplete set of carrier evaluations")
    return tuple(records[i] for i in range(len(selected))), trees, gradients


def lean_values(selected, formal=FORMAL):
    return _run_lean(selected, formal)[0]


def stored_values(selected):
    data = json.loads(VECTORS.read_text())["values"]
    return tuple(tuple(data[case.label][field] for field in fields(case)) for case in selected)


def check_vectors(*, write=False):
    """Regenerate expectation trees and closed carrier outputs with the pinned Lean."""
    selected = tuple(cases())
    values, trees, gradients = _run_lean(selected, FORMAL, equations=True)
    rows = {c.label: dict(zip(fields(c), row, strict=True)) for c, row in zip(selected, values, strict=True)}
    data = {"source": "formal/PhysicalTaylorAuthority.lean + formal/TaylorTestOracle.lean",
            "equations": trees, "values": rows}
    # A line per named function keeps source and derivative changes reviewable.
    gradient_data = "{\n" + ",\n".join(
        "  " + json.dumps(name) + ":" + json.dumps(gradient, separators=(",", ":"))
        for name, gradient in sorted(gradients.items())
    ) + "\n}\n"
    if write:
        VECTORS.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
        GRADIENTS.write_text(gradient_data)
    else:
        if GRADIENTS.read_text() != gradient_data:
            raise AssertionError("stale Lean Taylor derivatives; run with --write-vectors")
        stored = json.loads(VECTORS.read_text())
        if stored["equations"] != trees or stored["values"].keys() != rows.keys() or stored["source"] != data["source"]:
            raise AssertionError("stale Lean Taylor oracle; run with --write-vectors")
        for case in selected:
            actual, expected = rows[case.label], stored["values"][case.label]
            if actual.keys() != expected.keys():
                raise AssertionError(f"missing Taylor vector field for {case.label}")
            # The elementary real functions use the toolchain host's libm.
            compare(case, expected, actual, "regenerated Lean")
    return len(trees), len(rows)


def fields(c):
    if c.family == "hm":
        scalars = ("mode_phase",) if len(c.modes) == 1 else ()
    elif c.family == "ecc":
        scalars = ("eccentric_correction", "phase")
    else:
        scalars = ("intrinsic", "phase", "paper_phase") if c.family == "circular" else ("intrinsic", "phase")
    return scalars + QUADRATURES


def flatten(hp, hc):
    p, c = complex(hp), complex(hc)
    return p.real, p.imag, c.real, c.imag


@cache
def restricted_expressions(module, family, anchored, profile):
    opts = {}
    if family == "blackHole":
        opts.update(terms=profile.spin)
    elif family in ("tides", "quadrupole"):
        opts.update(spin_terms=profile.spin, tidal_terms=profile.tide)
        if family == "quadrupole":
            opts.update(quad_terms=profile.quad)
    return module.phase_expr(**opts), module.waveform_expr(reference_frequency=anchored, **opts)


@cache
def hm_expressions(hm, modes, anchored, terms):
    if len(modes) == 1:
        return hm.mode_expr(*modes[0], reference_frequency=anchored, terms=terms)
    return hm.waveform_expr(modes=modes, reference_frequency=anchored, terms=terms)


def scalar_values(c):
    import sympy as sp
    from diffgw_reference import taylorf2 as ns

    module = import_module(f"diffgw_reference.{FAMILIES[c.family]}")
    s = c.source
    mass, distance, delta = map(sp.Rational, (s.mass, s.distance_seconds, s.delta))
    eta = (1 - delta**2) / 4
    v = (sp.pi * mass * c.frequency)**sp.Rational(1, 3)
    bound = {ns.F: c.frequency, ns.M_SEC: mass, ns.D_SEC: distance, ns.ETA: eta, ns.V: v,
             ns.TC: s.tc, ns.PHIC: s.phic, ns.IOTA: s.inclination}
    if c.ref is not None:
        bound[ns.F_REF] = c.ref
    if c.family == "ecc":
        result = module.evaluate_waveform(
            frequency=c.frequency, mass_seconds=mass, eta=eta, distance_seconds=distance,
            e0=E0, f0_ecc=EPOCH_HZ, f_ref=c.ref, inclination=s.inclination, phic=s.phic, tc=s.tc,
        )
        corrections = (module.anchored_phase(c.frequency, s.m1, s.m2, E0, EPOCH_HZ, c.ref), result["phase"])
        return tuple(map(float, corrections)) + flatten(result["h_plus"], result["h_cross"])
    if c.family != "circular":
        bound.update({module.DELTA: delta, module.CHI1: s.chi1, module.CHI2: s.chi2})
    if c.family == "hm":
        bound[module.PHI0] = s.azimuth
        wave = hm_expressions(module, c.modes, c.ref is not None, c.profile.spin)
        scalars = (wave["phase"],) if len(c.modes) == 1 else ()
    else:
        if c.family in ("tides", "quadrupole"):
            bound.update({module.LAMBDA1: s.lambda1, module.LAMBDA2: s.lambda2})
        if c.family == "quadrupole":
            bound.update({module.CQ1: s.cq1, module.CQ2: s.cq2})
        intrinsic, wave = restricted_expressions(module, c.family, c.ref is not None, c.profile)
        scalars = (intrinsic, wave["phase"])
        if c.family == "circular":
            scalars += (ns.paper_phase_expr(),)
    def evaluate(expr):
        return module.evaluate(expr, {k: value for k, value in bound.items() if k in expr.free_symbols})
    return tuple(float(evaluate(expr)) for expr in scalars) + flatten(evaluate(wave["h_plus"]), evaluate(wave["h_cross"]))


@contextmanager
def native_api(backend):
    if backend == "torch":
        import torch
        from torchwave.approximants.taylorf2 import TaylorF2
        yield TaylorF2, lambda x: torch.as_tensor(x, dtype=torch.float64, device="cpu")
    else:
        import jax
        import jax.numpy as jnp
        from jaxwave.approximants.taylorf2 import TaylorF2
        previous = jax.config.x64_enabled
        try:
            jax.config.update("jax_enable_x64", True)
            with jax.default_device(jax.devices("cpu")[0]):
                yield TaylorF2, lambda x: jnp.asarray(x, dtype=jnp.float64)
        finally:
            jax.config.update("jax_enable_x64", previous)


def native_values(c, backend, base, array):
    from diffgw import get_fd_waveform

    s = c.source
    so, to = c.profile.orders
    binary = dict(mass1=array(s.m1), mass2=array(s.m2), chi1=array(s.chi1), chi2=array(s.chi2))
    if c.family in ("circular", "ecc"):
        binary.update(chi1=array(0), chi2=array(0))
    opts = dict(spin_order=so)
    if c.family in ("tides", "quadrupole"):
        binary.update(lambda1=array(s.lambda1), lambda2=array(s.lambda2))
        opts.update(tidal_order=to)
    if c.family == "quadrupole":
        binary.update(quad_monopole1=array(s.cq1), quad_monopole2=array(s.cq2))
    f = array([c.frequency])
    observer = dict(tc=array(s.tc), phic=array(s.phic), f_ref=array(c.ref) if c.ref is not None else None)
    approx = "TaylorF2"
    phases = {}
    if c.family == "hm":
        approx = "TaylorF2_HM"
        opts.update(modes=c.modes, phi0=array(s.azimuth))
    elif c.family == "ecc":
        approx = "TaylorF2_Eccentric"
        opts.update(e0=array(E0), f0_ecc=array(EPOCH_HZ), ecc_order=6, include_amplitude_correction=False)
    else:
        phase = base.evaluate_phase(f=f, **binary, **observer, **opts)
        phases["phase"] = float(phase.reshape(-1)[0])
    plus, cross = get_fd_waveform(approx, backend=backend, sample_frequencies=f, **binary, **observer,
                                  **opts, distance=array(s.distance), inclination=array(s.inclination),
                                  f_isco_cutoff=False)
    return {**phases, **dict(zip(QUADRATURES, flatten(plus.reshape(-1)[0], cross.reshape(-1)[0]), strict=True))}


def compare(c, expected, actual, label):
    # Normalize each complex polarization by its own magnitude so weak harmonics
    # receive the same relative test as the dominant mode. Test unwrapped radians.
    for key, value in actual.items():
        if key in QUADRATURES:
            re, im = ("plusRe", "plusIm") if key.startswith("plus") else ("crossRe", "crossIm")
            tolerance = 2e-10 * math.hypot(expected[re], expected[im])
        else:
            tolerance = 1e-10
        if not math.isfinite(value) or not math.isfinite(expected[key]) or abs(expected[key] - value) > tolerance:
            raise AssertionError(f"{label} {c.label} {key}: {value:.15g} vs Lean {expected[key]:.15g} (tol {tolerance:.3g})")


def check(selected, expected, backends=()):
    count = 0
    for c, row in zip(selected, expected, strict=True):
        values = dict(zip(fields(c), row, strict=True))
        compare(c, values, dict(zip(fields(c), scalar_values(c), strict=True)), "scalar")
        count += len(values)
    for backend in backends:
        with native_api(backend) as (base, array):
            for c, row in zip(selected, expected, strict=True):
                if c.profile.orders is None:
                    continue
                actual = native_values(c, backend, base, array)
                compare(c, dict(zip(fields(c), row, strict=True)), actual, backend)
                count += len(actual)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", choices=("torch", "jax", "all"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write-vectors", action="store_true", help="regenerate checked-in expectations with Lean")
    group.add_argument("--check-vectors", action="store_true", help="compare the checked-in expectations with Lean")
    args = parser.parse_args()
    if args.write_vectors or args.check_vectors:
        print("Lean Taylor equations and case counts:", check_vectors(write=args.write_vectors))
        return
    selected = tuple(cases())
    backends = ("torch", "jax") if args.native == "all" else (args.native,) if args.native else ()
    count = check(selected, stored_values(selected), backends)
    print(f"{count} Taylor phase and polarization comparisons across {len(selected)} input and selection cases.")


if __name__ == "__main__":
    main()
