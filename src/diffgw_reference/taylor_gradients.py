"""Evaluate TaylorF2 derivatives exported by Lean, at the caller's precision.

TaylorTestOracle.lean applies ExpressionDerivative to each published component,
including the physical-coordinate conversions, and emits its directional
derivative. Each call below binds the component's input values and directions.
The packaged instruction tables contain all derivative arithmetic.
"""

from functools import cache
from importlib.resources import files
import json
import operator

import mpmath as mp


_SPIN = ("SO3", "SS4", "SO5", "SO5_log", "SO6", "SS6", "SO7", "SS7", "SSS7")
_TIDES = ("T10", "T12", "T13")
_QUADS = ("Q4", "Q6", "Q7_tail", "Q7_cubic")
_PN = ("phi0", "phi2", "phi3", "phi4", "phi5", "phi5_log", "phi6", "phi6_log", "phi7")
_ALIASES = {"inclination": "iota", "quad_monopole1": "C_Q1", "quad_monopole2": "C_Q2"}
_ANGLES = {"iota", "phi0"}
_COORDINATES = _ANGLES | {"f", "f_ref", "mass1", "mass2", "distance", "M_sec", "D_sec", "eta", "delta",
                          "tc", "phic", "chi1", "chi2", "lambda1", "lambda2", "C_Q1", "C_Q2", "e0", "f0_ecc"}
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "neg": operator.neg, "log": mp.log, "exp": mp.exp, "cos": mp.cos, "sin": mp.sin}


@cache
def _kernels():
    resource = files("diffgw_reference").joinpath("taylor_gradient_equations.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def _number(x):
    if isinstance(x, (mp.mpf, mp.mpc)):
        return x
    return mp.mpf(str(x))


def _axes(axes, allowed):
    result = (axes,) if isinstance(axes, str) else tuple(axes)
    for name in result:
        if _ALIASES.get(name, name) not in allowed:
            raise ValueError(f"unknown Taylor derivative coordinate: {name!r}")
    return result


class _Evaluation:
    def __init__(self, parameters, axes):
        self.axes = tuple(_ALIASES.get(axis, axis) for axis in axes)
        self.parameters = {_ALIASES.get(k, k): v for k, v in parameters.items() if v is not None}
        self.zero = (mp.mpf(0),) * len(axes)
        self.constants = {"pi": mp.pi, "gamma": mp.euler, "i": mp.j}

    def input(self, name, default=None):
        value = self.parameters[name] if default is None else self.parameters.get(name, default)
        return _number(value), tuple(mp.mpf(int(axis == name)) for axis in self.axes)

    def constant(self, value):
        return _number(value), self.zero

    def correction_inputs(self, delta):
        return dict(delta=delta, chi1=self.input("chi1", 0), chi2=self.input("chi2", 0),
                    lambda1=self.input("lambda1", 0), lambda2=self.input("lambda2", 0),
                    cq1=self.input("C_Q1", 1), cq2=self.input("C_Q2", 1))

    def call(self, name, **inputs):
        kernel = _kernels()[name]
        instructions = kernel["operations"]

        def run(registers, first, end, axis):
            for instruction in instructions[first:end]:
                if isinstance(instruction, int):
                    out = mp.mpf(instruction)
                elif isinstance(instruction, str):
                    if instruction.startswith("d:"):
                        out = inputs[instruction[2:]][1][axis]
                    elif instruction in self.constants:
                        out = self.constants[instruction]
                    else:
                        out = inputs[instruction][0]
                elif instruction[0] == "pow":
                    _, base, n, d = instruction
                    out = registers[base] ** (n if d == 1 else mp.mpf(n) / d)
                else:
                    op, *args = instruction
                    out = _OPS[op](*(registers[j] for j in args))
                registers.append(out)
            return registers

        v, d = kernel["value"], kernel["direction"]
        primal = run([], 0, v + 1, None)
        tangent = tuple(
            run(primal.copy(), v + 1, d + 1, i)[d]
            if any(arg[1][i] for arg in inputs.values()) else self.zero[i]
            for i in range(len(self.axes))
        )
        return primal[v], tangent


def _coefficient_values(names, parameters, *, dps):
    """Evaluate the coefficient rows exported by TaylorTestOracle for a signed mass difference."""
    with mp.workdps(dps):
        ev = _Evaluation(parameters, ())
        inputs = ev.correction_inputs(ev.input("delta"))
        return {name: ev.call(name, **inputs)[0] for name in names}


def _result(outputs, axes):
    return ({key: obj[0] for key, obj in outputs.items()},
            {key: dict(zip(axes, obj[1], strict=True)) for key, obj in outputs.items()})


def _projection(ev, mode):
    tag = "".join(map(str, mode))
    iota = ev.input("iota", 0)
    half = {key: ev.call(name, inclination=iota) for key, name in (("c", "half_cos"), ("s", "half_sin"))}
    factor = ev.call("angular" + tag, phi0=ev.input("phi0", 0))
    return {key: ev.call("wigner_" + key, weight=ev.call(key + tag, **half), factor=factor)
            for key in ("plus", "cross")}


def angular_weights(mode, *, inclination, phi0, axes=(), dps=80):
    """Return the two complex Wigner weights and their requested derivatives."""
    axes = _axes(axes, _ANGLES)
    with mp.workdps(dps):
        ev = _Evaluation({"iota": inclination, "phi0": phi0}, axes)
        return _result(_projection(ev, mode), axes)


def waveform(parameters, *, family="circular", anchored=False, axes=(), spin=None,
             tides=None, quads=None, mode=None, eccentric_order=6, dps=80):
    """Return (values, jacobian), indexed as jacobian[output][input].

    Supply physical mass1/mass2 in solar masses and distance in Mpc, or
    geometric M_sec/D_sec with eta (circular/eccentric) or signed delta
    (spin/tidal/quad/HM). f, f_ref and f0_ecc are in Hz. At a geometric
    spin-family point eta is derived from delta, including at equal mass.
    Selections contain named PN corrections; None selects all family terms.
    A mode=(ell,m) selects one projected HM mode. The eccentric strain uses
    the explicit f_ref gauge and a separate eccentricity epoch f0_ecc.
    """
    if family not in {"circular", "spin", "tidal", "quad", "hm", "eccentric"}:
        raise ValueError(f"unknown Taylor family: {family}")
    if (family == "hm") != (mode is not None):
        raise ValueError("the HM family requires one (ell,m) mode")
    if family == "eccentric" and not anchored:
        raise ValueError("the eccentric strain requires its explicit f_ref gauge")

    axes = _axes(axes, _COORDINATES)
    with mp.workdps(dps):
        ev = _Evaluation(parameters, axes)
        zero = ev.constant(0)
        if "mass1" in parameters or "mass2" in parameters:
            masses = {n: ev.input(n) for n in ("mass1", "mass2")}
            mass = ev.call("mass_seconds", **masses)
            delta = ev.call("signed_delta", **masses)
            eta = ev.call("symmetric_eta", **masses)
        else:
            mass = ev.input("M_sec")
            delta = ev.input("delta") if family not in {"circular", "eccentric"} else zero
            eta = (ev.input("eta") if family in {"circular", "eccentric"}
                   else ev.call("eta_from_delta", delta=delta))
        distance = (ev.call("distance_seconds", distance=ev.input("distance"))
                    if "distance" in parameters else ev.input("D_sec"))
        freq = ev.input("f")
        ref = ev.input("f_ref") if anchored else None
        tc, phic, iota = (ev.input(key, 0) for key in ("tc", "phic", "iota"))
        pn = {name: ev.call(name, eta=eta) for name in _PN}
        selection = set(_SPIN if spin is None else spin) | set(_TIDES if tides is None else tides) | set(
            _QUADS if quads is None else quads)
        if "SO5" in selection:
            selection.add("SO5_log")
        physical = ev.correction_inputs(delta)
        groups = []
        if family in {"spin", "hm", "tidal", "quad"}:
            groups.append(("aligned_intrinsic", _SPIN))
        if family in {"tidal", "quad"}:
            groups.append(("tidal_intrinsic", _TIDES))
        if family == "quad":
            groups.append(("quadrupole_intrinsic", _QUADS))
        terms = {name: (ev.call(name, **physical) if name in selection else zero)
                 for _, names in groups for name in names}

        def velocity(f):
            return ev.call("velocity", mass=mass, f=f)

        def intrinsic(f):
            v = velocity(f)
            result = ev.call("intrinsic_phase", eta=eta, v=v, **pn)
            for name, _ in groups:
                result = ev.call(name, eta=eta, v=v, background=result, **terms)
            return result

        amp = ev.call("amplitude", mass=mass, distance=distance, eta=eta, f=freq)
        f_phase, r_phase = freq, ref
        if mode is not None:
            harmonic = ev.constant(mode[1])
            f_phase = ev.call("harmonic_frequency", f=freq, m=harmonic)
            r_phase = ev.call("harmonic_frequency", f=ref, m=harmonic) if anchored else None
        phase = ev.call("reference_phase" if anchored else "coalescence_phase",
                        intrinsic=intrinsic(f_phase), atReference=intrinsic(r_phase) if anchored else zero,
                        f=f_phase, tc=tc, phic=phic)
        if mode is not None:
            phase = ev.call("mode_phase", m=harmonic, phase22=phase)
            roots = {f"r{n}": ev.call(f"root{n}") for n in (2, 3, 5, 7)}
            ratio = ev.call(f"ratio{mode[0]}{mode[1]}", v=velocity(freq), delta=delta, **roots)
            amp = ev.call("mode_amplitude", amplitude22=amp, ratio=ratio)
            weights = _projection(ev, mode)
            args = dict(amplitude=amp, phase=phase, plusWeight=weights["plus"], crossWeight=weights["cross"])
            hp, hc = (ev.call(key, **args) for key in ("mode_plus", "mode_cross"))
        else:
            if family == "eccentric":
                args = dict(eta=eta, e0=ev.input("e0"), v0=velocity(ev.input("f0_ecc")))
                at_f, at_r = (ev.call(f"ecc_phase_{eccentric_order}", v=velocity(f), **args) for f in (freq, ref))
                shift = ev.call("anchored_intrinsic", intrinsic=at_f, atReference=at_r)
                phase = ev.call("phase_sum", base=phase, correction=shift)
            hp, hc = (ev.call(name, amplitude=amp, phase=phase, inclination=iota) for name in ("plus", "cross"))
        return _result({"amplitude": amp, "phase": phase, "h_plus": hp, "h_cross": hc}, axes)
