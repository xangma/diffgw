"""Bind radiation and propagation identities to the executable scalar references."""

import sympy as sp

from diffgw_reference import (
    continuous_wave_phase_response as cw,
    continuous_wave_quadrupole as cw_quadrupole,
    emri_newtonian_quadrupole as emri,
    emri_peters_flux as peters,
    kerr_ringdown as kerr,
    memory_dominant_22 as memory,
    ppe_equations as ppe,
)
from scripts.lean_waveform_tools import Proof, term


PREAMBLE = "Radiation.lean"


def _theorem(model, components, name, scope, domain, arguments, goal, tactic):
    name = f"Radiation.{name}"
    declaration = f"""
theorem {name} {{K : Type}} [Field K] [IsCharP K 0] {arguments} :
    {goal} := by
  {tactic}
"""
    return Proof(model, components, name, scope, domain, declaration)


def _kerr():
    m, d, e, w, decay, pi = sp.symbols("m d e w decay pi", positive=True)
    variables = {v: str(v) for v in (m, d, e, w, decay, pi)}
    squared = kerr._mode_amplitude(m, d, e, w, decay, pi, sp.sqrt)**2
    yield _theorem(
        "KerrRingdown220Direct", (kerr.COMPONENT_IDS["energy_amplitude"],), "finiteQEnergy",
        "Squared single-mode amplitude integrates to the supplied energy fraction.",
        "Positive distance and damping, with a unit angular norm, before the pair rescaling.",
        "(m d e w decay pi : K) (hd : d ≠ 0) (hl : decay ≠ 0) (hq : decay^2 + w^2 ≠ 0)",
        f"Radiation.modeEnergy ({term(squared, variables)}) d decay w pi e m",
        "unfold Radiation.modeEnergy\n  grind",
    )
    z, zb, i, freq = sp.symbols("z zb i freq")
    response = kerr._real_mode_response(z, zb, decay, freq, w, i)
    variables.update({v: str(v) for v in (z, zb, i, freq)})
    yield _theorem(
        "KerrRingdown220Direct", (kerr.COMPONENT_IDS["causal_td_fd"],), "causalPoles",
        "The two Fourier poles reconstruct the real damped oscillator transfer function.",
        "Nonzero pole denominators with supplied conjugate angular projections, unit amplitude and zero onset.",
        "(z zb decay freq w i : K) (hi : i^2 = -1) "
        "(hl : decay + i*(freq-w) ≠ 0) (hr : decay + i*(freq+w) ≠ 0)",
        f"Radiation.oscillatorResponse ({term(response, variables)}) (decay+i*freq) w i z zb",
        "unfold Radiation.oscillatorResponse\n  grind",
    )


def _continuous_wave():
    f, eps, distance, inertia, pi = sp.symbols("f eps d inertia pi")
    amplitude = cw_quadrupole._amplitude(
        f/2, eps, distance, inertia, pi, sp.Rational(cw_quadrupole.G_SI), sp.Integer(cw_quadrupole.C_SI),
    )
    atoms = {v: str(v) for v in (f, eps, distance, inertia, pi)}
    yield _theorem(
        "ContinuousWaveH1Direct", ("cw.direct_h1.amplitude.v1",), "triaxialAmplitudeSI",
        "The intrinsic 2f amplitude agrees with the difference of principal moments in JKS Eqs. (23–24).",
        "Principal-axis rotator, supplied GW frequency twice the rotation frequency, positive SI distance.",
        "(f eps d inertia pi : K) (hd : d ≠ 0)",
        f"Radiation.triaxialAmplitude ({term(amplitude, atoms)}) f d (inertia*eps) pi",
        "unfold Radiation.triaxialAmplitude Radiation.triaxialNumerator Radiation.lightSpeed Radiation.gravitationalConstant\n  grind",
    )
    t, tau, f, fd, fdd, phi, pi = sp.symbols("t tau f fd fdd phi pi")
    phase = cw._roemer_phase(t, tau, f, fd, fdd, phi, pi)
    atoms = {v: str(v) for v in (t, tau, f, fd, fdd, phi, pi)}
    yield _theorem(
        "ContinuousWaveH1Direct", ("cw.direct_h1.delay_phase.v1", "cw.direct_h1.spindown.v1"), "roemerTaylorRemainder",
        "The first-order Roemer phase has the exact remainder of the delayed cubic phase.",
        "Supplied delay, two frequency derivatives and a GW phase origin. This identity compares the two phase laws.",
        "(t tau f fd fdd phi pi : K)",
        f"Radiation.firstOrderDelay ({term(phase, atoms)}) t tau f fd fdd phi pi",
        "have h := Radiation.jksPhase_remainder t tau f fd fdd phi pi\n"
        "  unfold Radiation.jksPhase Radiation.cycles at h\n  grind",
    )
    h, c, cp, ss, fp, fx = sp.symbols("h c cp ss fp fx")
    projected = cw._project_2f(h, c, cp, ss, fp, fx)
    yield _theorem(
        "ContinuousWaveH1Direct", ("cw.direct_h1.strain.v1",), "detectorHelicities",
        "The detector strain equals the sum of the two circular polarization responses.",
        "Arbitrary supplied beam patterns, phase quadratures and inclination cosine.",
        "(h c cp ss fp fx : K)",
        f"Radiation.helicityResponse ({term(projected, {v: str(v) for v in (h,c,cp,ss,fp,fx)})}) "
        "h c fp fx cp ss", "unfold Radiation.helicityResponse\n  grind",
    )


def _memory():
    r = sp.Symbol("r", positive=True)
    coefficient = memory._h20_coefficient(30/r**2, sp.sqrt)
    yield _theorem(
        "MemoryWaveform22Direct", (memory.COMPONENT_IDS["dominant_pair"],), "memory20Normalization",
        "The h20 flux coefficient equals the angular projection of Favata's full plus pattern.",
        "Unit-normalized spin-weighted spherical harmonics. The positive root r equals sqrt(30/π).",
        "(r : K)", f"Radiation.memory20Projection ({term(coefficient, {r: 'r'})}) r",
        "unfold Radiation.memory20Projection\n  grind",
    )
    flux, d, x, pi, c = sp.symbols("flux d x pi c")
    projected = memory._plus_from_flux(flux, d, x, pi, c)
    yield _theorem(
        "MemoryWaveform22Direct", (memory.COMPONENT_IDS["dominant_pair"],), "evenMemoryModes",
        "The dominant-pair plus pattern has the quadrupole and hexadecapole weights of Favata Eq. (21).",
        "Equatorial mirror partner, supplied integrated flux, nonzero light speed and pi.",
        "(flux d x pi c : K) (hp : pi ≠ 0) (hc : c ≠ 0)",
        f"Radiation.memoryMultipoles ({term(projected, {v: str(v) for v in (flux,d,x,pi,c)})}) "
        "d flux x pi c", "unfold Radiation.memoryMultipoles\n  grind",
    )
    left, right, a, b = sp.symbols("left right a b")
    # Secants of a*x²+b*x+c on the intervals [-left,0] and [0,right].
    slope = memory._interior_slope(left, right, b-a*left, b+a*right)
    yield _theorem(
        "MemoryWaveform22Direct", (memory.COMPONENT_IDS["sampled_flux"],), "unequalGridDerivative",
        "The interior flux stencil differentiates every quadratic exactly.",
        "A scalar component of a mode sampled on unequal adjacent positive time intervals.",
        "(left right a b : K) (hs : left+right ≠ 0)",
        f"({term(slope, {v: str(v) for v in (left,right,a,b)})}) = b", "grind",
    )


def _emri():
    e = peters.E
    low, high = sp.symbols("low high")
    # For 0≤e<1 the positive roots (1±e)^(1/2) can be named independently.
    # The theorem enforces their squares; it performs the remaining algebra.
    roots = {base**(sp.Rational(k, 2)): symbol**k
             for symbol, base in ((low, 1-e), (high, 1+e)) for k in (1, 3)}
    atoms = {peters.M: "m", peters.MU: "mu", peters.P: "p", e: "e", low: "low", high: "high"}
    dp = term(peters.semilatus_rectum_rate_expr().xreplace(roots), atoms)
    de = term(peters.eccentricity_rate_p_expr().xreplace(roots), atoms)
    model = "emri.newtonian_eccentric_quadrupole.v1"
    yield _theorem(
        model, (emri.COMPONENT_IDS["orbit"],), "petersRates",
        "The semilatus-rectum and eccentricity rates satisfy Peters' two secular flux laws.",
        "Leading extreme-mass-ratio flux, positive mass and p, 0 ≤ eccentricity < 1.",
        "(m mu p e low high : K) (hm : m ≠ 0) (hp : p ≠ 0) "
        "(hl : low^2 = 1-e) (hh : high^2 = 1+e)",
        f"Radiation.petersChangeOfVariable ({dp}) ({de}) m mu p e (low*high)",
        "have hm2 : m^2 ≠ 0 := fun h => hm (Field.of_pow_eq_zero m 2 h)\n"
        "  have hp3 : p^3 ≠ 0 := fun h => hp (Field.of_pow_eq_zero p 3 h)\n"
        "  have hp4 : p^4 ≠ 0 := fun h => hp (Field.of_pow_eq_zero p 4 h)\n"
        "  unfold Radiation.petersChangeOfVariable\n  constructor <;> grind",
    )
    atoms = {emri.u: "u", emri.distance: "d", emri.amp: "amp",
             sp.cos(2*emri.phi): "cp", sp.sin(2*emri.phi): "ss",
             sp.cos(2*emri.gamma): "cg", sp.sin(2*emri.gamma): "sg"}
    hp, hc = (term(expr.subs({emri.e: 0, emri.n: 2}), atoms) for expr in (emri.plus_n, emri.cross_n))
    yield _theorem(
        model, (emri.COMPONENT_IDS["harmonics"], emri.COMPONENT_IDS["observer"]), "circularEMRI",
        "The circular second harmonic gives both polarizations of the rotated Newtonian quadrupole.",
        "n=2, e=0 and nonzero distance, using the Bessel values at zero and supplied angular quadratures.",
        "(amp u d cp ss cg sg : K) (hd : d ≠ 0)",
        f"Radiation.circularQuadrupole ({hp}) ({hc}) amp u d cp ss cg sg",
        "unfold Radiation.circularQuadrupole\n  constructor <;> grind",
    )
    n, e = emri.n, emri.e
    atoms.update({
        n: "n", e: "e", sp.sqrt(1-e**2): "root",
        sp.cos(n*emri.phi): "cp", sp.sin(n*emri.phi): "ss",
    })
    for offset, name in enumerate(("jm2", "jm1", "j0", "jp1", "jp2"), start=-2):
        atoms[sp.besselj(n+offset, n*e)] = name
    hp, hc = term(emri.plus_n, atoms), term(emri.cross_n, atoms)
    yield _theorem(
        model, (emri.COMPONENT_IDS["harmonics"], emri.COMPONENT_IDS["observer"]), "eccentricHarmonics",
        "Each eccentric harmonic gives both projections of the trace, difference and shear quadrupoles.",
        "Positive harmonic n and distance, 0 ≤ e < 1. Bessel values, square root and angular quadratures supplied.",
        "(n e root amp u d jm2 jm1 j0 jp1 jp2 cp ss cg sg : K) (hn : n ≠ 0) (hd : d ≠ 0)",
        f"Radiation.eccentricQuadrupole ({hp}) ({hc}) n e root amp u d jm2 jm1 j0 jp1 jp2 cp ss cg sg",
        "unfold Radiation.eccentricQuadrupole\n  constructor <;> grind",
    )


def _ppe():
    model = ppe.SPEC_VERSION
    equations = ppe.EQUATIONS
    atoms = {ppe.f: "f", ppe.m1: "m1", ppe.m2: "m2", sp.pi: "pi"}
    u = ppe.EQUATIONS["ppe.inspiral.u/v1"].expression
    u5 = term(u**5, atoms)
    yield _theorem(
        model, (ppe.COMPONENT_IDS["fa"], ppe.COMPONENT_IDS["deltapsi_ppe"]), "ppeChirpScale",
        "The common ppE frequency variable satisfies the chirp-mass fifth-power identity.",
        "Positive component masses and frequency. The project specifies rounded SI conversion constants.",
        "(m1 m2 f pi : K) (hm : m1+m2 ≠ 0)",
        f"Radiation.chirpScale ({u5}) m1 m2 f pi",
        "unfold Radiation.chirpScale Radiation.solarSeconds Radiation.gravitationalConstant Radiation.lightSpeed\n  grind",
    )
    u_atom = sp.Symbol("u", positive=True)
    amplitude = equations["ppe.inspiral.amplitude/v1"].expression.xreplace({u: u_atom})
    phase = equations["ppe.inspiral.phase/v1"].expression.xreplace({u: u_atom})
    powers = {ppe.alpha: "alpha", ppe.beta: "beta", u_atom**ppe.a: "up", u_atom**(ppe.n/3): "vp"}
    selector = term(equations["ppe.selector.pn_order/v1"].expression, {ppe.pn_order: "p"})
    yield _theorem(
        model, (ppe.COMPONENT_IDS["fa"], ppe.COMPONENT_IDS["deltapsi_ppe"]), "ppeInspiralModifiers",
        "The separate amplitude and phase corrections and PN exponent selector obey the ppE inspiral ansatz.",
        "Positive u, independent real exponents a and n, u^a and u^(n/3) supplied. The project uses n=3b.",
        "(alpha beta up vp p : K)",
        f"Radiation.inspiralModifiers ({term(amplitude, powers)}) ({term(phase, powers)}) alpha beta up vp ({selector}) p",
        "unfold Radiation.inspiralModifiers\n  grind",
    )
    # For complementary exponents n=-3a, the powers of positive u are reciprocal.
    phase = phase.subs(ppe.n, -3*ppe.a)
    powers = {ppe.alpha: "alpha", ppe.beta: "beta", u_atom**ppe.a: "up", u_atom**(-ppe.a): "down"}
    yield _theorem(
        model, (ppe.COMPONENT_IDS["fa"], ppe.COMPONENT_IDS["deltapsi_ppe"]), "ppeReciprocalPowers",
        "Complementary ppE orders give (amplitude modifier − 1) times the phase correction equal to αβ.",
        "Positive u and an arbitrary real exponent a with n=−3a, using the reciprocal powers u^a and u^(−a).",
        "(alpha beta up down : K) (hr : up*down = 1)",
        f"Radiation.complementaryPowers ({term(amplitude, powers)}) ({term(phase, powers)}) alpha beta",
        "unfold Radiation.complementaryPowers\n  grind",
    )
    x = ppe.integration_z
    hubble = sp.Symbol("hubble", positive=True)
    density = hubble**2 - ppe.omega_m*(1+x)**3
    atoms = {x: "x", ppe.z: "z", ppe.omega_m: "matter", hubble: "hubble"}
    kernels, limits = [], []
    for key in ("integral_zero", "integral_minus2"):
        integral = equations[f"ppe.dispersion.{key}/v1"].expression
        ((variable, lower, upper),) = integral.limits
        if variable != x:
            raise ValueError("unexpected integration variable in ppE cosmology")
        kernels.append(term(integral.function.subs(ppe.omega_lambda, density), atoms))
        limits.extend((term(lower, atoms), term(upper, atoms)))
    arguments = " ".join([*kernels, *limits, "z x hubble matter", term(density, atoms)])
    yield _theorem(
        model, (ppe.COMPONENT_IDS["deltapsi_disp"],), "cosmologicalKernels",
        "The flat matter–Λ luminosity and massive-graviton distance integrals have the published kernels and limits.",
        "Redshift z ≥ 0, x from 0 to z. The positive Hubble ratio is sqrt(Ωm(1+x)^3+ΩΛ).",
        "(z x hubble matter : K) (hh : hubble ≠ 0) (hx : 1+x ≠ 0)",
        f"Radiation.flatCosmologyKernels {arguments}",
        "unfold Radiation.flatCosmologyKernels\n  grind",
    )
    atoms = {ppe.z: "z", ppe.i_minus2: "im", ppe.i_zero: "iz", ppe.h0: "h",
             ppe.distance: "dl", ppe.d0: "d0", ppe.wavelength: "wave", ppe.f: "f", sp.pi: "pi"}
    luminosity = term(equations["ppe.dispersion.dl_direct/v1"].expression, atoms)
    from_dl = term(equations["ppe.dispersion.d0_from_dl/v1"].expression, atoms)
    dispersion = term(equations["ppe.dispersion.massive_graviton/v1"].expression, atoms)
    source_distance = term(equations["ppe.dispersion.d0_direct/v1"].expression, atoms)
    yield _theorem(
        model, (ppe.COMPONENT_IDS["deltapsi_disp"],), "massiveGravitonDistance",
        "Eliminating the Hubble scale through luminosity distance preserves the massive-graviton phase.",
        "Positive redshift, Hubble constant, wavelength and frequency with supplied nonzero distance integrals.",
        "(z im iz h wave f pi : K) (hz : 1+z ≠ 0) (hi : iz ≠ 0) (hw : wave ≠ 0) (hf : f ≠ 0)",
        f"let dl : K := ({luminosity}) / Radiation.metresPerMpc\n    let d0 : K := {from_dl}\n    "
        f"Radiation.dispersionDistance dl ({source_distance}) d0 ({dispersion}) z im iz h wave f pi",
        "dsimp [Radiation.dispersionDistance, Radiation.metresPerMpc, Radiation.lightSpeed]\n"
        "  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind",
    )


def proofs():
    return [*_kerr(), *_continuous_wave(), *_memory(), *_emri(), *_ppe()]
