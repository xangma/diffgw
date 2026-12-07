"""Check the scalar XAS reference against portable Lean numerical probes.

PYTHONPATH=src python -m scripts.lean_xas_hm_authority
The oracle is checked-in Lean, including every PN coefficient. For linear
collocation solves the implementation supplies a candidate, whose node residuals
are checked in Lean. Source-defined calibration data and smooth branch jets are
inputs. This numerical check complements the exact family proofs.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from scripts.phenomxas_author_samples import data as fit_data, key as fit_key
from scripts.lean_phenomxas_expressions import exact_value, value as lean_value, vector as lean_vector
import sympy as sp

from diffgw_reference import imrphenomxas_amplitude as amp
from diffgw_reference import imrphenomxas_inspiral_phase as insp
from diffgw_reference import imrphenomxas_phase_branches as branches
from diffgw_reference import imrphenomxas_waveform as wave

FORMAL = Path(__file__).resolve().parents[1] / "formal"
SOURCE = FORMAL / "PhenomXASHMAuthority.lean"


@dataclass(frozen=True)
class Case:
    component: str
    expression: str
    actual: tuple
    rtol: float = 6e-11
    atol: float = 0.0


def literal(value):
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "#v[" + ", ".join(map(literal, value)) + "]"
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"non-finite Lean fixture {value!r}")
    return f"({x:.17e})"


def call(name, *values):
    return " ".join([name, *map(literal, values)])


def scalar(key, expression, actual):
    return Case(key, f"[{expression}]", (actual,))


def vector(key, expression, actual, **tolerance):
    return Case(key, f"({expression}).toList", tuple(actual), **tolerance)


def _probe_jet(name, *values):
    """Select value and frequency tangent from the fixed Lean test polynomial."""
    application = call(name, *values)
    return tuple(f"(({application}).{index})" for index in (1, 2))


def flat(pair):
    result = []
    for z in pair:
        z = complex(z)
        result.extend((z.real, z.imag))
    return tuple(result)


def amp_phase_cases():
    ai, ii, bi = amp.COMPONENT_IDS, insp.COMPONENT_IDS, branches.COMPONENT_IDS
    rho, sigma = (0.31, -1.73, 1.12), (-0.27, 1.37, -0.62, 0.79, 1.51)
    for f, e, delta, x, y in ((0.014, 0.16, 0.6, 0.41, -0.27), (0.043, 0.24, 0.2, -0.68, 0.53)):
        s, a = (x + y) / 2, (x - y) / 2
        args = (f, e, delta, x, y)
        yield vector(ai["pn"], call("ampPNCoefficients", *args[1:]), amp.pn_coefficients(e, x, y, delta))
        yield scalar(ai["pn"], call("ampPN", *args), amp.pn_shape(f, e, x, y, delta))
        yield scalar(ai["pseudo_pn"], call("ampPseudoPN", *args, rho), amp.inspiral_shape(f, e, x, y, delta, rho))
        phase_args = (f, e, delta, s, a)
        pn = insp.pn_phase(*phase_args, spin_tail=False)
        coeffs = insp.pn_coefficients(*phase_args[1:])
        yield vector(
            ii["pn"],
            call("phasePNCoefficients", *phase_args),
            [sp.sympify(coeffs[i]).subs(insp.F, f) for i in range(8)],
        )
        yield scalar(ii["pn"], call("phasePN", *phase_args), pn)
        yield scalar(ii["spin_tail"], call("spinTail", *phase_args), insp.pn_phase(*phase_args) - pn)
        yield scalar(ii["pseudo_pn"], call("phasePseudoPN", f, e, sigma), insp.pseudo_pn_phase(f, e, sigma))

    rd, damp, width, lam, ar = 0.087, 0.012, 0.72, 0.63, 0.21
    for f in [rd - 0.005, rd + 0.009]:
        yield scalar(
            ai["ringdown"],
            call("ringAmp", f, rd, damp, width, lam, ar),
            amp.ringdown_amplitude(f, rd, damp, width, lam, ar),
        )
    for name, fn, key in [
        ("peakPrinted", amp.printed_peak, "peak_printed"),
        ("peakStationary", amp.stationary_ringdown_peak, "peak_stationary"),
    ]:
        yield scalar(ai[key], call(name, rd, damp, width, lam), fn(rd, damp, width, lam))

    meco, isco = sp.Rational(1, 40), sp.Rational(3, 80)
    for carrier in (False, True):
        end = amp.carrier_transition_frequency(meco, isco) if carrier else meco
        nodes = amp.paper_collocation_nodes(end)
        # Known input coefficients; Lean predicts the three residual samples.
        # Recovering the inputs tests the separate candidate linear solver.
        seed = (9., -37., 67.)
        target = call("ampCollocation", meco, isco, carrier, seed)
        residuals = [sum(sp.Float(c,55)*(sp.pi*f)**sp.Rational(7+j,3) for j,c in enumerate(seed)) for f in nodes]
        yield vector(ai["collocation"], f"({target}).1", nodes)
        yield vector(ai["collocation"], f"({target}).2", residuals)
        actual = amp.residual_collocation_coefficients(end, residuals)
        yield vector(ai["collocation"], literal(seed), actual)
        nodes = (insp.carrier_nodes if carrier else insp.printed_nodes)(meco)
        seed = (3., -11., 23., -2.)
        values = [sum(sp.Float(c,55)*n**sp.Rational(j,3) for j,c in enumerate(seed)) for n in nodes]
        target = call("inspCollocation", meco, carrier, seed)
        yield vector(ii["collocation"], f"({target}).1", nodes)
        yield vector(ii["collocation"], f"({target}).2", values)
        actual = insp.collocation_coefficients(tuple(sp.N(n,60) for n in nodes),values)
        yield vector(ii["collocation"], literal(seed), actual)
        if carrier:
            native = insp.carrier_sigma_from_fits(tuple(sp.N(n,60) for n in nodes),values)
            for raw,c in zip(seed,native,strict=True):
                yield scalar(ii["collocation"],call("sigmaFitScale",raw),c)

    f = sp.Rational(3, 100)
    e = sp.Rational(19, 100)
    # The candidate receives two synthetic polynomials. Lean evaluates the
    # incoming values and slopes directly when refreshing the probe answers.
    pn, mid = 2 + 3 * insp.F - insp.F**2, -1 - 2 * insp.F + 4 * insp.F**2
    data = (*_probe_jet("testQuadratic", f, 2, 3, -1), *_probe_jet("testQuadratic", f, -1, -2, 4))
    shapes = [sp.Rational(k, 5) for k in (1, -2, 4)]
    yield vector(ii["join"], call("inspJoin", f, e, *data, shapes), insp.join_coefficients(f, e, pn, shapes, mid))

    e, coupling = 0.21, -0.42
    coeffs = (1.24, -0.0021, 0.00033, -0.000004, 0.000000012)
    for f in (0.048, 0.092):
        for carrier in (False, True):
            key = bi["intermediate_carrier" if carrier else "intermediate_printed"]
            vals = [
                fn(f, e, rd, damp, coeffs, -0.7, 0.6, carrier_sign=carrier)
                for fn in (branches.intermediate_derivative, branches.intermediate_primitive)
            ]
            name = "carrierIntermediate" if carrier else "printedIntermediate"
            yield vector(key, call(name, f, e, rd, damp, coupling, coeffs), vals)
        vals = [fn(f, e, rd, damp, coeffs, 0.6) for fn in (branches.ringdown_derivative, branches.ringdown_primitive)]
        yield vector(bi["ringdown"], call("ringPhase", f, e, rd, damp, 0.6, coeffs), vals)

    lo, hi, rd, damp = map(lambda x: sp.Float(x, 65), (".04", ".073", ".09", ".013"))
    # Arbitrary test coefficients independent of the symbolic and numerical fits.
    seed = tuple(map(sp.Rational, ("7.2","-.072",".00031","-.000000063",".0000000021")))
    nodes = branches.ringdown_nodes(lo, rd, damp)
    values = [branches.ringdown_derivative(f,1,rd,damp,seed,.7) for f in nodes]
    yield vector(bi["ringdown_collocation"], call("ringPhaseGrid", lo, rd, damp), nodes)
    yield vector(bi["ringdown_collocation"], call("ringPhaseCollocation", "(" + call("ringPhaseGrid",lo,rd,damp) + ")", rd, damp, .7, seed), values, rtol=2e-8)
    targets = [exact_value("ringPhase_1", f, 1, rd, damp, sp.Rational(7, 10), *seed, derivative="f")
               for f in nodes]
    solved = branches.ringdown_collocation_coefficients(nodes,targets,rd,damp,sp.Rational(7, 10))
    yield vector(bi["ringdown_collocation"],literal(seed),solved,rtol=2e-8)
    nodes = branches.intermediate_nodes(lo, hi)
    yield vector(bi["intermediate_collocation"], call("intermediateGrid",lo,hi), nodes)
    for carrier in (False,True):
        values = [branches.intermediate_derivative(f,1,rd,damp,seed,-.07,.16,carrier_sign=carrier) for f in nodes]
        yield vector(bi["intermediate_collocation"],call("intermediateCollocation","(" + call("intermediateGrid",lo,hi) + ")",carrier,rd,damp,-.07*.16,seed), values,rtol=2e-8)
        branch = "carrierIntermediate_1" if carrier else "printedIntermediate_1"
        c0, a_phi = sp.Rational(-7, 100), sp.Rational(16, 100)
        targets = [exact_value(branch, f, 1, rd, damp, c0*a_phi, *seed, derivative="f") for f in nodes]
        solved = branches.intermediate_collocation_coefficients(nodes,targets,rd,damp,c0,a_phi,carrier_sign=carrier)
        yield vector(bi["intermediate_collocation"],literal(seed),solved,rtol=2e-8)


def native_xas_fit_cases(state):
    """Check the native five RD nodes and the independent interior fit blend.

    The paper's numerical calibration outputs are supplied. Native solved
    coefficients are read from the carrier and checked in the differentiated Lean primitives.
    Expected collocation values come from the separate SHA-pinned author fit deposit.
    """
    supplied = fit_data()[fit_key(47/16,.42,-.17)]

    def fitted(name):
        return -supplied[name]

    rd, damp, low, high = (float(getattr(state, k)) for k in ("f_rd", "f_damp", "f_trans_phase", "f_join_rd"))
    rd_coeffs = [float(getattr(state, k)) for k in ("c_rd_val", "c1_val", "c2_val", "c4_val", "c0_val")]
    int_coeffs = [float(getattr(state, f"b{j}_val")) for j in range(5)]
    # From the transition definitions: low=MECO−δR, high=T+δR/2,
    # δR=0.03(T−MECO). T is the ringdown calibration start frequency.
    start = high - 0.5 * 0.03 * (high - low) / 1.045
    rdvals = [lean_value("ringPhase_1", f, 1, rd, damp, 1, *rd_coeffs, derivative="f")
              for f in lean_vector("ringPhaseGrid", 5, start, rd, damp)]
    v4 = fitted("rd_phase_v4")
    rd_data = [fitted("rd_phase_" + k) for k in ("d12", "d24", "d34", "d54")]
    yield vector(
        branches.COMPONENT_IDS["ringdown_collocation"],
        call("ringFitValues", v4, *rd_data),
        rdvals,
        rtol=2e-9,
        atol=2e-5,
    )
    mids = [lean_value("carrierIntermediate_1", f, 1, rd, damp, rd_coeffs[-1], *int_coeffs, derivative="f")
            for f in lean_vector("intermediateGrid", 5, low, high)[1:4]]
    int_data = [fitted("int_phase_" + k) for k in ("v2m_rdv4", "v2", "v3m_rdv4", "d43")]
    yield vector(
        branches.COMPONENT_IDS["intermediate_collocation"],
        call("intermediateFitValues", v4, *int_data),
        mids,
        rtol=2e-9,
        atol=2e-5,
    )


def compare(cases):
    """Check live outputs against the independently compiled, portable expectations."""
    from scripts.lean_phenomxas_probes import key,records
    cases = tuple(cases)
    for row in cases:
        label = key(row.component,row.expression)
        if label not in records():
            raise AssertionError(f"{row.component} unexpected fixture inputs for {row.expression}")
        expected = records()[label]
        for i, (want, got) in enumerate(zip(expected, row.actual, strict=True)):
            got = float(got)
            if (
                not math.isfinite(want)
                or not math.isfinite(got)
                or not math.isclose(want, got, rel_tol=row.rtol, abs_tol=row.atol)
            ):
                raise AssertionError(
                    f"{row.component}[{i}] Lean={want:.17g} implementation={got:.17g} for {row.expression}"
                )
    return len(cases)


def waveform_cases():
    ids = wave.COMPONENT_IDS

    def q(v):
        return sp.Rational(str(v))

    low, high = q(0.019), q(0.082)
    for f in [q(-0.01), 0, low - q(0.001), low, (low + high) / 2, high, high + q(0.001)]:
        actual = ("inspiral", "intermediate", "merger_ringdown").index(wave.branch(f, low, high))
        yield scalar(ids["branch_selection"], f"Nat.toFloat ({call('branch', f, low, high)})", actual)
        yield scalar(
            ids["nonpositive_mask"], f"if {call('masked', f)} then 1 else 0", int(bool(wave.nonpositive_mask(f)))
        )

    # Distinct smooth shapes with independently supplied coefficients and tangents.
    # Fits enter only through this boundary. Both moving reference branches and
    # three separate waveform branches are exercised by the assembled public methods.
    u = wave.U
    m, dist, e, i, tc, phic, shift = map(q, (0.0003, 430, 0.19, 0.73, 0.002, 0.29, 0.006))
    ref = q(96)
    p0, p1 = q(0.023), q(0.076)
    names = ("inspiral", "intermediate", "merger_ringdown")
    amps = [1 + j / 5 + u * (2 + j) + 3 * u**2 for j in map(sp.Integer, range(3))]
    da = [(-1) ** j * (u + sp.Rational(j + 1, 4)) for j in range(3)]
    phases = [j + 5 * u + (9 - j) * u**2 for j in range(3)]
    dp = [1 + j / 3 + (-1) ** j * u for j in map(sp.Integer, range(3))]
    de, dshift = q(0.021), q(0.00038)

    def spec(at=0):
        return wave.WaveformSpec(
            m,
            e + at * de,
            dist,
            dict(zip(names, [a + at * b for a, b in zip(amps, da)])),
            (low, high),
            dict(zip(names, [a + at * b for a, b in zip(phases, dp)])),
            (p0, p1),
            shift + at * dshift,
        )

    model = spec()
    for f in (-1, 0):
        hp, hc, psi = model.expressions(f)
        yield Case(ids["nonpositive_mask"], call("maskWaveform", f, "((1,2),(3,4))", 5), (*flat((hp, hc)), psi))
    for f in map(q, (36, 122, 321)):
        x = f * m
        ai = 0 if x <= low else 1 if x <= high else 2
        pi = 0 if x <= p0 else 1 if x <= p1 else 2
        a, p = amps[ai].subs(u, x), phases[pi].subs(u, x)
        fixed_amp, amplitude_slope = _probe_jet("amplitudeJet", ai, x)
        _, phase_slope = _probe_jet("phaseJet", pi, x)
        norm = call("spaScale", f, m, dist, e)
        yield scalar(ids["physical_scale"], norm, wave.physical_scale(f, m, dist, e))
        for fref in (None, ref):
            refraw = phases[1].subs(u, m * ref) if fref else 0
            refarg = "none" if fref is None else f"(some ({literal(refraw)}, {literal(ref)}))"
            phase = call("phaseAdapter", p, refarg, f, shift, tc, phic)
            hp, hc, psi = model.expressions(f, inclination=i, tc=tc, phic=phic, f_ref_hz=fref)
            yield scalar(ids["phase_adapter"], phase, psi)
            args = (f"(({norm})*{literal(a)})", f"({phase})", i)
            yield Case(ids["polarizations"], f"flat ({call('polarizations', *args)})", flat((hp, hc)))
            yield Case(
                ids["nonpositive_mask"],
                call("maskWaveform", f, f"({call('polarizations', *args)})", f"({phase})"),
                (*flat((hp, hc)), psi),
            )
            for k, choice in (
                ("distance_mpc", "distance"),
                ("tc", "time"),
                ("phic", "orbital"),
                ("inclination", "inclination"),
            ):
                derivative = wave.extrinsic_derivatives(hp, hc, f, dist, k, inclination=i)
                yield Case(
                    ids["extrinsic_derivatives"],
                    f"flat ({call('extrinsic', '.' + choice, f, dist, *args)})",
                    flat(derivative),
                )
            derivative = model.frequency_derivatives(f, inclination=i, tc=tc, phic=phic, f_ref_hz=fref)
            term = call("frequencyTangent", f, m, e, dist, fixed_amp, amplitude_slope,
                        phase_slope, shift, tc, f"({phase})", i)
            yield Case(ids["frequency_derivatives"], f"flat ({term})", flat(derivative))
            dhp, dhc, dpsi = model.log_total_mass_derivatives(f, inclination=i, tc=tc, phic=phic, f_ref_hz=fref)
            dref = _probe_jet("phaseJet", 1, m * ref)[1] if fref else 0
            term = call("massTangent", f, fref or 0, m, e, dist, fixed_amp, amplitude_slope,
                        phase_slope, dref, shift, f"({phase})", i)
            yield Case(ids["mass_derivatives"], f"let d := {term}; flat d.1 ++ [d.2]", (*flat((dhp, dhc)), dpsi))

            step = q(0.000001)
            minus, plus = [
                spec(sign * step).expressions(f, inclination=i, tc=tc, phic=phic, f_ref_hz=fref) for sign in (-1, 1)
            ]
            dhp, dhc, dpsi = [(b - a) / (2 * step) for a, b in zip(minus, plus)]
            term = call(
                "intrinsicTangent",
                f,
                fref or 0,
                m,
                e,
                dist,
                a,
                f"({phase})",
                i,
                de,
                da[ai].subs(u, x),
                dp[pi].subs(u, x),
                dp[1].subs(u, m * ref) if fref else 0,
                dshift,
            )
            yield Case(
                ids["intrinsic_composition_derivatives"],
                f"let d := {term}; flat d.1 ++ [d.2]",
                (*flat((dhp, dhc)), dpsi),
                rtol=3e-9,
            )
        k = q(1.37)
        new = model.scaled_total_mass(k)
        # At jointly scaled f, fref and tc the phase is invariant and strain scales as k².
        ph, ch, ps = new.expressions(f / k, inclination=i, tc=k * tc, phic=phic, f_ref_hz=ref / k)
        yield Case(
            ids["mass_scaling"],
            call("massScaling", k, m, shift, f"({call('polarizations', *args)})", f"({phase})"),
            (new.m_sec, new.tshift_sec, *flat((ph, ch)), ps),
        )


def composed_intrinsic_cases():
    """Move q and each component spin through the public XAS composition.

    The three supplied fit snapshots have declared nonzero directional changes.
    This exercises the formula consuming fits and their tangents without
    making any claim about the calibration function producing those snapshots.
    """
    total, dist, ref, angle, tc, phic = 60.0, 430.0, 105.0, 0.73, 0.002, 0.29
    m = total * 1.3271244e20 / 299792458**3
    step = 1e-5
    nominal = {
        "f_rd": 0.087,
        "f_damp": 0.011,
        "width_rd": 0.0097,
        "lam": 0.57,
        "a_r": 0.012,
        "f1_col": 0.019,
        "f4_col": 0.081,
        "f_trans_amp": 0.019,
        "f_peak": 0.081,
        "f_trans_phase": 0.023,
        "f_join_rd": 0.076,
        "tshift_sec": 0.004,
        "dt_rd": 0.28,
        "dphi_rd": -0.71,
        "c_rd_val": 4.0,
        "c1_val": -0.13,
        "c2_val": 0.00019,
        "c4_val": -0.000000003,
        "c0_val": -0.000016,
    }
    for labels, values in [
        (("rho", 1, ""), (8.0, -4.0, 1.5)),
        (("c", 0, "_amp"), (1.1, 0.25, -0.35, 0.19, -0.02)),
        (("sig", 0, ""), (2.0, 8.7, -3.0, 0.56, 1.3)),
        (("b", 0, "_val"), (6.0, 0.15, -0.001, 0.000008, -1e-8)),
    ]:
        prefix, start, suffix = labels
        nominal.update({f"{prefix}{j}{suffix}": v for j, v in enumerate(values, start)})

    def staged(which, h):
        q, x, y = [base + (h if j == which else 0) for j, base in enumerate((3.7, 0.48, -0.26))]
        p = {key: value * (1 + h * (j % 7 + 1) * (which + 1) / 5) for j, (key, value) in enumerate(nominal.items())}
        model = wave.compose(total * q / (1 + q), total / (1 + q), x, y, dist, p)
        e, d = q / (1 + q) ** 2, (q - 1) / (q + 1)

        def lean_branches(f):
            u = m * f
            if u <= p["f_trans_amp"]:
                amp_term = call("ampPseudoPN", u, e, d, x, y, [p[f"rho{j}"] for j in range(1, 4)])
            elif u <= p["f_peak"]:
                t = (u - p["f1_col"]) / (p["f4_col"] - p["f1_col"])
                inverse = call("series", t, [p[f"c{j}_amp"] for j in range(5)])
                amp_term = f"{literal(u)}.pow (7/6)/({inverse})"
            else:
                amp_term = call("ringAmp", u, p["f_rd"], p["f_damp"], p["width_rd"] / p["f_damp"], p["lam"], p["a_r"])
            if u <= p["f_trans_phase"]:
                args = (u, e, d, (x + y) / 2, (x - y) / 2)
                pseudo = call("phasePseudoPN", u, e, [p[f"sig{j}"] for j in range(5)])
                phase_term = f"({call('phasePN', *args)})+({call('spinTail', *args)})+({pseudo})"
            elif u <= p["f_join_rd"]:
                middle = call(
                    "carrierIntermediate", u, e, p["f_rd"], p["f_damp"], p["c0_val"], [p[f"b{j}_val"] for j in range(5)]
                )
                phase_term = f"({middle})[1]"
            else:
                coeffs = [p[k] for k in ("c_rd_val", "c1_val", "c2_val", "c4_val", "c0_val")]
                ring = call("ringPhase", u, e, p["f_rd"], p["f_damp"], 1, coeffs)
                phase_term = f"({ring})[1]+{literal(p['dt_rd'])}*{literal(u)}+{literal(p['dphi_rd'])}"
            return f"({amp_term})", f"({phase_term})"

        return model, e, p["tshift_sec"], lean_branches

    for which in range(3):
        snapshots = [staged(which, dh) for dh in (-step, 0, step)]
        for hz in (38.0, 134.0, 326.0):
            amplitude, raw = zip(*(get(hz) for _, _, _, get in snapshots), strict=True)
            ref_terms = [get(ref)[1] for _, _, _, get in snapshots]
            term = call(
                "sampleIntrinsic",
                step,
                hz,
                ref,
                m,
                dist,
                angle,
                tc,
                phic,
                [row[1] for row in snapshots],
                amplitude,
                raw,
                ref_terms,
                [row[2] for row in snapshots],
            )
            vals = [snapshots[j][0].expressions(hz, inclination=angle, tc=tc, phic=phic, f_ref_hz=ref) for j in (0, 2)]
            dhp, dhc, dpsi = [(b - a) / (2 * step) for a, b in zip(*vals, strict=True)]
            yield Case(
                wave.COMPONENT_IDS["intrinsic_composition_derivatives"], term, (*flat((dhp, dhc)), dpsi), rtol=6e-5
            )


def run():
    rows = [*amp_phase_cases(), *waveform_cases(), *composed_intrinsic_cases()]
    registry = dict(re.findall(r'\("([^"]+)", ``PhenomXASHMAuthority\.(\w+)\)', SOURCE.read_text()))
    registry = {k:v for k,v in registry.items() if not k.startswith("hm.")}
    used = {row.component for row in rows}
    if used != registry.keys():
        raise ValueError(f"Unmatched components {sorted(used ^ registry.keys())}")
    for key, declaration in registry.items():
        if not any(re.search(r"\b" + declaration + r"\b", row.expression) for row in rows if row.component == key):
            raise ValueError(f"{key} does not execute {declaration}")
    count = compare(rows)
    print(f"{count} forward conformance cases passed across {len(used)} PhenomXAS components.")


if __name__ == "__main__":
    run()
