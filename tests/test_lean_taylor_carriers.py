"""Physical-input conformance of TaylorF2 phases and complex strain against Lean."""

import pytest

pytest.importorskip("sympy")
from scripts import lean_taylor_carriers as carriers
import taylor_lean_oracle as oracle


@pytest.fixture(scope="module")
def evaluated():
    selected = tuple(carriers.cases())
    return selected, carriers.stored_values(selected)


def test_packing_preserves_the_lean_frequency_power(monkeypatch):
    pair = [["pow", "f", -7, 6], ["*", ["/", -7, 6], ["pow", "f", -13, 6]]]
    pack = carriers._tape

    def wrong_exponent(expressions):
        tape = pack(expressions)
        for i, node in enumerate(tape["operations"]):
            if isinstance(node, tuple) and node[0] == "pow" and node[2:] == (-13, 6):
                tape["operations"][i] = ("pow", node[1], 13, 6)
        return tape

    carriers._checked_tape("amplitude", pair)
    monkeypatch.setattr(carriers, "_tape", wrong_exponent)
    with pytest.raises(ValueError, match="amplitude: packed direction"):
        carriers._checked_tape("amplitude", pair)


def test_closed_carriers_match_scalar(evaluated):
    selected, lean = evaluated
    assert {c.family for c in selected} == set(carriers.FAMILIES)
    for ref in (None, carriers.REF_HZ):
        modes = {c.modes for c in selected if c.family == "hm" and c.ref == ref}
        assert {(mode,) for mode in carriers.MODES} <= modes and carriers.MODES in modes
    assert carriers.check(selected, lean) == sum(len(carriers.fields(c)) for c in selected)


def test_portable_equations_match_compiled_lean_outputs(evaluated):
    """Anchor the arbitrary-input oracle to the closed Lean program for both gauges."""
    selected, lean = evaluated
    families = {"circular": "circular", "blackHole": "spin", "tides": "tidal", "quadrupole": "quad"}
    for case, row in zip(selected, lean, strict=True):
        p, s = case.profile, case.source
        eta = (1-s.delta**2)/4
        bindings = {oracle.F:case.frequency, oracle.REF:case.ref, oracle.M:s.mass,
                    oracle.D:s.distance_seconds, oracle.ETA:eta, oracle.DELTA:s.delta,
                    oracle.IOTA:s.inclination, oracle.PHI0:s.azimuth, oracle.TC:s.tc, oracle.PHIC:s.phic,
                    oracle.CHI1:s.chi1, oracle.CHI2:s.chi2, oracle.L1:s.lambda1, oracle.L2:s.lambda2,
                    oracle.Q1:s.cq1, oracle.Q2:s.cq2}
        if case.family == "ecc":
            wave = oracle.eccentric_waveform(frequency=case.frequency, mass_seconds=s.mass, eta=eta,
                                             distance_seconds=s.distance_seconds, e0=carriers.E0,
                                             f0_ecc=carriers.EPOCH_HZ, f_ref=case.ref,
                                             inclination=s.inclination, tc=s.tc, phic=s.phic)
            polarizations = (wave["h_plus"], wave["h_cross"])
        else:
            if case.family == "hm":
                pieces = [oracle.mode_expr(l, m, case.ref is not None, p.spin) for l, m in case.modes]
            else:
                pieces = [oracle.waveform(families[case.family], case.ref is not None, p.spin, p.tide, p.quad)]
            polarizations = tuple(sum(oracle.evaluate(piece[key], bindings) for piece in pieces)
                                  for key in ("h_plus", "h_cross"))
        values = dict(zip(carriers.QUADRATURES, carriers.flatten(*polarizations), strict=True))
        carriers.compare(case, dict(zip(carriers.fields(case), row, strict=True)), values, "Lean equations")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_closed_carriers_match_public_native_dispatch(evaluated, backend):
    pytest.importorskip(backend)
    selected, lean = evaluated
    with carriers.native_api(backend) as (base, array):
        for case, row in zip(selected, lean, strict=True):
            if case.profile.orders is None:
                continue
            expected = dict(zip(carriers.fields(case), row, strict=True))
            actual = carriers.native_values(case, backend, base, array)
            carriers.compare(case, expected, actual, backend)


def test_finite_quadrupole_and_epoch_are_observable(evaluated):
    selected, lean = evaluated
    rows = {case.label: dict(zip(carriers.fields(case), row, strict=True))
            for case, row in zip(selected, lean, strict=True)}
    def estimate(family, *args):
        return rows[carriers.Case(family, carriers.STAR, *args).label]
    low = estimate("quadrupole", 147, carriers.REF_HZ, carriers.LOW)
    tides = estimate("tides", 147, carriers.REF_HZ, carriers.LOW)
    assert abs(low["phase"] - tides["phase"]) > 0.01
    assert estimate("ecc", carriers.REF_HZ, carriers.REF_HZ)["eccentric_correction"] == 0
    assert abs(estimate("ecc", 147, carriers.REF_HZ)["eccentric_correction"]) > 1


def test_portable_gradient_program_matches_closed_waveforms(evaluated):
    """Anchor the differentiated components' composition to the compiled Lean carriers."""
    from diffgw_reference import taylor_gradients

    selected, rows = evaluated
    families = {"circular": "circular", "blackHole": "spin", "tides": "tidal", "quadrupole": "quad",
                "hm": "hm", "ecc": "eccentric"}
    for case, row in zip(selected, rows, strict=True):
        s, p = case.source, case.profile
        inputs = dict(mass1=s.m1, mass2=s.m2, chi1=s.chi1, chi2=s.chi2, lambda1=s.lambda1, lambda2=s.lambda2,
                      C_Q1=s.cq1, C_Q2=s.cq2, distance=s.distance, iota=s.inclination, phi0=s.azimuth,
                      tc=s.tc, phic=s.phic, f=case.frequency, f_ref=case.ref, e0=carriers.E0, f0_ecc=carriers.EPOCH_HZ)
        options = dict(family=families[case.family], anchored=case.ref is not None, spin=p.spin, tides=p.tide, quads=p.quad)
        modes = case.modes if case.family == "hm" else (None,)
        parts = [taylor_gradients.waveform(inputs, mode=mode, **options)[0] for mode in modes]
        hp, hc = (sum(part[key] for part in parts) for key in ("h_plus", "h_cross"))
        observed = dict(zip(carriers.QUADRATURES, carriers.flatten(hp, hc), strict=True))
        if len(parts) == 1:
            observed["mode_phase" if case.family == "hm" else "phase"] = float(parts[0]["phase"])
        carriers.compare(case, dict(zip(carriers.fields(case), row, strict=True)), observed, "Lean gradient program")
