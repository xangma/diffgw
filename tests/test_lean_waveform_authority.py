"""Conformance of the standalone catalog and the new scalar-expression consumers."""

import json
from pathlib import Path
import subprocess
import sys

import mpmath as mp
import pytest

from diffgw.waveforms import list_waveforms
from diffgw_reference.lean_expressions import authority, numeric
from scripts.check_waveform_authority import validate_catalog_bindings


ROOT = Path(__file__).resolve().parents[1]


def test_catalog_has_a_lean_binding_for_each_component_without_scientific_imports():
    program = """
import json, sys
sys.path.insert(0, "src")
from diffgw.waveforms import describe_waveform, list_waveforms
seen = {}
for model in list_waveforms():
    for c in describe_waveform(model.id)["components"]:
        pair = c["lean_definition"], c["lean_source_path"]
        assert all(pair), c["id"]
        assert seen.setdefault(c["id"], pair) == pair
assert not {"sympy", "mpmath", "torch", "jax", "numpy"}.intersection(sys.modules)
print(json.dumps(seen))
"""
    raw = subprocess.check_output([sys.executable, "-S", "-c", program], text=True, cwd=ROOT)
    seen = json.loads(raw)
    assert seen == {key: [item["declaration"], item["source"]]
                    for key, item in authority()["components"].items()}


def test_portable_waveform_targets_do_not_load_backend_or_symbolic_waveforms():
    # Exercise the real expectation entry points in a fresh interpreter. Generic
    # algebra on Lean trees is allowed; importing a candidate waveform is a failure.
    program = """
import importlib.abc, sys
class RejectCandidate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "diffgw_core.continuous_wave" or fullname.split(".")[0] in {"torchwave", "jaxwave"} or (
                fullname.startswith("diffgw_reference.") and fullname != "diffgw_reference.lean_expressions"):
            raise AssertionError(f"waveform implementation used for expected values: {fullname}")
sys.meta_path.insert(0, RejectCandidate())
from tests import lean_cw, lean_emri, lean_memory, lean_ppe, taylor_lean_oracle as taylor
from scripts import lean_phenomd_waveform_vectors as d, lean_phenomhm_waveform_vectors as hm
from scripts.phenomxas_waveform_oracle import compose
assert lean_ppe.amplitude(55, 25, 25, 0.4, 0.5) > 1
assert lean_cw.h0_from_gw_frequency(30, 1e-5, 1e20, 1e38) > 0
assert lean_cw.spin_phase(1126259463, 1126259462, 1, .2, 50, -1e-9, 0, 0, phase_model="jks") > 0
assert lean_memory.sampled_h20([0, 1], [0j, 1j], 1)[-1] > 0
assert lean_emri.polarizations([0, 1])[-1][0] != 0
assert all(taylor.waveform(family)["h_plus"] != 0 for family in ("circular", "spin", "tidal", "quad"))
assert taylor.mode_expr(3, 3, False, ())["h_cross"] != 0
assert taylor.eccentric_phase(50, 30, 20, .07, 20) != 0
assert d.datum(d.CASES[0], "held.grid")
assert hm.records()[hm.key(hm.CASES[0], "london_2018", None, 0) + ".grid"]
from diffgw_reference.lean_expressions import numeric
assert numeric("kerr_energy", mass=1, energy=.01, distance=10, decay=.08, omega=.37) > 0
assert compose(30,30,0,0,500).evaluate(80)[0] != 0
"""
    subprocess.run([sys.executable, "-c", program], check=True, cwd=ROOT)


def test_component_renamed_on_one_side_fails():
    bindings = dict(authority()["components"])
    original = "tf2.hm.mode_phase.v1"
    bindings["tf2.hm.mode_phase.v2"] = bindings.pop(original)
    with pytest.raises(ValueError, match=r"missing=.*mode_phase\.v1.*extra=.*mode_phase\.v2"):
        validate_catalog_bindings(bindings, list_waveforms())


def test_portable_derivatives_use_only_exported_arithmetic():
    program = """
import sys
for module in ("sympy", "torch", "jax", "torchwave", "jaxwave", "diffgw_core.continuous_wave",
               "diffgw_reference.continuous_wave_phase_response", "diffgw_reference.continuous_wave_quadrupole"):
    sys.modules[module] = None
import mpmath as mp
from diffgw_reference.continuous_wave_direct_class import SURVEY_H1_SITE, spindown_h1_sample
from diffgw_reference.taylor_gradients import waveform
from diffgw_reference.kerr_angular import spherical_harmonic
from diffgw_reference.kerr_lean import direct_class_polarizations
from scripts import lean_phenomd_waveform_vectors as d, lean_phenomhm_waveform_vectors as hm
from scripts import lean_phenomhm_carrier as carrier
from scripts.phenomxas_waveform_oracle import compose
from tests import lean_cw, lean_emri, lean_memory, lean_ppe

def reject(*args, **kwargs):
    raise AssertionError("the expected derivative must be evaluated from Lean")

mp.diff = reject
with mp.workdps(50):
    _, jac = waveform(dict(mass1=30, mass2=20, distance=100, f=40), axes=("tc",))
    assert mp.almosteq(jac["phase"]["tc"], 80*mp.pi)
    assert lean_ppe.multiplier(55, 30, 20, .4, .5, .001, -2, 1e24, 1e17, .2, wrt="alpha")
    assert lean_cw.h0_from_gw_frequency(50, .1, 100, 4, wrt="frequency") > 0
    for model in ("jks", "barycentric"):
        assert lean_cw.spin_phase(1126259463, 1126259462, 1, .2, 50, -1e-9, 0, 0,
                                  phase_model=model, wrt="f2") > 0
        assert spindown_h1_sample(1126259463, t0=1126259462, ra=1, dec=.2, f0=50, f1=-1e-9, f2=1e-15,
                                 cos_iota=.4, psi=.27, phi0=.13, ellipticity=1e-5, distance=1e20,
                                 phase_model=model, wrt="ra", **SURVEY_H1_SITE) != 0
    assert lean_memory.sampled_h20([0, 1], [0j, 1j], 100, sample_tangents=[0j, 1j])[-1] > 0
    assert lean_emri.polarizations([0, 60], e0=.2, wrt="e0")[-1][0]
    assert spherical_harmonic(2, 2, .7, .3, derivative="theta")
    assert all(direct_class_polarizations("frequency", 35, 0, .0003, 100, .01, 150, 20,
                                          1, 1j, derivative="distance"))
    assert any(d.strain(d.CASES[1], "smooth", .028, "coalescence", "held.mass_scale"))
    for case in d.JOIN_REFERENCES:
        u = d.datum(case, "high.grid")[4]
        assert any(d.strain(case, "high", u, "reference_frequency", "reference_hz")[:2])
    assert any(hm.records()["ref.0.6"])
    physical = carrier.expectations()
    for i in range(len(carrier.JOIN_CASES)):
        for direction in carrier.JOIN_DIRECTIONS:
            for _, _, _, expected in carrier._join_rows(physical, i, direction):
                assert any(expected[2:4]) and any(expected[6:8])  # Sum and individual mode derivatives.
    spec = compose(30, 30, 0, 0, 500)
    assert any(spec.frequency_derivatives(80, inclination=.7, tc=.003, phic=.23, f_ref_hz=35))
"""
    subprocess.run([sys.executable, "-c", program], check=True, cwd=ROOT)


@pytest.mark.parametrize("module,stem", [
    ("artifacts", "taylorf2"), ("aligned_spin_artifacts", "taylorf2_aligned_spin"),
    ("tidal_artifacts", "taylorf2_tidal"), ("spin_quadrupole_artifacts", "taylorf2_spin_quadrupole"),
])
def test_high_precision_fixtures_use_lean_values_and_derivatives(monkeypatch, module, stem):
    from importlib import import_module

    import sympy as sp

    def reject(*args, **kwargs):
        raise AssertionError("Taylor numerical expectations must come from Lean")

    monkeypatch.setattr(sp, "diff", reject)
    monkeypatch.setattr(sp.Expr, "diff", reject)
    artifacts = import_module(f"diffgw_reference.{module}")
    monkeypatch.setattr(artifacts.ref, "evaluate", reject)
    for name in ("tidal_parameters", "tidal_corrections", "quadrupole_corrections"):
        if hasattr(artifacts.ref, name):
            monkeypatch.setattr(artifacts.ref, name, reject)
    expected = (ROOT / f"tests/data/{stem}_reference_v1.json").read_text()
    generated = artifacts.fixtures()
    assert json.dumps(generated, indent=2) + "\n" == expected


def test_exported_angular_operator_against_independent_quadrature():
    from diffgw_reference.kerr_qnm import ScalarQNM220

    with mp.workdps(34):
        qnm = ScalarQNM220(ell_max=6, order=22, dps=34)

        def moment(l, k):
            if min(l, k) < 2 or abs(l-k) > 1:
                return 0
            name = "angular_diag" if l == k else "angular_up"
            return numeric(name, ell=min(l, k), m=2)

        for l in range(2, 7):
            for k in range(2, 7):
                # Form X² before truncation. The highest diagonal receives the
                # return path through ell_max+1 even for a finite matrix.
                x2 = sum(moment(l, j)*moment(j, k) for j in (k-1, k, k+1))
                assert abs(moment(l, k) - qnm.x1[l-2, k-2]) < mp.mpf("1e-29")
                assert abs(x2 - qnm.x2[l-2, k-2]) < mp.mpf("1e-29")


@pytest.mark.parametrize("theta,phi", [("0.37", "0.61"), ("2.17", "-0.83")])
def test_exported_kerr_harmonics_against_wigner_basis(theta, phi):
    from diffgw_reference.kerr_angular import sympy_spherical_harmonic as spherical_harmonic

    with mp.workdps(48):
        theta, phi = mp.mpf(theta), mp.mpf(phi)
        for ell in (2, 3, 4):
            expected = numeric(f"basis_{ell}2", theta=theta, phi=phi)
            assert abs(expected - spherical_harmonic(ell, 2, theta, phi)) < mp.mpf("1e-43")


def test_antenna_tensor_has_the_surveyed_arm_orientation():
    from diffgw_reference.continuous_wave_phase_response import jks_arm_tensor_beam_patterns

    # For a source on the polar axis, perpendicular unit arms along the two
    # wave axes give F+=1. A 45-degree polarization rotation gives Fx=-1.
    with mp.workdps(42):
        args = ((0, -1, 0), (-1, 0, 0))
        for psi, expected in ((0, (1, 0)), (mp.pi/4, (0, -1))):
            value = jks_arm_tensor_beam_patterns(0, mp.pi/2, psi, 0, *args)
            assert all(abs(a-b) < mp.mpf("1e-38") for a, b in zip(value, expected))

def test_source_xas_amplitudes_match_both_normalizations_and_orders():
    import sympy as sp
    from diffgw_reference import imrphenomxas_fifth_order as fifth
    from diffgw_reference import imrphenomxas_intermediate as quartic
    from diffgw_reference.lean_expressions import formula

    lo, hi, f, k = sp.symbols("lo hi f k", positive=True)
    coeffs = sp.symbols("a:6")
    inputs = dict(f=f, k=k, lo=lo, hi=hi, **{f"c{j}": a for j, a in enumerate(coeffs)})
    cases = ((quartic.paper_amplitude, "xas_quartic", coeffs[:5]),
             (quartic.observed_amplitude, "xas_carrier", coeffs[:5]),
             (fifth.paper_amplitude, "xas_quintic", coeffs))
    for method, key, cs in cases:
        assert sp.cancel(method(f, lo, hi, k, cs) - formula(key, **inputs)) == 0


def test_causal_ringdown_and_energy_against_lean():
    from diffgw_reference import kerr_ringdown as ref

    with mp.workdps(42):
        omega, decay, mass, distance, energy = map(mp.mpf, ("0.37", "0.089", "1.7", "20", "0.018"))
        amp = numeric("kerr_energy", omega=omega, decay=decay, mass=mass, distance=distance, energy=energy)
        assert abs(amp - ref.energy_amplitude(mass, distance, energy, omega, decay)) < mp.mpf("1e-38")
        t, onset, f = map(mp.mpf, ("3.7", ".3", ".19"))
        proj = (mp.mpc(".51", "-.38"), mp.mpc("-.34", ".92"))
        args = dict(amplitude=amp, omega=omega, decay=decay, onset=onset, time=t, f=f)
        for key, actual in (("kerr_fourier", ref.direct_class_220_frequency(f, onset, amp, omega, decay, *proj)),
                            ("kerr_time", ref.direct_class_220_time(t, onset, amp, omega, decay, *proj))):
            for p, native_value in zip(proj, actual):
                assert abs(numeric(key, projectionRe=p.real, projectionIm=p.imag, **args) - native_value) < mp.mpf("1e-38")


def test_clock_and_earth_motion_compose_the_direct_class_phase(monkeypatch):
    from diffgw_reference import continuous_wave_direct_class as cw
    from diffgw_reference import continuous_wave_phase_response as response

    # Inspect the phase passed to the actual detector projection.
    monkeypatch.setattr(response, "jks_2f_strain", lambda h, c, phase, plus, cross: phase)
    with mp.workdps(45):
        gps, epoch, ra, dec, f, origin = map(mp.mpf, ("1126259532.7", "1126259462", ".9", "-.32", "41.5", ".61"))
        site = cw.SURVEY_H1_SITE
        v = tuple(map(mp.mpf, site["vertex_ecef"]))
        expected = numeric("cw_delay_phase", gps=gps, epoch=epoch, ra=ra, dec=dec, frequency=f,
                           origin=origin, vertexX=v[0], vertexY=v[1], vertexZ=v[2])
        actual = cw.survey_h1_sample(gps, t0=epoch, ra=ra, dec=dec, f0=f, cos_iota=.3,
                                     psi=.41, phi0=origin, h0=1)
        assert abs(expected - actual) < mp.mpf("1e-37")
