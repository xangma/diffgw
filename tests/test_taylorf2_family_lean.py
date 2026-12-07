"""Negative controls for the paper-based TaylorF2 kernel proofs."""

import shutil

import pytest

sp = pytest.importorskip("sympy")
from scripts import lean_taylorf2_family as family
from scripts import lean_taylor_carriers as carriers
from scripts.lean_waveform_tools import check_group


pytestmark = pytest.mark.usefixtures("lean_toolchain")


def _change_one_coefficient(monkeypatch, module, method, key):
    original = getattr(module, method)

    def modified(*args, **kwargs):
        values = original(*args, **kwargs)
        return {**values, key: values[key] + 1}

    monkeypatch.setattr(module, method, modified)


def _named(name):
    return next(p for p in family.proofs() if p.theorem == "TaylorF2Family." + name)


def _reject(proof):
    with pytest.raises(RuntimeError, match=r"`grind` failed"):
        check_group(family.PREAMBLE, [proof])


def test_phase_constant_needs_separate_gauge_condition(monkeypatch):
    _change_one_coefficient(monkeypatch, family.base, "coefficients", "phi5")
    check_group(family.PREAMBLE, [_named("nonspinningBalance5")])
    _reject(_named("nonspinningPhaseGauge"))


@pytest.mark.parametrize(("module", "method", "key", "theorem"), [
    (family.base, "coefficients", "phi6_log", "nonspinningBalance6"),
    (family.base, "coefficients", "phi7", "nonspinningBalance7"),
    (family.spin, "spin_corrections", "SS7", "alignedSpinSquaredBalance"),
    (family.spin, "spin_corrections", "SS6", "spinSquared3PN"),
    (family.spin, "spin_corrections", "SO7", "spinOrbit35PN"),
    (family.spin, "spin_corrections", "SSS7", "spinCubic35PN"),
    (family.tidal, "tidal_corrections", "T12", "tidalT12"),
    (family.quadrupole, "quadrupole_corrections", "Q7_cubic", "finiteQuadrupole35PN"),
    (family.eccentric, "pn_terms", 2, "eccentricClock1PN"),
])
def test_kernel_rejects_changed_reference_coefficient(monkeypatch, module, method, key, theorem):
    _change_one_coefficient(monkeypatch, module, method, key)
    _reject(_named(theorem))


def test_signed_harmonic_proof_rejects_sign_flip(monkeypatch):
    original = family.hm.amplitude_ratio

    def altered(l, m, **kwargs):
        value = original(l, m, **kwargs)
        return -value if (l, m) == (4, 3) else value

    monkeypatch.setattr(family.hm, "amplitude_ratio", altered)
    _reject(_named("leadingMode43"))


def test_eccentric_clock_rejects_swapped_frequency_log(monkeypatch):
    ecc = family.eccentric
    original = ecc.pn_terms

    def altered():
        values = original()
        diff = sp.log(ecc.V / ecc.V0) * ecc.V**6
        return {**values, 6: values[6] + diff}

    monkeypatch.setattr(ecc, "pn_terms", altered)
    _reject(_named("eccentricClockOrder6"))


def test_eccentric_clock_rejects_unobservable_phase_offset(monkeypatch):
    ecc = family.eccentric
    original = ecc.phase_expr
    monkeypatch.setattr(ecc, "phase_expr", lambda k: original(k) + ecc.E0**2 / ecc.ETA)
    with pytest.raises(ValueError, match="beyond relative 1PN"):
        family._eccentric_proof()


def test_harmonic_projection_rejects_cross_sign_flip(monkeypatch):
    original = family.hm.projection

    def altered(l, m):
        plus, cross = original(l, m)
        return plus, -cross if (l, m) == (3, 2) else cross

    monkeypatch.setattr(family.hm, "projection", altered)
    _reject(_named("projection32"))


def test_rejects_unscaled_harmonic_reference_and_reversed_cross(tmp_path):
    # Mutate the independent declaration itself. m=3 has distinct orbital and
    # observed reference frequencies, and a common rephasing would mask this.
    formal = tmp_path / "formal"
    formal.mkdir()
    for source in (*carriers.FORMAL.glob("*.lean"), carriers.FORMAL / "lakefile.toml",
                   carriers.FORMAL / "lean-toolchain"):
        shutil.copyfile(source, formal / source.name)
    path = formal / "PhysicalTaylorAuthority.lean"
    text = path.read_text()
    target = "(scale f) (ref.map scale)"
    assert text.count(target) == 1
    projection = "((g*re,g*im),(c*im,-c*re))"
    assert text.count(projection) == 1
    path.write_text(text.replace(target, "(scale f) ref")
                        .replace(projection, "((g*re,g*im),(-c*im,c*re))"))
    # The HM sum projects its signed modes separately. The restricted strain
    # uses project and never calls the orbital harmonic-frequency map.
    checks = (
        (carriers.Case("hm", carriers.HOLE, 73, carriers.REF_HZ, carriers.LOW, ((3, 3),)), "mode_phase"),
        (carriers.Case("quadrupole", carriers.STAR, 147, None), "crossRe"),
    )
    mutated = carriers.lean_values(tuple(case for case, _ in checks), formal)
    for (case, failed_field), row in zip(checks, mutated, strict=True):
        wrong = dict(zip(carriers.fields(case), row, strict=True))
        actual = dict(zip(carriers.fields(case), carriers.scalar_values(case), strict=True))
        with pytest.raises(AssertionError, match=failed_field):
            carriers.compare(case, wrong, actual, "mutated Lean")
