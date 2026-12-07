"""Source-first London/Mishra (4,3) amplitude gate through public Torch/JAX."""

import importlib

import numpy as np
import pytest

from tests.test_imrphenomhm_amplitude_ratio_math_reference import (
    assert_public_beta, assert_symmetric_zero, backend as backend,
)


@pytest.fixture(scope="module")
def paper():
    sp = pytest.importorskip("sympy")
    mp = pytest.importorskip("mpmath")
    from diffgw_reference import imrphenomhm_amplitude_ratio_43 as ref
    return sp, mp, ref


def test_source_bindings_and_symbolic_reduction(paper):
    sp, _, ref = paper
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    binding = ref.COMPONENT_BINDINGS[ref.COMPONENT]
    assert callable(getattr(ref, binding["reference"]))
    for name in ("torch", "jax"):
        module, cls = binding[name]
        assert callable(getattr(importlib.import_module(module), cls))
    assert all(callable(globals()[test]) for test in binding["tests"])
    v = sp.symbols("v")
    assert sp.expand(sp.Poly(ref.symbolic_p43(v), v).coeff_monomial(v**4) -
                     sp.Rational(5, 2) * ref.ETA * (ref.CHI_A - ref.DELTA * ref.CHI_S)) == 0
    vg = (2 * sp.pi * ref.G / 3) ** sp.Rational(1, 3)
    vx = (2 * sp.pi * ref.X / 3) ** sp.Rational(1, 3)
    vd = (4 * sp.pi * ref.X / 9) ** sp.Rational(1, 3)
    expected = (sp.Rational(3, 4) * sp.sqrt(sp.Rational(3, 35))
                * ref.symbolic_p43(vg) * ref.symbolic_p43(vx) / ref.symbolic_p43(vd))
    assert sp.simplify(ref.symbolic_eq4_beta43() / expected - 1) == 0


def test_scalar_example_domain_and_symmetry(paper):
    _, mp, ref = paper
    with mp.workdps(60):
        x = 1 / mp.pi
        expected = mp.mpf(15) / 64 * mp.sqrt(mp.mpf(3) / 35)
        assert abs(ref.beta43_1p5pn(x, x, 3, 1, 0, 0) - expected) < mp.mpf("1e-55")
        assert ref.beta43_1p5pn(".02", ".03", 30, 30, ".2", "-.1") > 0
        for join in (".02", ".06"):
            slopes = tuple(ref.beta43_eq5_one_sided_slopes(
                join, ".02", ".06", ".05", 35, 20, ".2", "-.1"))
            assert all(mp.isfinite(s) for s in slopes)
    for args in ((0, .02, 35, 20, .2, -.1),
                 (.02, 0, 35, 20, .2, -.1),
                 (.02, .03, 20, 35, .2, -.1),
                 (.02, .03, 35, 20, 1.1, -.1),
                 (.02, .03, 30, 30, .2, .2)):
        with pytest.raises(ValueError):
            ref.beta43_1p5pn(*args)


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
@pytest.mark.parametrize("case", ((35.0, 20.0, 0.2, -0.1),
                                  (35.0, 20.0, 0.0, 0.0),
                                  (30.0, 30.0, 0.2, -0.1)))
def test_public_beta43_values_and_one_sided_slopes(backend, variant, case):
    assert_public_beta(backend, case, (4, 3), variant, hm_43_pn_variant="mishra_eq12g")


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
def test_public_beta43_symmetric_zero(backend, variant):
    assert_symmetric_zero(backend, (4, 3), variant, hm_43_pn_variant="mishra_eq12g")


def test_public_beta43_default_and_paper_variant_are_separate(backend):
    _, module, array = backend
    model = module.IMRPhenomHM(modes=((4, 3),))
    args = dict(f=array([70.0, 100.0]), mass1=35.0, mass2=20.0,
                chi1=0.2, chi2=-0.1, distance=100.0, inclination=0.0,
                phic=0.0, tc=0.0, f_ref=None, return_unprojected_modes=True)

    def mode(**options):
        return np.asarray(model(**args, **options)[2][(4, 3)])

    default = mode()
    explicit_default = mode(hm_43_pn_variant="binary_compatible")
    paper = mode(hm_43_pn_variant="mishra_eq12g")
    np.testing.assert_array_equal(default, explicit_default)
    assert np.max(np.abs(default - paper)) / np.max(np.abs(default)) > 1e-6
    with pytest.raises(ValueError, match=r"Unknown HM \(4,3\) PN variant"):
        mode(hm_43_pn_variant="unknown")
