"""London Eq. (4) (2,1)/(3,3)/(4,4) public Torch/JAX amplitude gates."""

import importlib
import math

import numpy as np
import pytest

from diffgw_reference.lean_expressions import numeric
from scripts import lean_phenomhm_component_vectors as lean


@pytest.fixture(scope="module")
def paper():
    sp = pytest.importorskip("sympy")
    mp = pytest.importorskip("mpmath")
    from diffgw_reference import imrphenomhm_amplitude_ratio as ref
    return sp, mp, ref


@pytest.fixture(params=("torch", "jax"))
def backend(request, reference_device):
    if reference_device != "cpu":
        pytest.fail("This component's frozen FP64 qualification is CPU-only")
    name = request.param
    module = pytest.importorskip(f"{name}wave.approximants.imrphenom_hm")
    if name == "torch":
        torch = pytest.importorskip("torch")

        def array(value):
            return torch.as_tensor(value, dtype=torch.float64)

        yield name, module, array
        return

    jax = pytest.importorskip("jax")
    old_x64 = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        import jax.numpy as jnp

        device = jax.devices("cpu")[0]
        with jax.default_device(device):
            def array(value):
                return jax.device_put(jnp.asarray(value, dtype=jnp.float64), device)

            yield name, module, array
    finally:
        jax.config.update("jax_enable_x64", old_x64)


def test_source_bindings_and_symbolic_reduction(paper):
    sp, _, ref = paper
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    binding = ref.COMPONENT_BINDINGS["hm.amp.beta33.leading.eq4.v1"]
    assert callable(getattr(ref, binding["reference"]))
    for name in ("torch", "jax"):
        module, cls = binding[name]
        assert callable(getattr(importlib.import_module(module), cls))
    assert all(callable(globals()[test]) for test in binding["tests"])
    expected = sp.Rational(3, 4) * sp.sqrt(sp.Rational(5, 7))
    expected *= ref.DELTA * (sp.pi * ref.G) ** sp.Rational(1, 3)
    assert sp.simplify(ref.symbolic_eq4_beta33() - expected) == 0
    assert ref.Y not in ref.symbolic_eq4_beta33().free_symbols


def test_scalar_example_and_domain(paper):
    _, mp, ref = paper
    with mp.workdps(60):
        # pi*g=1 and delta=3/11 give 9/44*sqrt(5/7) by hand.
        observed = ref.beta33_leading(1 / mp.pi, mp.mpf(3) / 11)
        expected = mp.mpf(9) / 44 * mp.sqrt(mp.mpf(5) / 7)
        assert abs(observed - expected) < mp.mpf("1e-55")
        f0, fr, f22, delta = ".02", ".06", ".05", "0.3"
        for join in (f0, fr):
            left, right = ref.beta33_eq5_one_sided_slopes(
                join, f0, fr, f22, delta)
            assert left > 0 and right > 0 and left != right
    for g, delta in ((0, .3), (.02, 0), (.02, 1)):
        with pytest.raises(ValueError):
            ref.beta33_leading(g, delta)


def test_beta44_source_reduction_and_scalar_domain(paper):
    sp, mp, ref = paper
    binding = ref.COMPONENT_BINDINGS["hm.amp.beta44.leading.eq4.v1"]
    assert callable(getattr(ref, binding["reference"]))
    assert all(callable(globals()[test]) for test in binding["tests"])
    expected = sp.Rational(4, 9) * sp.sqrt(sp.Rational(10, 7))
    expected *= (1 - 3 * ref.ETA) * (sp.pi * ref.G) ** sp.Rational(2, 3)
    expression = ref.symbolic_eq4_beta44()
    assert sp.simplify(expression - expected) == 0
    assert ref.Y not in expression.free_symbols
    with mp.workdps(60):
        # pi*g=1 and eta=1/4 leave sqrt(10/7)/9.
        observed = ref.beta44_leading(1 / mp.pi, mp.mpf(1) / 4)
        assert abs(observed - mp.sqrt(mp.mpf(10) / 7) / 9) < mp.mpf("1e-55")
        f0, fr, f22, eta = ".02", ".06", ".045", "0.24"
        for join in (f0, fr):
            left, right = ref.beta44_eq5_one_sided_slopes(
                join, f0, fr, f22, eta)
            assert left > 0 and right > 0 and left != right
    for g, eta in ((0, .24), (.02, 0), (.02, .251)):
        with pytest.raises(ValueError):
            ref.beta44_leading(g, eta)


def test_beta21_source_reduction_and_scalar_domain(paper):
    sp, mp, ref = paper
    binding = ref.COMPONENT_BINDINGS["hm.amp.beta21.1p5pn.eq4.v1"]
    assert callable(getattr(ref, binding["reference"]))
    assert all(callable(globals()[test]) for test in binding["tests"])
    vg = (2 * sp.pi * ref.G) ** sp.Rational(1, 3)
    vx = (2 * sp.pi * ref.X) ** sp.Rational(1, 3)
    v2x = (4 * sp.pi * ref.X) ** sp.Rational(1, 3)
    expected = (sp.sqrt(2) / 3 * ref.symbolic_p21(vg)
                * ref.symbolic_p21(vx) / ref.symbolic_p21(v2x))
    assert sp.simplify(ref.symbolic_eq4_beta21() / expected - 1) == 0
    v = sp.symbols("v")
    coeff = sp.Poly(ref.symbolic_p21(v), v).coeff_monomial(v**4)
    expected_coeff = (
        ref.CHI_A * (sp.Rational(4771, 1344) - sp.Rational(11941, 336) * ref.ETA)
        + ref.DELTA * ref.CHI_S
        * (sp.Rational(4771, 1344) - sp.Rational(2549, 336) * ref.ETA)
        + ref.DELTA * (-sp.pi - sp.I * (sp.Rational(1, 2) + 2 * sp.log(2))))
    assert sp.expand(coeff - expected_coeff) == 0
    with mp.workdps(60):
        # At x=g=1/(2*pi), v_x=v_g=1 and v_2x=2^(1/3).
        x = 1 / (2 * mp.pi)
        delta, eta = mp.mpf(1) / 2, mp.mpf(3) / 16
        def hand_p(v):
            return delta * (v + (mp.mpf(335) / 672 + mp.mpf(117) / 56 * eta) * v**3
                            + (-mp.pi - mp.j * (mp.mpf(1) / 2 + 2 * mp.log(2))) * v**4)
        expected_scalar = mp.sqrt(2) / 3 * abs(hand_p(1)**2 / hand_p(mp.root(2, 3)))
        assert abs(ref.beta21_1p5pn(x, x, 3, 1, 0, 0) - expected_scalar) < mp.mpf("1e-55")
        assert ref.beta21_1p5pn(".02", ".03", 30, 30, ".2", "-.1") > 0
        for join in (".02", ".06"):
            slopes = ref.beta21_eq5_one_sided_slopes(join, ".02", ".06", ".05", 35, 20, ".2", "-.1")
            assert all(mp.isfinite(s) for s in slopes)
    for args in ((0, .02, 35, 20, .2, -.1),
                 (.02, 0, 35, 20, .2, -.1),
                 (.02, .03, 20, 35, .2, -.1),
                 (.02, .03, 35, 20, 1.1, -.1),
                 (.02, .03, 30, 30, .2, .2)):
        with pytest.raises(ValueError):
            ref.beta21_1p5pn(*args)


def assert_public_beta(backend, case, mode, transition, *, value_tolerance=(1e-10, 1e-12),
                       slope_tolerance=(5e-5, 5e-8), **options):
    """Extract the mode's ratio against its public D carrier on the Lean join grid."""
    name, module, array = backend
    m1, m2, chi1, chi2 = case
    args = dict(mass1=m1, mass2=m2, chi1=chi1, chi2=chi2, distance=100.0,
                inclination=0.0, phic=0.0, tc=0.0, f_ref=None)
    grid = np.asarray(lean.physical(case, mode, transition, "betaGrid"))
    mapped = np.asarray(lean.physical(case, mode, transition, "betaMap"))
    m_seconds = (m1 + m2) * float(numeric("solar_seconds"))
    hm = module.IMRPhenomHM(modes=(mode,))
    strain = np.asarray(hm(f=array(grid / m_seconds), hm_mapping_transitions=transition,
                           return_unprojected_modes=True, **options, **args)[2][mode])
    d_waveform = module.IMRPhenomD() if name == "torch" else module.IMRPhenomD.evaluate
    hp, _ = d_waveform(f=array(mapped / m_seconds), **args)
    carrier = np.abs(np.asarray(hp)) / math.sqrt(5.0 / (16.0 * math.pi))
    assert np.all(np.isfinite(carrier)) and np.all(carrier > 0)
    ratio = np.abs(strain) / carrier
    expected = lean.physical(case, mode, transition, "beta")
    np.testing.assert_allclose(ratio, expected, rtol=value_tolerance[0], atol=value_tolerance[1])
    # The four forward-mode derivatives correspond to either side of f0 and f_RD.
    secants = np.r_[np.diff(ratio[1:4]) / np.diff(grid[1:4]),
                    np.diff(ratio[5:8]) / np.diff(grid[5:8])]
    slopes = lean.physical(case, mode, transition, "betaSlopes")
    np.testing.assert_allclose(secants, slopes, rtol=slope_tolerance[0], atol=slope_tolerance[1])


def assert_symmetric_zero(backend, mode, transition, **options):
    """Equal masses and spins cancel odd modes, including both joins."""
    _, module, array = backend
    case = (30.0, 30.0, 0.2, 0.2)
    grid = np.asarray(lean.physical(case, mode, transition, "betaGrid"))[[0, 2, 4, 6, 8]]
    hm = module.IMRPhenomHM(modes=(mode,))
    strain = np.asarray(hm(
        f=array(grid / ((case[0] + case[1]) * float(numeric("solar_seconds")))),
        mass1=case[0], mass2=case[1], chi1=case[2], chi2=case[3], distance=100.,
        inclination=0., phic=0., tc=0., f_ref=None, hm_mapping_transitions=transition,
        return_unprojected_modes=True, **options)[2][mode])
    assert np.all(np.isfinite(strain))
    np.testing.assert_array_equal(strain, np.zeros_like(strain))


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
def test_public_beta33_values_and_one_sided_slopes(backend, variant):
    """Remove only the public D carrier magnitude from the public (3,3) mode."""
    assert_public_beta(backend, (35., 20., .2, -.1), (3, 3), variant,
                       value_tolerance=(5e-11, 5e-13), slope_tolerance=(2e-5, 2e-8))


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
@pytest.mark.parametrize("masses", ((35.0, 20.0), (30.0, 30.0)))
def test_public_beta44_values_and_one_sided_slopes(backend, variant, masses):
    """Measure the public (4,4) factor after removing the public D carrier."""
    assert_public_beta(backend, (*masses, .2, -.1), (4, 4), variant,
                       value_tolerance=(5e-11, 5e-13), slope_tolerance=(3e-5, 3e-8))


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
@pytest.mark.parametrize("case", ((35.0, 20.0, 0.2, -0.1),
                                  (35.0, 20.0, 0.0, 0.0),
                                  (30.0, 30.0, 0.2, -0.1)))
def test_public_beta21_values_and_one_sided_slopes(backend, variant, case):
    """Measure the printed 1.5PN factor through the unprojected public mode."""
    assert_public_beta(backend, case, (2, 1), variant, hm_21_pn_variant="mishra_eq12b")


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
def test_public_beta21_symmetric_zero(backend, variant):
    """The public odd mode takes the zero limit where literal Eq. (4) is 0/0."""
    assert_symmetric_zero(backend, (2, 1), variant, hm_21_pn_variant="mishra_eq12b")


def test_public_beta21_default_and_paper_variant_are_separate(backend):
    """The existing default stays exact while the paper option is observable."""
    _, module, array = backend
    model = module.IMRPhenomHM(modes=((2, 1),))
    args = dict(
        f=array([70.0, 100.0]), mass1=35.0, mass2=20.0,
        chi1=0.2, chi2=-0.1, distance=100.0, inclination=0.0,
        phic=0.0, tc=0.0, f_ref=None, return_unprojected_modes=True,
    )

    def mode(**options):
        return np.asarray(model(**args, **options)[2][(2, 1)])

    default = mode()
    explicit_default = mode(hm_21_pn_variant="binary_compatible")
    paper = mode(hm_21_pn_variant="mishra_eq12b")
    np.testing.assert_array_equal(default, explicit_default)
    assert np.max(np.abs(default - paper)) / np.max(np.abs(default)) > 1e-6
    with pytest.raises(ValueError, match="Unknown HM \\(2,1\\) PN variant"):
        mode(hm_21_pn_variant="unknown")


def test_beta32_source_reduction_and_scalar_domain(paper):
    sp, mp, ref = paper
    binding = ref.COMPONENT_BINDINGS["hm.amp.beta32.1p5pn.eq4.v1"]
    assert callable(getattr(ref, binding["reference"]))
    assert all(callable(globals()[test]) for test in binding["tests"])
    vg = (sp.pi * ref.G) ** sp.Rational(1, 3)
    expected = sp.sqrt(sp.Rational(5, 7)) / 3 * ref.symbolic_p32(vg)
    expression = ref.symbolic_eq4_beta32()
    assert sp.simplify(expression - expected) == 0
    assert ref.X not in expression.free_symbols
    v = sp.symbols("v")
    assert sp.Poly(ref.symbolic_p32(v), v).coeff_monomial(v**3) == 4 * ref.ETA * ref.CHI_S
    with mp.workdps(60):
        observed = ref.beta32_1p5pn(1 / mp.pi, mp.mpf(1) / 4, mp.mpf(1) / 5)
        expected_scalar = mp.sqrt(mp.mpf(5) / 7) * mp.mpf(9) / 60
        assert abs(observed - expected_scalar) < mp.mpf("1e-55")
        nonspin = ref.beta32_1p5pn(1 / mp.pi, mp.mpf(1) / 4, 0)
        assert abs(nonspin - mp.sqrt(mp.mpf(5) / 7) / 12) < mp.mpf("1e-55")
        negative_brace = ref.beta32_1p5pn(1 / mp.pi, mp.mpf(1) / 4, -1)
        assert abs(negative_brace - mp.sqrt(mp.mpf(5) / 7) / 4) < mp.mpf("1e-55")
        for join in (".02", ".06"):
            slopes = ref.beta32_eq5_one_sided_slopes(
                join, ".02", ".06", ".05", ".24", ".1")
            assert all(mp.isfinite(s) for s in slopes)
    for g, eta, cs in ((0, .2, .1), (.02, 0, .1),
                       (.02, .251, .1), (.02, .2, 1.1)):
        with pytest.raises(ValueError):
            ref.beta32_1p5pn(g, eta, cs)


@pytest.mark.parametrize("variant", ("phenomd_runtime", "london_2018"))
@pytest.mark.parametrize("case", ((35.0, 20.0, 0.2, -0.1),
                                  (35.0, 20.0, 0.0, 0.0),
                                  (30.0, 30.0, 0.2, -0.1)))
def test_public_beta32_values_and_one_sided_slopes(backend, variant, case):
    """Measure printed 1.5PN (3,2) via its unprojected public D-carrier mode."""
    assert_public_beta(backend, case, (3, 2), variant, hm_32_pn_variant="mishra_eq12d")


def test_public_beta32_default_and_paper_variant_are_separate(backend):
    """Keep the established binary-compatible default exact."""
    _, module, array = backend
    model = module.IMRPhenomHM(modes=((3, 2),))
    args = dict(f=array([70.0, 100.0]), mass1=35.0, mass2=20.0,
                chi1=0.2, chi2=-0.1, distance=100.0, inclination=0.0,
                phic=0.0, tc=0.0, f_ref=None, return_unprojected_modes=True)

    def mode(**options):
        return np.asarray(model(**args, **options)[2][(3, 2)])

    default = mode()
    explicit_default = mode(hm_32_pn_variant="binary_compatible")
    paper = mode(hm_32_pn_variant="mishra_eq12d")
    np.testing.assert_array_equal(default, explicit_default)
    assert np.max(np.abs(default - paper)) / np.max(np.abs(default)) > 1e-6
    with pytest.raises(ValueError, match="Unknown HM \\(3,2\\) PN variant"):
        mode(hm_32_pn_variant="unknown")
