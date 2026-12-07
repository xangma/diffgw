"""London Eq. (3) complex intrinsic modes against both public frontends."""

import importlib

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")
sp = pytest.importorskip("sympy")

from diffgw_reference import imrphenomhm_intrinsic_modes as ref


from scripts import lean_phenomhm_component_vectors as lean


CASE = (35.0, 20.0, 0.2, -0.1)
MODES = ref.SUPPORTED_MODES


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
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        import jax.numpy as jnp

        device = jax.devices("cpu")[0]
        with jax.default_device(device):
            def array(value):
                return jax.device_put(jnp.asarray(value, dtype=jnp.float64), device)

            yield name, module, array
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_source_binding_and_symbolic_eq3():
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    binding = ref.COMPONENT_BINDINGS[ref.COMPONENT]
    assert callable(getattr(ref, binding["reference"]))
    assert callable(getattr(ref, binding["public_adapter"]))
    for name in ("torch", "jax"):
        module, cls = binding[name]
        assert callable(getattr(importlib.import_module(module), cls))
    assert all(callable(globals()[name]) for name in binding["tests"])
    assert sp.simplify(ref.symbolic_eq3() -
                       sp.Abs(ref.BETA) * ref.A22 *
                       sp.exp(sp.I * (ref.KAPPA * ref.PHI22 + ref.OFFSET))) == 0


def test_scalar_paper_assembly_and_zero():
    with mp.workdps(60):
        kwargs = dict(fr_lm=".08", fr22=".06", transition="london_2018")
        def carrier_amplitude(_):
            return mp.mpf(3)

        def carrier_phase(_):
            return mp.mpf(".7")
        result22 = ref.paper_intrinsic_mode(
            ".01", 2, 2, 3, 2, 0, 0, carrier_amplitude, carrier_phase, **kwargs)
        assert abs(result22 - 3 * mp.exp(mp.j * mp.mpf(".7"))) < mp.mpf("1e-55")

        result33 = ref.paper_intrinsic_mode(
            ".01", 3, 3, 3, 2, 0, 0, carrier_amplitude, carrier_phase, **kwargs)
        from diffgw_reference.imrphenomhm_amplitude_ratio import beta33_leading
        expected_amplitude = 3 * beta33_leading(mp.mpf(".02") / 3, mp.mpf(1) / 5)
        expected_phase = mp.mpf(3) / 2 * mp.mpf(".7") + mp.mpf(7) / 2 * mp.pi
        assert abs(result33 - expected_amplitude * mp.exp(mp.j * expected_phase)) < mp.mpf("1e-55")

        # Eq. (4)'s exact symmetric odd-mode quotient is undefined, while
        # the public waveform applies the exchange-symmetry zero.
        for ell, m in ((2, 1), (3, 3), (4, 3)):
            with pytest.raises(ValueError):
                ref.paper_intrinsic_mode(
                    ".01", ell, m, 2, 2, ".2", ".2",
                    carrier_amplitude, carrier_phase, **kwargs)
            assert ref.public_intrinsic_mode(
                ".01", ell, m, 2, 2, ".2", ".2",
                carrier_amplitude, carrier_phase, **kwargs,
                fd_lm=".01", fd22=".008", base_fr22=".061",
                base_fd22=".0081", alpha4=0, alpha5=1) == 0
        with pytest.raises(ValueError, match="frequency_hz"):
            ref.public_intrinsic_mode(
                ".01", 2, 2, 3, 2, 0, 0,
                carrier_amplitude, carrier_phase, tc=".1", **kwargs,
                fd_lm=".01", fd22=".008", base_fr22=".061",
                base_fd22=".0081", alpha4=0, alpha5=1)


@pytest.mark.parametrize("transition", ("london_2018", "phenomd_runtime"))
@pytest.mark.parametrize("reference_frequency", (None, 40.0))
def test_public_complex_modes(backend, transition, reference_frequency):
    name, module, array = backend
    m1, m2, s1, s2 = CASE
    mass_seconds = (m1 + m2) * float(module.MSUN_SEC)
    phic, tc = 0.37, 0.008
    public_args = dict(mass1=m1, mass2=m2, chi1=s1, chi2=s2,
                       distance=100.0, inclination=0.0,
                       f_ref=reference_frequency)
    hm_args = dict(public_args, phic=phic, tc=tc)
    model = module.IMRPhenomHM(modes=MODES)
    for ell, m in MODES:
        def record(part):
            return lean.physical(CASE,(ell,m),transition,part)
        x = np.asarray(record("modeGrid"))
        assert np.all(x > 0)
        frequencies = array(x / mass_seconds)
        native = np.asarray(model(
            f=frequencies, modes=((ell, m),),
            hm_mapping_transitions=transition,
            hm_21_pn_variant="mishra_eq12b",
            hm_32_pn_variant="mishra_eq12d",
            hm_43_pn_variant="mishra_eq12g",
            return_unprojected_modes=True, **hm_args)[2][(ell, m)])
        assert np.all(np.isfinite(native))

        raw = record(f"mode.{int(reference_frequency is not None)}")
        expected = np.asarray([complex(a,b) for a,b in zip(raw[::2],raw[1::2],strict=True)])

        # Every complex sample is checked relative to its own full strain
        # scale, so the gate includes the carrier amplitude as well as phase.
        assert np.all(np.abs(expected) > 0)
        assert np.max(np.abs(native - expected) / np.abs(expected)) < 3e-8
