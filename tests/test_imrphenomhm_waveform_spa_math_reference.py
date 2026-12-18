"""HM SPA/SXS conventions, derivatives, symmetry and mode projections."""

import numpy as np
import pytest

from tests.test_imrphenomhm_waveform_math_reference import (
    CASES, MODES, _arguments, _assert_close, _complete_modes_and_projection,
    _orbital_reference_derivatives, _smooth_derivatives, hm_backend as hm_backend,
)
from scripts import lean_phenomhm_waveform_vectors as lean
from diffgw_reference import imrphenomhm_waveform as ref


@pytest.mark.parametrize("transition", ("london_2018", "phenomd_runtime"))
@pytest.mark.parametrize("phase,reference_frequency,inclination", (
    ("legacy", None, .93), ("legacy", 40., 2.2),
    ("orbital", None, 2.2), ("orbital", 40., .93),
))
def test_spa_complete_modes_and_projection(backend, transition, phase,
                                           reference_frequency, inclination):
    """Independent full complex comparisons across joins and both hemispheres."""
    _complete_modes_and_projection(backend, CASES[0], transition, reference_frequency,
                                   phase, "spa_sxs_v1", inclination)


@pytest.mark.parametrize("geometric_frequency", (.005, .035, .12))
@pytest.mark.parametrize("transition", ("london_2018", "phenomd_runtime"))
def test_spa_smooth_derivatives(backend, geometric_frequency, transition):
    _smooth_derivatives(backend, geometric_frequency, transition, "spa_sxs_v1")


def test_spa_reference_derivatives(backend):
    _orbital_reference_derivatives(backend, "spa_sxs_v1")


def _lean_spa_factor(group, phase):
    """Divide out the common carrier at the first unequal-mass single-mode bin."""
    label = lean.key(CASES[0], "london_2018", 40., group)

    def raw(convention):
        choice = lean.OPTIONS.index((phase, convention, .93))
        _, _, mode = lean.strain(lean.records()[f"{label}.0.{choice}"])
        return mode

    return raw("spa_sxs_v1") / raw("legacy")


def test_spa_factor_tracks_lean_raw_modes(monkeypatch):
    # A synthetic rotation distinguishes the raw-mode ratio from a symbolic law.
    label = lean.key(CASES[0], "london_2018", 40., 0)
    rows = {}
    for convention, raw in (("legacy", 1j), ("spa_sxs_v1", 1.)):
        choice = lean.OPTIONS.index(("orbital", convention, .93))
        rows[f"{label}.0.{choice}"] = [0., 0., 0., 0., raw.real, raw.imag]
    monkeypatch.setattr(lean, "records", lambda: rows)
    assert _lean_spa_factor(0, "orbital") == -1j


@pytest.mark.parametrize("phase", ("legacy", "orbital"))
@pytest.mark.parametrize("calibration", ("inherited", "published"))
def test_spa_reductions_projection_and_masks(backend, phase, calibration):
    """An exact opt-in default, a once-only factor, and the public mode returns."""
    _, native, array = backend
    frequencies = array((-10., 0., 20., 90., 210.))
    arguments = _arguments(CASES[0], "london_2018", 40.) | dict(
        calibration=calibration, hm_reference_phase=phase)
    default = native(f=frequencies, **arguments)
    legacy = native(f=frequencies, hm_phase_convention="legacy", **arguments)
    actual = native(f=frequencies, hm_phase_convention="spa_sxs_v1", **arguments)
    for index in (0, 1):
        np.testing.assert_array_equal(default[index], legacy[index])
        np.testing.assert_array_equal(np.asarray(actual[index])[:2], np.zeros(2))
    for group, mode in enumerate(MODES):
        np.testing.assert_array_equal(default[2][mode], legacy[2][mode])
        if mode[1] == 2:
            np.testing.assert_array_equal(actual[2][mode], legacy[2][mode])
        factor = _lean_spa_factor(group, phase)
        _assert_close(actual[2][mode], factor * np.asarray(legacy[2][mode]), rtol=2e-14)
        np.testing.assert_array_equal(np.asarray(actual[2][mode])[:2], np.zeros(2))
    arguments.pop("return_unprojected_modes")
    projected = native(f=frequencies, return_modes=True,
                       hm_phase_convention="spa_sxs_v1", **arguments)
    for index in (0, 1):
        np.testing.assert_array_equal(projected[index], actual[index])
        _assert_close(sum(np.asarray(value[index]) for value in projected[2].values()),
                      actual[index], rtol=2e-14)
    # Check each returned projection against independent Wigner coefficients.
    spec = ref.compose(*CASES[0])
    if calibration == "published":
        for mode in MODES:
            expected = np.asarray([lean.strain(lean.records()[f"spaMode.{MODES.index(mode)}.{j}.{int(phase == 'orbital')}"]) for j in range(3)])
            for index in (0, 1):
                _assert_close(np.asarray(projected[2][mode][index])[2:], expected[:,index])
    with pytest.raises(ValueError, match="HM phase convention"):
        native(f=frequencies, hm_phase_convention="unknown", **arguments)
    with pytest.raises(ValueError, match="hm_phase_convention"):
        spec.evaluate(90., hm_phase_convention="unknown")
    assert spec.evaluate(90.) == spec.evaluate(90., hm_phase_convention="legacy")


def test_spa_symmetry_and_carrier_rejection(backend):
    """All odd-mode signs reverse on body exchange; symmetric zeros survive."""
    from importlib import import_module
    name, native, array = backend
    frequencies = array((20., 90., 210.))
    arguments = _arguments(CASES[0], "london_2018", 40.) | dict(
        hm_reference_phase="orbital", hm_phase_convention="spa_sxs_v1")
    original = native(f=frequencies, **arguments)
    swapped = arguments | dict(mass1=CASES[0][1], mass2=CASES[0][0],
                               chi1=CASES[0][3], chi2=CASES[0][2])
    exchanged = native(f=frequencies, **swapped)
    for mode in MODES:
        _assert_close(exchanged[2][mode], (-1)**mode[1] * np.asarray(original[2][mode]),
                      rtol=2e-10)
    symmetric = native(f=frequencies, **(arguments | dict(mass1=30., mass2=30.,
                                                         chi1=.2, chi2=.2)))
    for mode in ((2, 1), (3, 3), (4, 3)):
        np.testing.assert_array_equal(symmetric[2][mode], np.zeros(3))
    d_class = import_module(f"{name}wave.approximants.imrphenomd").IMRPhenomD
    class DerivedD(d_class):
        pass
    arguments.update(calibration="inherited", hm_reference_phase="legacy")
    with pytest.raises(ValueError, match="SPA/SXS HM phase convention requires the native D carrier"):
        if name == "torch":
            type(native)(base_22=DerivedD())(f=frequencies, **arguments)
        else:
            native(f=frequencies, base_22=DerivedD, **arguments)
