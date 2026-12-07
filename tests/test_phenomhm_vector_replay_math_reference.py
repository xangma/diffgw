"""Binary64 HM fixture replay preserves C¹ attachment and complex projection."""

import cmath
import math

import pytest

from scripts import lean_phenomhm_component_vectors as component
from scripts import lean_phenomhm_waveform_vectors as waveform
from scripts.phenom_test_vectors import compare_values


def test_first_post_join_phase_replay():
    key = "0.ring"
    mac = component.records()[key].copy()
    linux = mac.copy()
    # Both results came from attachedRing at join+1e-4. The corresponding
    # 75-digit evaluation of the source equation gives 1.2825751733755057e-5.
    mac[2], linux[2] = 1.2825751740139272e-5, 1.2825751730046336e-5
    with pytest.raises(ValueError):
        compare_values(mac, linux, key)
    component._compare_components({key: mac}, {key: linux}, "HM")
    for i, error in ((1, 1e-16), (2, 1e-13), (3, 1e-8)):
        wrong = linux.copy()
        wrong[i] += error
        with pytest.raises(ValueError, match="ring"):
            component._compare_components({key: mac}, {key: wrong}, "HM")


def _rotated(row, angle, *, include_raw=True):
    rotation = cmath.rect(1., angle)
    plus, cross, raw = waveform.strain(row)
    values = (plus * rotation, cross * rotation, raw * rotation if include_raw else raw)
    return [part for z in values for part in (z.real, z.imag)]


def test_near_axis_quadrature_tracks_single_raw_mode():
    key = "0.1.0.4.23.2"
    row = waveform.records()[key]
    angle = 2.**-45
    rotated = _rotated(row, angle)
    with pytest.raises(ValueError):
        compare_values(row, rotated, key)
    waveform._compare_waveforms({key: row}, {key: rotated}, "HM")

    # Reject an incoherent polarization, a larger common phase error, and
    # an overall amplitude error, even on a small Cartesian quadrature.
    for wrong in (_rotated(row, angle, include_raw=False), _rotated(row, angle * 8),
                  [1.00000001 * x for x in rotated]):
        with pytest.raises(ValueError):
            waveform._compare_waveforms({key: row}, {key: wrong}, "HM")


def test_phase_replay_keeps_zeros_shape_and_non_strain_values():
    key = "0.1.0.4.23.2"
    row = [0., 1., -1., 0., .8, .6]
    rotated = _rotated(row, 2.**-45)
    for wrong in (rotated, row[:-1], [math.inf, *row[1:]]):
        with pytest.raises(ValueError):
            waveform._compare_waveforms({key: row}, {key: wrong}, "HM")
    with pytest.raises(ValueError):
        waveform._compare_waveforms({key: row}, {}, "HM")
    grid = [200., 350.]
    with pytest.raises(ValueError):
        waveform._compare_waveforms({"0.1.0.4.grid": grid}, {"0.1.0.4.grid": [200., 350.0000001]}, "HM")
