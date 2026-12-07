"""Coordinate contracts for the portable Lean derivative evaluator."""

import pytest

mp = pytest.importorskip("mpmath")
from diffgw_reference.taylor_gradients import angular_weights, waveform


def test_unknown_axis_rejected_and_inactive_axes_stay_zero():
    point = dict(f="40", M_sec=".0002", D_sec="1e16", delta="0", chi1=".31")
    with pytest.raises(ValueError, match="chi11"):
        waveform(point, family="spin", axes=("chi11",))
    _, jac = waveform(point, family="spin", spin=(), axes=iter(("chi1", "f_ref", "delta")))
    assert all(slope == 0 for row in jac.values() for slope in row.values())


def test_angular_axes_accept_an_iterator_and_preserve_requested_names():
    args = dict(inclination=".61", phi0="-.21")
    with pytest.raises(ValueError, match="inclnation"):
        angular_weights((3, 2), **args, axes="inclnation")
    with mp.workdps(80):
        values, jac = angular_weights((3, 2), **args, axes=iter(("inclination", "phi0")), dps=80)
        for key, value in values.items():
            assert set(jac[key]) == {"inclination", "phi0"}
            assert jac[key]["inclination"] != 0
            assert abs(jac[key]["phi0"] + 2j * value) < mp.mpf("1e-77")
