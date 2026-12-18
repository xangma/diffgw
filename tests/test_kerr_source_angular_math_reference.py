"""Selected Kerr 220 direct-call composition and mirror convention checks."""

import json
import math

import numpy as np
import pytest

from scripts.audit_kerr220_public_angular_gate import MIRROR_HOLDOUT, _native, main


def test_source_spectral_angular_and_carrier_against_independent_scalar(capsys):
    main("source_spectral")
    result = json.loads(capsys.readouterr().out)
    assert result["angular_convention"] == "source_spectral"
    assert len(result["rows"]) == 6
    assert {(row["backend"], row["spin"]) for row in result["rows"]} == {
        (backend, spin) for backend in ("torch", "jax") for spin in (0.35, 0.7, 0.5237)
    }
    for row in result["rows"]:
        assert row["qnm_absolute_error"] <= 1e-8, row
        assert row["angular_ell10_vs_ell12_absolute_error"] < 1e-11, row
        assert row["angular_plus_absolute_error"] < 3e-10, row
        assert row["angular_mirror_absolute_error"] < 3e-10, row
        assert row["td_polarization_relative_l2"] < 3e-9, row
        assert row["fd_polarization_relative_l2"] < 3e-9, row


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("convention", ["source_spectral", "public_compat"])
def test_kerr220_azimuth_and_mirror_in_both_domains(backend, convention):
    """At m=2 a quarter-turn negates each factor. Reflection interchanges them."""
    case = MIRROR_HOLDOUT
    reflected = dict(case, inclination=math.pi - case["inclination"], phase=case["phase"] + math.pi / 2)
    _, angular, td, fd = _native(backend, case, convention)
    _, reflected_angular, reflected_td, reflected_fd = _native(backend, reflected, convention)
    assert abs(angular[1]) > abs(angular[0])
    np.testing.assert_allclose(reflected_angular, -np.asarray(angular[::-1]), rtol=0, atol=3e-13)
    for (hp, hc), actual in ((td, reflected_td), (fd, reflected_fd)):
        # Reflection reverses only cross, so after the quarter-turn only plus flips.
        np.testing.assert_allclose(actual, (-hp, hc), rtol=3e-12, atol=0)
