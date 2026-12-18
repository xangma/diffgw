"""Eleven smooth physical HM partial derivatives against the Lean carrier."""

import pytest

from scripts import lean_phenomhm_carrier as carrier


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_physical_hm_derivatives(backend):
    pytest.importorskip(backend)
    carrier.check_native_derivatives(carrier.expectations(), backend)
