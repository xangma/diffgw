"""HM values and directional derivatives across the joins and phase cutoff."""

import pytest

from scripts import lean_phenomhm_carrier as carrier


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_physical_hm_joins(backend):
    pytest.importorskip(backend)
    carrier.check_native_joins(carrier.expectations(), backend)
