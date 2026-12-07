"""Exercise the TaylorF2 dispatch examples shown in the coverage table."""

import json
from pathlib import Path

import numpy as np
import pytest

from diffgw import get_fd_waveform


INVENTORY = Path(__file__).resolve().parents[1] / "docs" / "waveforms" / "coverage.json"


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize(("model_id", "control"), [
    ("taylorf2-aligned-bh-spin-3.5pn/v1", {"spin_order": 7}),
    ("taylorf2-adiabatic-quadrupolar-tides-6.5pn/v1", {"tidal_order": 12}),
    ("taylorf2-spin-induced-quadrupole-3.5pn/v1", {"quad_monopole1": 1, "quad_monopole2": 1}),
])
def test_taylorf2_coverage_example_selects_extension(backend, model_id, control):
    pytest.importorskip(backend)
    records = json.loads(INVENTORY.read_text())
    example = next(record["dispatch_example"] for record in records if record["id"] == model_id)
    table = INVENTORY.with_suffix(".md").read_text()
    row = next(line for line in table.splitlines() if line.startswith(f"| [{model_id}]"))
    assert f"via `{example['approximant']}`" in row
    inputs = dict(backend=backend, mass1=1.6, mass2=1.3, sample_frequencies=[70.0, 180.0, 350.0])
    inputs.update(example["kwargs"])
    hp, _ = get_fd_waveform(example["approximant"], **inputs)
    hp_control, _ = get_fd_waveform(example["approximant"], **(inputs | control))
    hp, hp_control = np.asarray(hp), np.asarray(hp_control)
    assert np.isfinite(hp).all() and np.isfinite(hp_control).all()
    assert not np.allclose(hp, hp_control, rtol=1e-10, atol=0)
