"""Check the HM reference boundary and resolve bindings across all conventions."""

import ast
from pathlib import Path

from tests import test_imrphenomhm_waveform_math_reference as published
from tests import test_imrphenomhm_waveform_orbital_math_reference as orbital
from tests import test_imrphenomhm_waveform_spa_math_reference as spa
from diffgw_reference import imrphenomhm_waveform as ref


def test_independent_reference_import_boundary():
    """The complete oracle may share data, never production evaluators/fits."""
    tree = ast.parse(Path(ref.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith(("torch", "jax")) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith(("torch", "jax"))
            if module.startswith("diffgw_core"):
                assert module in {"diffgw_core.qnm_data", "diffgw_core.kerr_qnm_220_data",
                                  "diffgw_core.hm_qnm_n61_data"}
    assert set(ref.COMPONENT_BINDINGS) == set(ref.COMPONENT_SOURCES)
    modules = (published, orbital, spa)
    for binding in ref.COMPONENT_BINDINGS.values():
        assert callable(getattr(ref, binding["reference"]))
        for name in binding["tests"]:
            matches = [module for module in modules if callable(getattr(module, name, None))]
            assert len(matches) == 1, (name, matches)
