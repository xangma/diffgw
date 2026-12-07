"""Scalar mathematical reference for London's HM frequency maps.

The input and output frequencies are positive, dimensionless ``Mf`` values.
No QNM fit or production waveform helper is imported here: the two QNM
frequencies are explicit inputs.  London et al., arXiv:1708.00404v4,
Eq. (5) gives the generic map; Eq. (8) changes only the final phase branch
in its IMRPhenomD application.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


SOURCE = "https://arxiv.org/pdf/1708.00404v4"
COMPONENT_SOURCES = {
    "hm.fmap.eq5.v1": (SOURCE, "Eq. (5), page 2"),
    "hm.fmap.phase.eq8.v1": (SOURCE, "Eq. (8), page 3; Eq. (5) below ringdown"),
    "hm.fmap.selection.london2018.v1": (SOURCE, "paragraph below Eq. (5), page 2"),
}
COMPONENT_BINDINGS = {
    "hm.fmap.eq5.v1": {
        "reference": "eq5_frequency_map",
        "torch": ("torchwave.approximants.imrphenom_hm", "frequency_mapping_amplitude"),
        "jax": ("jaxwave.approximants.imrphenom_hm", "frequency_mapping_amplitude"),
        "tests": ("test_frontend_values_and_joins", "test_frontend_frequency_derivatives"),
    },
    "hm.fmap.phase.eq8.v1": {
        "reference": "eq8_phase_frequency_map",
        "torch": ("torchwave.approximants.imrphenom_hm", "frequency_mapping_phase"),
        "jax": ("jaxwave.approximants.imrphenom_hm", "frequency_mapping_phase"),
        "tests": ("test_frontend_values_and_joins", "test_frontend_frequency_derivatives"),
    },
    "hm.fmap.selection.london2018.v1": {
        "reference": "outer_map_cutoffs",
        "torch": ("torchwave.approximants.imrphenom_hm", "IMRPhenomHM"),
        "jax": ("jaxwave.approximants.imrphenom_hm", "IMRPhenomHM"),
        "tests": ("test_public_transition_selection",),
    },
}

F, F0, FR, F22 = sp.symbols("f f_0 f_RD_lm f_RD_22", positive=True)
M = sp.symbols("m", integer=True, positive=True)


def outer_map_cutoffs(variant: str, f_rd_lm, f_rd_22):
    """Scalar D-carrier outer-map cutoffs from London's printed or runtime pair."""
    rd_lm, rd_22 = mp.mpf(str(f_rd_lm)), mp.mpf(str(f_rd_22))
    if rd_lm <= 0 or rd_22 <= 0:
        raise ValueError("QNM ringdown frequencies must be positive")
    if variant == "phenomd_runtime":
        amp, phase = "0.014", "0.018"
    elif variant == "london_2018":
        amp, phase = "0.018", "0.014"
    else:
        raise ValueError(f"unknown HM outer-map transition setting: {variant}")
    ratio = rd_lm / rd_22
    return mp.mpf(amp) * ratio, mp.mpf(phase) * ratio


def _map_branch(branch, f, f0, fr, f22, m, phase_d_carrier):
    """One source of branch arithmetic for symbolic and mpmath reference inputs."""
    if branch == 0:
        return 2 * f / m
    if branch == 1:
        start = 2 * f0 / m
        return start + (f22 - start) * (f - f0) / (fr - f0)
    return f22 * f / fr if phase_d_carrier else f - (fr - f22)


def branch_expressions(*, phase_d_carrier: bool = False) -> tuple[sp.Expr, ...]:
    """Return the three exact affine branches of Eq. (5) or Eq. (8)."""
    return tuple(_map_branch(i, F, F0, FR, F22, M, phase_d_carrier) for i in range(3))


def symbolic_frequency_map(*, phase_d_carrier: bool = False) -> sp.Piecewise:
    """Use the paper's lower-frequency branch at each join."""
    low, middle, high = branch_expressions(phase_d_carrier=phase_d_carrier)
    return sp.Piecewise((low, F <= F0), (middle, F <= FR), (high, True))


def _checked_inputs(f, f0, f_rd_lm, f_rd_22, m):
    if not isinstance(m, int) or m <= 0:
        raise ValueError("m must be a positive integer")
    f, f0, fr, f22 = (mp.mpf(str(value)) for value in (f, f0, f_rd_lm, f_rd_22))
    if not (f > 0 and f0 > 0 and fr > f0 and f22 > 0):
        raise ValueError("require f>0, 0<f0<f_rd_lm, and f_rd_22>0")
    return f, f0, fr, f22


def _numeric_map(f, f0, f_rd_lm, f_rd_22, m, *, phase_d_carrier):
    f, f0, fr, f22 = _checked_inputs(f, f0, f_rd_lm, f_rd_22, m)
    branch = 0 if f <= f0 else 1 if f <= fr else 2
    return _map_branch(branch, f, f0, fr, f22, m, phase_d_carrier)


def eq5_frequency_map(f, f0, f_rd_lm, f_rd_22, m: int) -> mp.mpf:
    """Evaluate Eq. (5) with arbitrary precision and explicit QNM inputs."""
    return _numeric_map(f, f0, f_rd_lm, f_rd_22, m, phase_d_carrier=False)


def eq8_phase_frequency_map(f, f0, f_rd_lm, f_rd_22, m: int) -> mp.mpf:
    """Evaluate Eq. (5) below ringdown and the Eq. (8) phase branch above."""
    return _numeric_map(f, f0, f_rd_lm, f_rd_22, m, phase_d_carrier=True)


def branch_slopes(f0, f_rd_lm, f_rd_22, m: int, *, phase_d_carrier=False):
    """Return the analytic one-sided derivatives at either join."""
    _, f0, fr, f22 = _checked_inputs(f0, f0, f_rd_lm, f_rd_22, m)
    return (mp.mpf(2) / m,
            (f22 - 2 * f0 / m) / (fr - f0),
            f22 / fr if phase_d_carrier else mp.mpf(1))
