"""Shared circular-orbit constants and continuous-wave timing conventions."""

import math
from typing import Literal


AU_SI = 149597870700.0
SIDEREAL_YEAR_SEC = 365.256363004 * 86400.0
OMEGA_ORBIT = 2.0 * math.pi / SIDEREAL_YEAR_SEC
OBLIQUITY_RAD = 0.4090928042223289

PhaseModel = Literal["barycentric", "jks"]


def phase_cycles(dt, delay, f0, f1, f2, phase_model: PhaseModel):
    """GW cycles since the frequency epoch, using the caller's tensor arithmetic.

    Jaranowski, Królak & Schutz (gr-qc/9804014v1) Eq. (122) gives the
    intrinsic phase polynomial. Eq. (14) keeps only the linear delay term.
    Grouping by frequency derivative gives the same f0 term in both models.
    """
    arrival = dt + delay
    if phase_model == "barycentric":
        return f0 * arrival + 0.5 * f1 * arrival**2 + (1.0 / 6.0) * f2 * arrival**3
    if phase_model == "jks":
        return f0 * arrival + f1 * dt * (0.5 * dt + delay) + f2 * dt**2 * (dt / 6.0 + 0.5 * delay)
    raise ValueError(f"phase_model must be 'barycentric' or 'jks', got {phase_model!r}")
