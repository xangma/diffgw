"""Common parameter names for waveform generators and their callers."""

from collections.abc import Mapping
from functools import wraps
from typing import Any


_PARAMETER_NAME_MAP = {
    "mass_1": "mass1",
    "m1": "mass1",
    "mass_2": "mass2",
    "m2": "mass2",
    "spin_1z": "spin1z",
    "spin_2z": "spin2z",
    "spin_1x": "spin1x",
    "spin_1y": "spin1y",
    "spin_2x": "spin2x",
    "spin_2y": "spin2y",
    "s1z": "spin1z",
    "s2z": "spin2z",
    "s1x": "spin1x",
    "s1y": "spin1y",
    "s2x": "spin2x",
    "s2y": "spin2y",
    "chi_1": "chi1",
    "chi_2": "chi2",
    "luminosity_distance": "distance",
    "dist": "distance",
    "theta_jn": "inclination",
    "inc": "inclination",
    "iota": "inclination",
    "phase": "phic",
    "coa_phase": "phic",
    "phi_c": "phic",
    "geocent_time": "tc",
    "t_c": "tc",
    "time": "tc",
    "lambda_1": "lambda1",
    "lambda_2": "lambda2",
    "flow": "f_lower",
    "f_low": "f_lower",
    "f_min": "f_lower",
    "fmin": "f_lower",
    "fhigh": "f_final",
    "f_max": "f_final",
    "fmax": "f_final",
    "df": "delta_f",
    "deltaf": "delta_f",
    "dt": "delta_t",
    "deltat": "delta_t",
    "freqs": "sample_frequencies",
    "frequencies": "sample_frequencies",
}


def normalize_waveform_params(
    params: Mapping[str, Any], *overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Normalize aliases within each input layer, giving later layers precedence."""
    return {
        _PARAMETER_NAME_MAP.get(name, name): value
        for layer in (params, *overrides) if layer is not None
        for name, value in layer.items()
    }


def accept_waveform_aliases(function):
    """Resolve direct-call aliases before Python binds positional arguments and defaults."""
    @wraps(function)
    def call(*args, **kwargs):
        for alias in tuple(kwargs):
            name = _PARAMETER_NAME_MAP.get(alias)
            if name is not None:
                if name in kwargs:
                    raise TypeError(f"{function.__name__}() got multiple values for argument {name!r}")
                kwargs[name] = kwargs.pop(alias)
        return function(*args, **kwargs)

    return call
