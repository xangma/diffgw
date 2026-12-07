"""Scalar sampling rules for inverse Fourier waveform generation."""

import math

from .constants import MSUN_SEC, PI


def inverse_fft_grid(duration, delta_t, f_lower, t_pad, min_chirp_mass):
    """Return sample count, realized duration in seconds, and bin spacing in Hz.

    Automatic duration uses the lowest chirp mass in the batch, in solar masses.
    """
    if duration is None:
        # Newtonian time to merger, with room for centering and FFT padding.
        tau0 = (
            (5.0 / 256.0) * (min_chirp_mass * MSUN_SEC) ** (-5.0 / 3.0)
            * (PI * f_lower) ** (-8.0 / 3.0)
        )
        estimate = max(2.0, 1.2 * tau0 + 2.0 * t_pad + 1.0)
        required = math.ceil(estimate / delta_t)
        n_samples = 1 << (required - 1).bit_length()
    else:
        n_samples = math.ceil(float(duration) / delta_t)
    realized_duration = n_samples * delta_t
    return n_samples, realized_duration, 1.0 / realized_duration


def on_frequency_grid(parameter, frequencies):
    """Align a source parameter with the last axis of a shared or per-source grid."""
    if parameter.ndim and (frequencies.ndim == 1 or frequencies.ndim > parameter.ndim):
        return parameter[..., None]
    return parameter
