"""Numerical bindings of the Lean Kerr energy, causal mode and Fourier transform.

SourceCompositions.kerrEnergy/kerrTime/kerrFourier take geometric seconds and
one complex angular projection. The direct class uses the native pair amplitude.
The public-compatible carrier supplies a positive mode and its reflected partner
in the exp(−iωt) convention. DetectorAuthority.mirrorProjection pairs them.
"""

from functools import partial

import mpmath as mp

from .lean_expressions import numeric, numeric_partial


def energy_amplitude(mass_seconds, distance_seconds, energy, omega, decay):
    return numeric("kerr_energy", mass=mass_seconds, distance=distance_seconds,
                   energy=energy, omega=omega, decay=decay)


def pair_amplitude(mass_seconds, distance_mpc, energy, omega, decay):
    return numeric("kerr_pair_amplitude", mass=mass_seconds, distance=distance_mpc,
                   energy=energy, omega=omega, decay=decay)


def public_projections(positive, mirror):
    """Express both public polarizations in the Lean carrier's exp(+iωt) convention."""
    angular = dict(positive=positive, mirror=mirror)
    plus = -mp.conj(numeric("mirror_plus", **angular))
    cross = mp.conj(numeric("mirror_cross", **angular))
    return plus, cross


def public_220_mode(mass_solar, distance_mpc, energy, qnm, positive, mirror):
    """Bind a supplied dimensionless QNM (negative imaginary part) and angular pair."""
    mass_seconds = mass_solar * numeric("solar_seconds")
    omega, decay = mp.re(qnm) / mass_seconds, -mp.im(qnm) / mass_seconds
    amplitude = pair_amplitude(mass_seconds, distance_mpc, energy, omega, decay)
    return amplitude, omega, decay, *public_projections(positive, mirror)


def _polarizations(key, plus, cross, *, derivative=None, **inputs):
    evaluate = partial(numeric, key) if derivative is None else partial(numeric_partial, key, derivative)
    return tuple(evaluate(projectionRe=mp.re(p), projectionIm=mp.im(p), **inputs)
                 for p in (plus, cross))


def time_polarizations(time, onset, amplitude, omega, decay, plus, cross):
    key = "kerr_time" if time >= onset else "kerr_time_before"
    return _polarizations(key, plus, cross, amplitude=amplitude, omega=omega, decay=decay,
                          time=time, onset=onset)


def frequency_polarizations(frequency, onset, amplitude, omega, decay, plus, cross):
    return _polarizations("kerr_fourier", plus, cross, amplitude=amplitude, omega=omega, decay=decay,
                          f=frequency, onset=onset)


def direct_class_polarizations(domain, sample, onset, mass_seconds, distance_mpc, energy_fraction,
                               omega, decay, plus, cross, *, derivative=None):
    """Full direct 220 strain or its distance (Mpc) / energy_fraction partial.

    KerrDerivatives binds the pair normalization, SI conversion and causal
    carrier before differentiation. QNM rates and angular projections are inputs.
    """
    if derivative not in (None, "distance", "energy_fraction"):
        raise ValueError(f"Unknown Kerr extrinsic derivative {derivative!r}")
    if domain == "time":
        key = "kerr_pair_time" if sample >= onset else "kerr_pair_time_before"
        coordinate = {"time": sample}
    elif domain == "frequency":
        key, coordinate = "kerr_pair_fourier", {"f": sample}
    else:
        raise ValueError(f"Unknown Kerr domain {domain!r}")
    parameter = "energy" if derivative == "energy_fraction" else derivative
    return _polarizations(key, plus, cross, derivative=parameter, onset=onset,
                          mass=mass_seconds, distance=distance_mpc, energy=energy_fraction,
                          omega=omega, decay=decay, **coordinate)
