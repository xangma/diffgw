"""Dominant-pair memory from the Lean angular law and sampled-flux rule."""

import mpmath as mp

from tests.lean_values import Variation, number, pushforward, value


def h20_linear_mode(time, start, slope, distance, *, wrt=None):
    slope = number(slope)
    return value("memory_linear", wrt=wrt, time=time, start=start, slopeRe=slope.real,
                 slopeIm=slope.imag, distance=distance)


def plus_from_h20(h20, inclination, *, wrt=None):
    # The distance cancels between h20 and its angular projection.
    return value("memory_plus_from_h20", wrt=wrt, h20=h20, inclination=inclination, distance=1)


def sampled_h20(times, samples, distance, *, sample_tangents=None):
    times = tuple(map(number, times))
    samples = tuple(map(number, samples))
    tangents = (0,) * len(samples) if sample_tangents is None else tuple(map(number, sample_tangents))
    if len(tangents) != len(samples):
        raise ValueError("each memory sample needs one tangent")
    flux = Variation(mp.mpf(0))
    result = [mp.mpf(0)]
    for i in range(len(times) - 1):
        lo, hi = max(0, i-1), min(i+3, len(times))
        if len(times) == 2:
            edge = "two"
        elif i == 0:
            edge = "first"
        elif i == len(times) - 2:
            edge = "last"
        else:
            edge = "interior"
        grid = {f"t{j}": t for j, t in enumerate(times[lo:hi])}
        # |dy/dt|² is the sum for the real and imaginary parts.
        for part in (mp.re, mp.im):
            data = {f"y{j-lo}": Variation(part(samples[j]), part(tangents[j])) for j in range(lo, hi)}
            flux += pushforward("memory_edge_" + edge, **grid, **data)
        h20 = pushforward("memory_h20", flux=flux, distance=distance)
        result.append(h20.value if sample_tangents is None else h20.tangent)
    return result
