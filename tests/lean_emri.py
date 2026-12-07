"""Peters–Mathews waveform expectations from the Lean expressions."""

import mpmath as mp

from tests.lean_values import Variation, number, pushforward, value

_FIELDS = ("p", "e", "phase")


def rates(mass, secondary, p, e, *, evaluate=value):
    """Orbital rates for the central and secondary masses in geometric seconds."""
    return {name: evaluate("peters_" + name, mass=mass, secondary=secondary, p=p, e=e)
            for name in _FIELDS}


def _trajectory(times, mass, secondary, state):
    yield state
    for left, right in zip(times, times[1:]):
        terms = dict(state, dt=number(right) - number(left))
        for k in range(4):
            stage = {name: pushforward(f"rk_stage_{k}_{name}", **terms) for name in _FIELDS}
            derivative = rates(mass, secondary, stage["p"], stage["e"], evaluate=pushforward)
            terms.update({f"k{k}_{name}": derivative[name] for name in _FIELDS})
        state = {name: pushforward("rk_result_" + name, **terms) for name in _FIELDS}
        yield state


def _bessel_values(n, arg):
    orders = range(n-2, n+3)
    needed = range(n-3, n+4) if arg.tangent else orders
    bessel = {j: mp.besselj(j, arg.value) for j in needed}
    return {
        f"J{j}": Variation(bessel[j], value("bessel_tangent", previous=bessel[j-1], next=bessel[j+1],
                                             argumentTangent=arg.tangent) if arg.tangent else 0)
        for j in orders
    }


def polarizations(times, mass_solar=1e6, secondary_solar=10, p0=16, e0=0.2,
                  inclination=0.7, periapsis=0, phase0=0, distance_mpc=1000, n_harmonics=5, *, wrt=None):
    if wrt not in (None, "p0", "e0", "phase0", "inclination", "periapsis", "mass_solar", "secondary_solar", "distance_mpc"):
        raise ValueError(f"unknown EMRI derivative coordinate {wrt!r}")
    with mp.workdps(70):
        def seed(name, x, scale=1):
            return Variation(number(x)*scale, scale if name == wrt else 0)

        mass = seed("mass_solar", mass_solar, value("solar_seconds"))
        mu = seed("secondary_solar", secondary_solar, value("solar_seconds"))
        distance = seed("distance_mpc", distance_mpc, value("metres_per_mpc") / 299792458)
        initial = dict(p=seed("p0", p0), e=seed("e0", e0), phase=seed("phase0", phase0))
        observer = dict(inclination=seed("inclination", inclination), periapsis=seed("periapsis", periapsis),
                        distance=distance)
        result = []
        for state in _trajectory(times, mass, mu, initial):
            moments = dict.fromkeys(("difference", "shear", "trace"), Variation(0))
            for n in range(1, n_harmonics + 1):
                bessel = _bessel_values(n, pushforward(f"emri_bessel_arg_{n}", ecc=state["e"]))
                for name in moments:
                    moments[name] += pushforward(f"emri_{name}_{n}", p=state["p"], ecc=state["e"],
                                                 phase=state["phase"], mu=mu, **bessel)
            pair = (pushforward("emri_" + pol, **observer, **moments) for pol in ("plus", "cross"))
            result.append(tuple(v.value if wrt is None else v.tangent for v in pair))
        return result
