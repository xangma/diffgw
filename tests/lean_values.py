"""Evaluate the packaged Lean trees at the test's current mpmath precision."""

import mpmath as mp
from typing import NamedTuple

from diffgw_reference.lean_expressions import numeric, numeric_direction, numeric_partial


def number(x):
    if isinstance(x, (mp.mpf, mp.mpc)):
        return x
    if isinstance(x, complex):
        return mp.mpc(str(x.real), str(x.imag))
    return mp.mpf(str(x))


def value(name, *, wrt=None, **inputs):
    inputs = {key: number(v) for key, v in inputs.items()}
    if wrt is None:
        return numeric(name, **inputs)
    return numeric_partial(name, wrt, **inputs)


class Variation(NamedTuple):
    value: object
    tangent: object = 0

    def __add__(self, other):
        return Variation(self.value + other.value, self.tangent + other.tangent)


def pushforward(name, **inputs):
    """Bind each component's input values and directions to its exported arithmetic."""
    values = {k: v.value if isinstance(v, Variation) else number(v) for k, v in inputs.items()}
    directions = {k: v.tangent for k, v in inputs.items() if isinstance(v, Variation) and v.tangent}
    return Variation(numeric(name, **values), numeric_direction(name, values, directions) if directions else 0)
