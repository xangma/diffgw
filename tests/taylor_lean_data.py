"""Read Taylor's Lean exports using only the Python standard library."""

import cmath
from functools import cache
from importlib.resources import files
import json
import math
import operator
from pathlib import Path


@cache
def trees():
    catalog = files("diffgw_core.waveform_definitions").joinpath("lean_authority.json")
    fixture = Path(__file__).parent / "data/lean_taylor_carriers.json"
    return json.loads(catalog.read_text())["expressions"] | json.loads(fixture.read_text())["equations"]


def interpret(name, integer, symbol, power, operations):
    def visit(node):
        if isinstance(node, int):
            return integer(node)
        if isinstance(node, str):
            return symbol(node)
        op, *args = node
        if op == "pow":
            return power(visit(args[0]), args[1], args[2])
        return operations[op](*(visit(child) for child in args))
    return visit(trees()[name])


ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
              "neg": operator.neg}


def value(name, **inputs):
    constants = {"pi": math.pi, "gamma": 0.5772156649015328606, "i": 1j}
    operations = ARITHMETIC | {"sin": math.sin, "cos": math.cos, "exp": cmath.exp, "log": math.log}
    return interpret(name, int, (inputs | constants).__getitem__, lambda a, n, d: a**(n/d), operations)


def mode_ratio(l, m, v, delta):
    roots = {f"r{n}": value(f"root{n}") for n in (2, 3, 5, 7)}
    return value(f"ratio{l}{m}", v=v, delta=delta, **roots)


def projection(l, m, iota, phi0):
    half = {"c": value("half_cos", inclination=iota), "s": value("half_sin", inclination=iota)}
    factor = value(f"angular{l}{m}", phi0=phi0)
    return tuple(value("wigner_"+kind, factor=factor, weight=value(f"{kind}{l}{m}", **half))
                 for kind in ("plus", "cross"))
