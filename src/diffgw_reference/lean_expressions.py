"""Interpret the scalar expression trees serialized by the Lean specification."""

from functools import lru_cache
from importlib.resources import files
import json
import operator


@lru_cache(maxsize=1)
def authority():
    resource = files("diffgw_core.waveform_definitions").joinpath("lean_authority.json")
    return json.loads(resource.read_text(encoding="utf-8"))


_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
_UNARY = {"sin", "cos", "exp", "log", "floor"}


def _decode(node, ctx, integer, power, constant, variable):
    if isinstance(node, int):
        return integer(node)
    if isinstance(node, str):
        if node in {"pi", "gamma", "i"}:
            return constant(node)
        return variable(node)
    op, *args = node

    def child(value):
        return _decode(value, ctx, integer, power, constant, variable)

    if op == "pow":
        value, numerator, denominator = args
        if denominator <= 0:
            raise ValueError("invalid rational exponent in Lean export")
        return power(child(value), numerator, denominator)
    if op == "neg" or op in _UNARY:
        (value,) = args
        return ctx(op, child(value))
    left, right = args
    if op not in _BINARY:
        raise ValueError(f"unknown operator in Lean export: {op!r}")
    return ctx(op, child(left), child(right))


def _tree(name, parameter):
    if parameter is None:
        return authority()["expressions"][name]
    return authority()["partials"][name][parameter]


@lru_cache(maxsize=None)
def _template(name, parameter=None):
    import sympy as sp

    inputs = {}

    def variable(key):
        if key not in inputs:
            inputs[key] = sp.Dummy(key)
        return inputs[key]

    constants = {"pi": sp.pi, "gamma": sp.EulerGamma, "i": sp.I}
    ops = {**_BINARY, "neg": operator.neg, **{key: getattr(sp, key) for key in _UNARY}}
    expression = _decode(
        _tree(name, parameter), lambda op, *args: ops[op](*args),
        sp.Integer, lambda v, n, d: v**sp.Rational(n, d), constants.__getitem__, variable,
    )
    return expression, inputs


def formula(name, **values):
    """Bind an exact Lean expression to SymPy scalars."""
    return _bind(_template(name), values)


def formula_partial(name, parameter, **values):
    """Bind the partial derivative already computed by Lean to symbolic inputs."""
    return _bind(_template(name, parameter), values)


def _bind(template_and_inputs, values):
    import sympy as sp

    template, inputs = template_and_inputs
    return template.xreplace({symbol: sp.sympify(values[key]) for key, symbol in inputs.items()})


@lru_cache(maxsize=None)
def _numeric(name, parameter=None, *, direction=False):
    import mpmath as mp

    ops = {**_BINARY, "neg": operator.neg, **{key: getattr(mp, key) for key in _UNARY}}
    constants = {"pi": mp.pi, "gamma": mp.euler, "i": mp.j}

    def apply(op, first, *rest):
        fn = ops[op]
        if not rest:
            return lambda values: fn(first(values))
        (second,) = rest
        return lambda values: fn(first(values), second(values))

    def power(base, n, d):
        if d == 1:
            return lambda values: base(values)**n
        return lambda values: base(values)**(mp.mpf(n)/d)

    tree = authority()["directions"][name] if direction else _tree(name, parameter)
    return _decode(tree, apply, lambda n: lambda _: mp.mpf(n),
                   power, lambda key: lambda _: constants[key], operator.itemgetter)


def numeric(name, **values):
    """Evaluate at the caller's mpmath working precision, including complex inputs."""
    return _numeric(name)(values)


def numeric_partial(name, parameter, **values):
    """Evaluate a Lean-exported partial at the caller's mpmath precision."""
    return _numeric(name, parameter)(values)


def numeric_direction(name, values, tangents):
    """Evaluate the total differential exported by Lean along the supplied direction."""
    if tangents.keys() - values.keys():
        raise ValueError("a tangent has no corresponding input value")
    inputs = values | {"d:" + key: tangents.get(key, 0) for key in values}
    return _numeric(name, direction=True)(inputs)
