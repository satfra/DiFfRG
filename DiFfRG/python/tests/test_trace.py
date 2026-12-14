import math

import numpy as np
import pytest
import sympy as sp

from DiFfRG.model.trace import TraceError, Traced

x, y = sp.symbols("x y")
X, Y = Traced(x), Traced(y)


def test_arithmetic_builds_expressions():
    assert (2 * X + Y / 3 - 1).expr == 2 * x + y / 3 - 1
    assert (X**2).expr == x**2
    assert (1 / X).expr == 1 / x
    assert (-X).expr == -x


def test_numpy_functions():
    assert np.sqrt(X).expr == sp.sqrt(x)
    assert np.tanh(X / Y).expr == sp.tanh(x / y)
    assert np.exp(X).expr == sp.exp(x)
    assert np.arctan2(X, Y).expr == sp.atan2(x, y)
    assert np.square(X).expr == x**2
    assert (np.pi * X).expr == sp.Float(np.pi, 17) * x


def test_where_is_piecewise():
    e = np.where(X < Y, X, Y).expr
    assert e == sp.Piecewise((x, x < y), (y, True))
    assert np.maximum(X, 0.0).expr.has(sp.Piecewise)


def test_object_arrays_use_methods():
    values = np.sqrt(np.array([X, Y], dtype=object))
    assert [v.expr for v in values] == [sp.sqrt(x), sp.sqrt(y)]
    values = np.array([1.0, 2.0]) * X
    assert [str(v.expr) for v in values] == ["1.0*x", "2.0*x"]


def test_fixed_loops_unroll():
    v = X
    for _ in range(3):
        v = v * v + 1
    assert v.expr == ((x**2 + 1) ** 2 + 1) ** 2 + 1


@pytest.mark.parametrize(
    "bad",
    [
        lambda: math.sqrt(X),
        lambda: float(X),
        lambda: bool(X > 0),
        lambda: X if X > 0 else Y,
        lambda: 0 < X < 1,
        lambda: X and Y,
        lambda: list(X),
    ],
)
def test_needs_a_value(bad):
    with pytest.raises(TraceError):
        bad()


def test_math_message_points_to_numpy():
    with pytest.raises(TraceError, match="numpy"):
        math.exp(X)


def test_if_message_points_to_where():
    with pytest.raises(TraceError, match="np.where"):
        if X > 1:
            pass


def test_not_differentiable_functions_are_refused():
    with pytest.raises(TraceError, match="not differentiable"):
        np.expm1(X)
    with pytest.raises(TraceError, match="not supported"):
        np.floor(X)
