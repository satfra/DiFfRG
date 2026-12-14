"""Symbolic tracing of model hooks.

A hook is an ordinary Python function. It is called once with `Traced` values in place of numbers; every
operation on them, including numpy functions such as `np.sqrt`, builds a sympy expression instead of computing
a value. The expressions are later printed as C++.
"""

import numbers

import numpy as np
import sympy as sp


class TraceError(Exception):
    """A hook does something that cannot be translated to C++."""


def _not_a_number(what):
    return TraceError(
        f"{what} on a traced value: its value is only known when the compiled flow runs. "
        "Use numpy functions (np.sqrt, np.exp, np.tanh, ...) instead of the math module or float()."
    )


_CONTROL_FLOW_MESSAGE = (
    "A traced value was used where Python needs True or False (`if`, `while`, `and`, `or`, `not`, a chained "
    "comparison like `a < b < c`, ...). Its value is only known when the compiled flow runs. Use "
    "np.where(condition, a, b) for a choice, and np.logical_and / np.logical_or / np.logical_not to combine "
    "conditions."
)


def to_expr(value, what="value"):
    """Convert a hook value (Traced, Python or numpy number) to a sympy expression."""
    if isinstance(value, Traced):
        return value.expr
    if isinstance(value, (bool, np.bool_)):
        raise TraceError(f"{what} is a bool ({value}); expected a number.")
    if isinstance(value, numbers.Integral):
        return sp.Integer(int(value))
    if isinstance(value, numbers.Real):
        return sp.Float(float(value), 17)
    if isinstance(value, sp.Basic):
        return value
    raise TraceError(f"{what} has type {type(value).__name__}; expected a number or a traced expression.")


def _heaviside(x, h0=0.5):
    return sp.Piecewise((0, x < 0), (h0, sp.Eq(x, 0)), (1, True))


def _sign(x):
    return sp.Piecewise((1, x > 0), (-1, x < 0), (0, True))


def _maximum(a, b):
    return sp.Piecewise((a, a >= b), (b, True))


def _minimum(a, b):
    return sp.Piecewise((a, a <= b), (b, True))


def _where(condition, a, b):
    if not is_condition(condition):
        raise TraceError("np.where needs a condition (e.g. a comparison like x[0] > 0) as first argument, got a number.")
    return sp.Piecewise((a, condition), (b, True))


# numpy ufunc name -> function of sympy expressions
_UFUNCS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "true_divide": lambda a, b: a / b,
    "divide": lambda a, b: a / b,
    "negative": lambda a: -a,
    "positive": lambda a: a,
    "power": lambda a, b: a**b,
    "float_power": lambda a, b: a**b,
    "square": lambda a: a**2,
    "reciprocal": lambda a: 1 / a,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "exp": sp.exp,
    "exp2": lambda a: 2**a,
    "log": sp.log,
    "log2": lambda a: sp.log(a, 2),
    "log10": lambda a: sp.log(a, 10),
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "arctan2": sp.atan2,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "arcsinh": sp.asinh,
    "arccosh": sp.acosh,
    "arctanh": sp.atanh,
    "absolute": sp.Abs,
    "fabs": sp.Abs,
    "hypot": lambda a, b: sp.sqrt(a**2 + b**2),
    "sign": _sign,
    "heaviside": _heaviside,
    "maximum": _maximum,
    "minimum": _minimum,
    "fmax": _maximum,
    "fmin": _minimum,
    "less": lambda a, b: sp.Lt(a, b),
    "less_equal": lambda a, b: sp.Le(a, b),
    "greater": lambda a, b: sp.Gt(a, b),
    "greater_equal": lambda a, b: sp.Ge(a, b),
    "equal": lambda a, b: sp.Eq(a, b),
    "not_equal": lambda a, b: sp.Ne(a, b),
    "logical_and": sp.And,
    "logical_or": sp.Or,
    "logical_not": sp.Not,
}

# Functions the AD types of DiFfRG cannot differentiate: refused with an explanation.
_NOT_DIFFERENTIABLE = {
    "expm1": "write np.exp(x) - 1",
    "log1p": "write np.log(1 + x)",
}

# numpy functions (not ufuncs) that are traced.
_ARRAY_FUNCTIONS = {
    "where": _where,
    "clip": lambda a, lo, hi: _minimum(_maximum(a, lo), hi),
}


def _apply(name, *args):
    """Apply the numpy function `name` to hook values, returning a Traced."""
    exprs = [to_expr(a, f"argument {i + 1} of np.{name}") for i, a in enumerate(args)]
    if name in _UFUNCS:
        return Traced(_UFUNCS[name](*exprs))
    return Traced(_ARRAY_FUNCTIONS[name](*exprs))


_CONDITION_AS_NUMBER = (
    "A condition (a comparison, or np.logical_and/or/not of them) was used as a number. Use "
    "np.where(condition, 1.0, 0.0) for an indicator."
)


def is_condition(expr):
    """Whether expr is a truth value (a comparison or a logical combination), as opposed to a number.

    Not isinstance(expr, Boolean): sympy's Symbol derives from Boolean too.
    """
    from sympy.logic.boolalg import BooleanAtom, BooleanFunction

    return isinstance(expr, (sp.core.relational.Relational, BooleanFunction, BooleanAtom))


def _arithmetic(build):
    """build() as a Traced, with sympy's error for arithmetic on a condition replaced by an explanation."""
    try:
        return Traced(build())
    except TypeError as e:
        raise TraceError(_CONDITION_AS_NUMBER) from e


class Traced:
    """A value inside a traced hook: a sympy expression that behaves like a number.

    Supports arithmetic, comparisons and the numpy functions listed in `supported_numpy_functions()`.
    """

    __slots__ = ("expr",)
    __array_priority__ = 1000
    __hash__ = None  # == builds an equation, so Traced values cannot be dict keys

    def __init__(self, expr):
        self.expr = expr

    def __repr__(self):
        return f"Traced({self.expr})"

    # arithmetic
    def __add__(self, other):
        return _arithmetic(lambda: self.expr + to_expr(other))

    def __radd__(self, other):
        return _arithmetic(lambda: to_expr(other) + self.expr)

    def __sub__(self, other):
        return _arithmetic(lambda: self.expr - to_expr(other))

    def __rsub__(self, other):
        return _arithmetic(lambda: to_expr(other) - self.expr)

    def __mul__(self, other):
        return _arithmetic(lambda: self.expr * to_expr(other))

    def __rmul__(self, other):
        return _arithmetic(lambda: to_expr(other) * self.expr)

    def __truediv__(self, other):
        return _arithmetic(lambda: self.expr / to_expr(other))

    def __rtruediv__(self, other):
        return _arithmetic(lambda: to_expr(other) / self.expr)

    def __pow__(self, other):
        return _arithmetic(lambda: self.expr ** to_expr(other))

    def __rpow__(self, other):
        return _arithmetic(lambda: to_expr(other) ** self.expr)

    def __neg__(self):
        return Traced(-self.expr)

    def __pos__(self):
        return self

    def __abs__(self):
        return Traced(sp.Abs(self.expr))

    def __floordiv__(self, other):
        raise TraceError("// (floor division) is not supported on traced values; use / instead.")

    __rfloordiv__ = __floordiv__

    def __mod__(self, other):
        raise TraceError("% (modulo) is not supported on traced values.")

    __rmod__ = __mod__

    # comparisons build relations, usable in np.where
    def __lt__(self, other):
        return Traced(sp.Lt(self.expr, to_expr(other)))

    def __le__(self, other):
        return Traced(sp.Le(self.expr, to_expr(other)))

    def __gt__(self, other):
        return Traced(sp.Gt(self.expr, to_expr(other)))

    def __ge__(self, other):
        return Traced(sp.Ge(self.expr, to_expr(other)))

    def __eq__(self, other):
        return Traced(sp.Eq(self.expr, to_expr(other)))

    def __ne__(self, other):
        return Traced(sp.Ne(self.expr, to_expr(other)))

    def __and__(self, other):
        return Traced(sp.And(self.expr, to_expr(other)))

    __rand__ = __and__

    def __or__(self, other):
        return Traced(sp.Or(self.expr, to_expr(other)))

    __ror__ = __or__

    def __invert__(self):
        return Traced(sp.Not(self.expr))

    # conversions that need a value
    def __bool__(self):
        raise TraceError(_CONTROL_FLOW_MESSAGE)

    def __float__(self):
        raise _not_a_number("float() or a math.* function")

    def __int__(self):
        raise _not_a_number("int()")

    def __index__(self):
        raise _not_a_number("Using it as an index")

    def __complex__(self):
        raise _not_a_number("complex()")

    def __round__(self, ndigits=None):
        raise _not_a_number("round()")

    def __iter__(self):
        raise TraceError("A traced value is a single number and cannot be iterated over.")

    def __len__(self):
        raise TraceError("A traced value is a single number and has no length.")

    # numpy protocol
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        name = ufunc.__name__
        if method != "__call__" or kwargs:
            raise TraceError(f"np.{name}.{method} (or keyword arguments to np.{name}) is not supported in a hook.")
        if name in _NOT_DIFFERENTIABLE:
            raise TraceError(f"np.{name} is not differentiable by DiFfRG's AD types; {_NOT_DIFFERENTIABLE[name]}.")
        if name not in _UFUNCS:
            raise TraceError(f"np.{name} is not supported in a hook. Supported: {supported_numpy_functions()}.")
        if any(isinstance(i, np.ndarray) for i in inputs):
            # e.g. np.array([1., 2.]) * traced: apply element by element
            return np.vectorize(lambda *a: ufunc(*a), otypes=[object])(*inputs)
        return _apply(name, *inputs)

    def __array_function__(self, func, types, args, kwargs):
        name = func.__name__
        if name not in _ARRAY_FUNCTIONS or kwargs:
            raise TraceError(f"np.{name} is not supported in a hook. Supported: {supported_numpy_functions()}.")
        return _apply(name, *args)


def _method(name):
    # numpy calls these methods for object arrays, e.g. np.sqrt(np.array([a, b], dtype=object))
    return lambda self, *args: _apply(name, self, *args)


for _name in _UFUNCS:
    if not hasattr(Traced, _name):
        setattr(Traced, _name, _method(_name))


def _refuse(name):
    def method(self, *args):
        raise TraceError(f"np.{name} is not differentiable by DiFfRG's AD types; {_NOT_DIFFERENTIABLE[name]}.")

    return method


for _name in _NOT_DIFFERENTIABLE:
    setattr(Traced, _name, _refuse(_name))


def supported_numpy_functions():
    """The numpy functions a hook may use."""
    hidden = {"add", "subtract", "multiply", "true_divide", "divide", "negative", "positive", "power"}
    return ", ".join(sorted(set(_UFUNCS) - hidden | set(_ARRAY_FUNCTIONS)))
