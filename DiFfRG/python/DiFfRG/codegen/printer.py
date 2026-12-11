"""Printing traced sympy expressions as C++ that works for double and for DiFfRG's AD types."""

import sympy as sp
from sympy.printing.codeprinter import PrintMethodNotImplementedError
from sympy.printing.cxx import CXX17CodePrinter

from DiFfRG.model.escape import snippet
from DiFfRG.model.physics import DiFfRGFunction

# Functions printed unqualified: std:: for double via `using std::f;`, the AD types' own overloads via ADL.
STD_MATH = (
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "cos", "cosh", "exp", "log",
    "log10", "pow", "sin", "sinh", "sqrt", "tan", "tanh",
)

SELECT_HELPER = """namespace diffrg_generated
{
  /// c ? a : b, with a and b converted to a common type (a plain ternary fails for double vs. an AD type).
  template <typename C, typename A, typename B> auto select(const C &c, const A &a, const B &b)
  {
    using R = std::decay_t<decltype(a + b)>;
    return c ? R(a) : R(b);
  }
} // namespace diffrg_generated"""


class DiFfRGCXXPrinter(CXX17CodePrinter):
    """C++ printer for generated hooks.

    Args:
        access: maps a sympy Symbol to its C++ expression (e.g. `fe_functions[idxf("u")]`), or returns None for
            symbols printed by name (common subexpressions).
        hook: name of the printed hook, for error messages.
    """

    _ns = ""  # unqualified math functions, see STD_MATH

    def __init__(self, access, hook=None):
        # strict: raise on what sympy cannot print, instead of writing it into the code as a comment and a name
        super().__init__({"strict": True})
        self._access = access
        self._hook = hook
        self.uses_select = False

    def doprint(self, expr, assign_to=None):
        try:
            return super().doprint(expr, assign_to)
        except PrintMethodNotImplementedError as e:
            where = f"Hook {self._hook}" if self._hook else "The expression"
            raise ValueError(f"{where} has no C++ form: {e.args[0].splitlines()[0]}") from None

    def _print_ComplexInfinity(self, expr):
        raise PrintMethodNotImplementedError("it contains complex infinity (zoo), e.g. from a division by zero.")

    def _print_Symbol(self, expr):
        code = self._access(expr)
        if code is not None:
            return code
        s = snippet(expr)
        if s is not None:
            return f"({s.code})"
        return expr.name

    def _print_Integer(self, expr):
        return f"{int(expr)}.0"

    def _print_Rational(self, expr):
        return f"({expr.p}.0/{expr.q}.0)"

    def _print_Float(self, expr):
        return repr(float(expr))

    def _print_Pow(self, expr):
        base, exponent = expr.as_base_exp()
        b = self._print(base)
        if exponent.is_Integer or (exponent.is_Float and float(exponent).is_integer()):
            n = int(exponent)
            if n == 1:
                return b
            if n == 0:
                return "1.0"
            if n == -1:
                return f"(1.0/{self._wrap(base)})"
            return f"powr<{n}>({b})" if n > 0 else f"(1.0/powr<{-n}>({b}))"
        if exponent == sp.Rational(1, 2):
            return f"sqrt({b})"
        if exponent == sp.Rational(-1, 2):
            return f"(1.0/sqrt({b}))"
        if exponent == sp.Rational(1, 3):
            return f"cbrt({b})"
        return f"pow({b}, {self._print(exponent)})"

    def _wrap(self, expr):
        code = self._print(expr)
        return code if expr.is_Atom or isinstance(expr, sp.Function) else f"({code})"

    def _print_Abs(self, expr):
        return f"abs({self._print(expr.args[0])})"

    def _print_Piecewise(self, expr):
        self.uses_select = True
        *branches, (last_value, last_condition) = expr.args
        code = (
            self._print(last_value)
            if last_condition == sp.true
            else f"diffrg_generated::select({self._print(last_condition)}, {self._print(last_value)}, "
            "std::numeric_limits<double>::quiet_NaN())"
        )
        for value, condition in reversed(branches):
            code = f"diffrg_generated::select({self._print(condition)}, {self._print(value)}, {code})"
        return code

    def _print_Function(self, expr):
        if isinstance(expr, DiFfRGFunction):
            return expr.cpp_call(self._print)
        return super()._print_Function(expr)

    def _print_BooleanTrue(self, expr):
        return "true"

    def _print_BooleanFalse(self, expr):
        return "false"
