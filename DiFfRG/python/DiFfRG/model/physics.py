"""DiFfRG-specific functions for use in hooks.

Everything else (sqrt, exp, tanh, pi, ...) comes from numpy.

- lB, lF: the threshold functions of the spatial Litim regulator at finite temperature and chemical potential,
  `DiFfRG::fRG::TFLitimSpatial` (physics/threshold_functions/litim.hh).
- nB, nF: the Bose-Einstein and Fermi-Dirac distributions (physics/thermodynamics.hh).
"""

import sympy as sp

from DiFfRG.model.solution import depends_on_solution
from DiFfRG.model.trace import TraceError, Traced, to_expr

LITIM_HEADER = "DiFfRG/physics/threshold_functions/litim.hh"
THERMODYNAMICS_HEADER = "DiFfRG/physics/thermodynamics.hh"


class DiFfRGFunction(sp.Function):
    """A sympy function printed as a call to a DiFfRG C++ function."""

    header = None
    cpp_name = None
    n_template_args = 0  # leading integer arguments that become template arguments

    def cpp_call(self, print_arg):
        template = [str(int(a)) for a in self.args[: self.n_template_args]]
        args = [print_arg(a) for a in self.args[self.n_template_args :]]
        name = self.cpp_name + (f"<{', '.join(template)}>" if template else "")
        return f"{name}({', '.join(args)})"


class _LitimLB(DiFfRGFunction):
    header = LITIM_HEADER
    cpp_name = "DiFfRG::fRG::TFLitimSpatial::lB"
    n_template_args = 1


class _LitimLF(DiFfRGFunction):
    header = LITIM_HEADER
    cpp_name = "DiFfRG::fRG::TFLitimSpatial::lF"
    n_template_args = 1


class _NB(DiFfRGFunction):
    header = THERMODYNAMICS_HEADER
    cpp_name = "DiFfRG::nB"


class _NF(DiFfRGFunction):
    header = THERMODYNAMICS_HEADER
    cpp_name = "DiFfRG::nF"


def _level(level, name):
    if not isinstance(level, int) or isinstance(level, bool) or level < 0:
        raise TraceError(f"{name}: the level must be a non-negative Python int, got {level!r}.")
    return sp.Integer(level)


def _traced(cls, args, constant):
    """Build cls(*args); the arguments named in `constant` must not depend on the solution."""
    exprs = []
    for name, value in args:
        expr = to_expr(value, name)
        if name in constant and depends_on_solution(expr):
            raise TraceError(f"{cls.cpp_name}: '{name}' must not depend on the solution (it is a plain number in C++).")
        exprs.append(expr)
    return Traced(cls(*exprs))


def lB(level, m2, k, T, d, eta=0.0):
    r"""Bosonic threshold function \f$l_B^{(level)}(m^2/k^2, \eta)\f$ of the spatial Litim regulator.

    Args:
        level: the order, a non-negative int.
        m2: the dimensionless mass m^2/k^2.
        k, T: RG scale and temperature.
        d: the spacetime dimension.
        eta: the anomalous dimension.
    """
    return _traced(_LitimLB, [("level", _level(level, "lB")), ("m2", m2), ("eta", eta), ("k", k), ("T", T), ("d", d)],
                   ("k", "T", "d"))


def lF(level, m2, k, T, mu, d, eta=0.0):
    r"""Fermionic threshold function \f$l_F^{(level)}(m^2/k^2, \eta)\f$ of the spatial Litim regulator.

    Args:
        level: the order, a non-negative int.
        m2: the dimensionless mass m^2/k^2.
        k, T, mu: RG scale, temperature and chemical potential.
        d: the spacetime dimension.
        eta: the anomalous dimension.
    """
    return _traced(_LitimLF, [("level", _level(level, "lF")), ("m2", m2), ("eta", eta), ("k", k), ("T", T),
                              ("mu", mu), ("d", d)], ("k", "T", "mu", "d"))


def nB(e, T):
    """Bose-Einstein distribution 1 / (exp(e/T) - 1)."""
    return _traced(_NB, [("e", e), ("T", T)], ())


def nF(e, T):
    """Fermi-Dirac distribution 1 / (exp(e/T) + 1)."""
    return _traced(_NF, [("e", e), ("T", T)], ())
