"""The `x` and `sol` arguments that a traced hook receives."""

import difflib
from dataclasses import dataclass

import sympy as sp

from DiFfRG.model.trace import TraceError, Traced

# Entries of `sol` that depend on the solution; the others (params, k, t) and x do not.
SOLUTION_KINDS = ("functions", "derivatives", "hessians", "time_derivatives", "variables", "extractors")


@dataclass(frozen=True)
class SymbolInfo:
    """What a symbol in a traced expression stands for.

    kind: one of SOLUTION_KINDS, or "params", "k", "t", "x".
    name: the component or parameter name ("" for k, t, x).
    element: the entry of an array component (None for a scalar one).
    axes: the field-space directions of a derivative or hessian, or (i,) for x[i].
    """

    kind: str
    name: str = ""
    element: int | None = None
    axes: tuple = ()


def depends_on_solution(expr):
    """Whether a traced expression contains an entry of the solution (as opposed to only params, k, t, x)."""
    from DiFfRG.model.escape import snippet

    prefixes = tuple(f"_dfrg__{kind}__" for kind in SOLUTION_KINDS)
    return any(s.name.startswith(prefixes) or (snippet(s) is not None and snippet(s).reads) for s in expr.free_symbols)


class SymbolTable:
    """One sympy symbol per SymbolInfo. Parts are joined by "__", which component names cannot contain."""

    def __init__(self):
        self._symbols = {}
        self._infos = {}

    def symbol(self, info: SymbolInfo) -> sp.Symbol:
        if info not in self._symbols:
            parts = ["_dfrg", info.kind, info.name, "" if info.element is None else f"e{info.element}"]
            parts += [str(a) for a in info.axes]
            symbol = sp.Symbol("__".join(parts))
            self._symbols[info] = symbol
            self._infos[symbol] = info
        return self._symbols[info]

    def traced(self, info: SymbolInfo) -> Traced:
        return Traced(self.symbol(info))

    def info(self, symbol) -> SymbolInfo | None:
        return self._infos.get(symbol)


def _unknown(where, name, known):
    close = difflib.get_close_matches(name, known, n=3)
    hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
    return TraceError(f"{where} has no entry '{name}'.{hint} Entries: {', '.join(known) or 'none'}.")


class IndexView:
    """`v[i]` for i in range(n), each a value made by `make(i)`."""

    def __init__(self, n, make, what):
        self._n, self._make, self._what = n, make, what

    def __getitem__(self, i):
        if not isinstance(i, int) or isinstance(i, bool):
            raise TraceError(f"{self._what} must be indexed by an integer, got {i!r}.")
        if not 0 <= i < self._n:
            raise TraceError(f"{self._what}[{i}] is out of range; valid indices are 0 to {self._n - 1}.")
        return self._make(i)

    def __len__(self):
        return self._n

    def __iter__(self):
        return (self[i] for i in range(self._n))


class ComponentView:
    """`sol.functions`, `sol.derivatives`, ...: one attribute per declared component."""

    def __init__(self, kind, components, table, dim):
        self._kind, self._components, self._table, self._dim = kind, components, table, dim

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name not in self._components:
            raise _unknown(f"sol.{self._kind}", name, list(self._components))
        size = self._components[name]
        if size is None:
            return self._value(name, None)
        return IndexView(size, lambda j: self._value(name, j), f"sol.{self._kind}.{name}")

    def __dir__(self):
        return list(self._components)

    def _value(self, name, element):
        def info(*axes):
            return SymbolInfo(self._kind, name, element, axes)

        label = f"sol.{self._kind}.{name}" + ("" if element is None else f"[{element}]")
        if self._kind == "derivatives":
            return IndexView(self._dim, lambda i: self._table.traced(info(i)), label)
        if self._kind == "hessians":
            return IndexView(
                self._dim,
                lambda i: IndexView(self._dim, lambda j: self._table.traced(info(i, j)), f"{label}[{i}]"),
                label,
            )
        return self._table.traced(info())


class ParamsView:
    """`sol.params`: one attribute per parameter. `types` maps each name to its C++ type."""

    def __init__(self, types, table):
        self._types, self._table = types, table
        self._names = list(types)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name not in self._names:
            close = difflib.get_close_matches(name, self._names, n=3)
            hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
            raise TraceError(
                f"Unknown parameter '{name}'.{hint} Declare it with model.parameters(...) before defining the "
                f"hooks that use it. Known: {', '.join(self._names)}."
            )
        if self._types[name] == "string":
            raise TraceError(f"Parameter '{name}' is a string; it can only be used in C++ (cpp_hook, cpp_members).")
        return self._table.traced(SymbolInfo("params", name))

    def __dir__(self):
        return list(self._names)


class SolutionView:
    """The `sol` argument of a hook. Only the entries the hook may read are available."""

    def __init__(self, hook_name, allowed, components, parameter_types, table, dim):
        self._hook, self._allowed = hook_name, allowed
        self._components, self._parameter_types = components, parameter_types
        self._table, self._dim = table, dim

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        known = list(SOLUTION_KINDS) + ["params", "k", "t"]
        if name not in known:
            raise _unknown("sol", name, known)
        if name not in self._allowed:
            raise TraceError(
                f"sol.{name} is not available in {self._hook}; available: {', '.join(self._allowed)}."
            )
        if name == "params":
            return ParamsView(self._parameter_types, self._table)
        if name in ("k", "t"):
            return self._table.traced(SymbolInfo(name))
        return ComponentView(name, self._components[name], self._table, self._dim)

    def __dir__(self):
        return list(self._allowed)


def point_view(table, dim, hook_name):
    """The `x` argument: x[i] is the i-th field-space coordinate."""
    return IndexView(dim, lambda i: table.traced(SymbolInfo("x", axes=(i,))), f"x (in {hook_name})")
