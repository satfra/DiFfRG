"""Raw C++ inside traced hooks: `dm.cpp("...")`."""

import hashlib
from dataclasses import dataclass

import sympy as sp

from DiFfRG.model.solution import SOLUTION_KINDS
from DiFfRG.model.trace import TraceError, Traced


@dataclass(frozen=True)
class Snippet:
    code: str
    reads: tuple  # entries of sol the code uses, e.g. ("functions", "derivatives")


_SNIPPETS = {}


def cpp(code: str, reads=()) -> Traced:
    """A C++ expression, pasted verbatim (in parentheses) into the generated code.

    Inside it, the solution has the C++ names of the hook it is used in, as in the generated model.hh: in flux,
    source, extract, readout and dt_variables `fe_functions[idxf("u")]`, `fe_derivatives[...]`, `fe_hessians[...]`,
    `variables[idxv("v")]`, `extractors[idxe("e")]`; in mass `u_i[...]`, `dt_u_i[...]`; in eom `u[...]`,
    `variables[...]`. Everywhere: the parameters as `prm.<name>`, and `k`, `t`, `x`. List in `reads` which
    solution entries ("functions", "derivatives", "hessians", "variables", "extractors") the code uses, so that
    they are made available.
    """
    if not isinstance(code, str) or not code.strip():
        raise TraceError("dm.cpp needs a non-empty string of C++ code.")
    reads = tuple(sorted(set(reads)))
    for kind in reads:
        if kind not in SOLUTION_KINDS:
            raise TraceError(f"dm.cpp: unknown entry '{kind}' in reads; use any of {', '.join(SOLUTION_KINDS)}.")
    digest = hashlib.sha1(repr((code, reads)).encode()).hexdigest()[:12]
    symbol = sp.Symbol(f"_dfrg__cpp__{digest}")
    _SNIPPETS[symbol] = Snippet(code.strip(), reads)
    return Traced(symbol)


def snippet(symbol):
    """The Snippet a symbol stands for, or None."""
    return _SNIPPETS.get(symbol)
