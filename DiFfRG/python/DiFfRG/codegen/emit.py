"""C++ member functions for the hooks of a model."""

import re
from dataclasses import dataclass

import sympy as sp

from DiFfRG.codegen.printer import STD_MATH, DiFfRGCXXPrinter

# named-tuple key of each sol entry
TUPLE_KEYS = {
    "functions": "fe_functions",
    "derivatives": "fe_derivatives",
    "hessians": "fe_hessians",
    "variables": "variables",
    "extractors": "extractors",
}
_INDEXERS = {"functions": "idxf", "variables": "idxv", "extractors": "idxe"}

_SOLUTION_HOOK = "[[maybe_unused]] const Point<dim_> &x, [[maybe_unused]] const Solutions &sol) const"


@dataclass(frozen=True)
class CppHook:
    """The C++ side of a hook: its signature, the array it writes and how it sees the solution.

    values: "tuple" (read from the named tuple `sol`) or a dict {kind: C++ array} for hooks that get plain arrays.
    """

    signature: str
    target: str
    values: object = "tuple"


CPP_HOOKS = {
    "initial_condition": CppHook(
        "template <int dim_, typename Vector>\n"
        "  void initial_condition([[maybe_unused]] const Point<dim_> &x, Vector &u_i) const",
        "u_i",
        {},
    ),
    "mass": CppHook(
        "template <int dim_, typename NT, typename Vector, typename Vector_dot, size_t n_>\n"
        "  void mass(std::array<NT, n_> &m_i, [[maybe_unused]] const Point<dim_> &x, [[maybe_unused]] const Vector &u_i,\n"
        "            [[maybe_unused]] const Vector_dot &dt_u_i) const",
        "m_i",
        {"functions": "u_i", "time_derivatives": "dt_u_i"},
    ),
    "flux": CppHook(
        "template <int dim_, typename NT, typename Solutions, size_t n_>\n"
        "  void flux(std::array<Tensor<1, dim_, NT>, n_> &F_i, " + _SOLUTION_HOOK,
        "F_i",
    ),
    "diffusion_flux": CppHook(
        "template <int dim_, typename NT, typename Solutions, size_t n_>\n"
        "  void diffusion_flux(std::array<Tensor<1, dim_, NT>, n_> &F_i, " + _SOLUTION_HOOK,
        "F_i",
    ),
    "source": CppHook(
        "template <int dim_, typename NT, typename Solutions, size_t n_>\n"
        "  void source(std::array<NT, n_> &s_i, " + _SOLUTION_HOOK,
        "s_i",
    ),
    "eom": CppHook(
        "template <int dim_, typename Vector>\n"
        "  std::array<double, dim_> EoM([[maybe_unused]] const Point<dim_> &x, [[maybe_unused]] const Vector &u) const",
        "",
        {"functions": "u"},
    ),
    "extract": CppHook(
        "template <int dim_, typename Vector, typename Solutions>\n"
        "  void extract(Vector &e_b, " + _SOLUTION_HOOK,
        "e_b",
    ),
    "dt_variables": CppHook(
        "template <typename Vector, typename Solution>\n"
        "  void dt_variables(Vector &r_a, [[maybe_unused]] const Solution &sol) const",
        "r_a",
    ),
    "initial_condition_variables": CppHook(
        "template <typename Vector> void initial_condition_variables(Vector &v_a) const",
        "v_a",
        {},
    ),
    "readout": CppHook(
        "template <int dim_, typename DataOut, typename Solutions>\n"
        "  void readouts(DataOut &output, " + _SOLUTION_HOOK,
        "",
    ),
}

# EoM reading the variables takes them as a third argument (detected by DiFfRG::EoMReadsVariables).
EOM_WITH_VARIABLES = CppHook(
    "template <int dim_, typename Vector, typename Variables>\n"
    "  std::array<double, dim_> EoM([[maybe_unused]] const Point<dim_> &x, [[maybe_unused]] const Vector &u,\n"
    "                               [[maybe_unused]] const Variables &variables) const",
    "",
    {"functions": "u", "variables": "variables"},
)


def index(kind, name, element=None):
    """C++ index of component `name`, e.g. idxf("u") or idxv("ZA") + 3."""
    code = f'{_INDEXERS[kind]}("{name}")'
    return code if element is None else f"{code} + {element}"


def _access_function(cpp_hook, model):
    """The C++ for each traced symbol, as seen inside `cpp_hook`."""
    parameter_types = model.parameter_types()

    def access(symbol):
        info = model.symbols.info(symbol)
        if info is None:
            return None
        if info.kind == "params":
            # integer parameters as double, against integer division and unsigned wrap-around
            code = f"prm.{info.name}"
            return code if parameter_types[info.name] == "double" else f"static_cast<double>({code})"
        if info.kind in ("k", "t"):
            return info.kind
        if info.kind == "x":
            return f"x[{info.axes[0]}]"
        kind = "functions" if info.kind in ("derivatives", "hessians", "time_derivatives") else info.kind
        idx = index(kind, info.name, info.element)
        if cpp_hook.values == "tuple":
            array = TUPLE_KEYS[info.kind]
        else:
            array = cpp_hook.values[info.kind]
        return f"{array}[{idx}]" + "".join(f"[{a}]" for a in info.axes)

    return access


def _using_declarations(code):
    used = [f for f in STD_MATH if re.search(rf"(?<![\w:]){f}\(", code)]
    return "".join(f"    using std::{f};\n" for f in used)


@dataclass
class EmittedHook:
    code: str
    uses_select: bool


def _bindings(kinds):
    return "".join(
        f'    [[maybe_unused]] const auto &{TUPLE_KEYS[k]} = get<"{TUPLE_KEYS[k]}">(sol);\n'
        for k in TUPLE_KEYS
        if k in kinds
    )


def emit_hook(trace, model, cpp_hook):
    """The C++ member function for a traced hook."""
    printer = DiFfRGCXXPrinter(_access_function(cpp_hook, model), hook=trace.spec.name)
    outputs = trace.outputs
    replacements, reduced = sp.cse([o.expr for o in outputs], symbols=sp.numbered_symbols("cse"), order="canonical")

    body = "".join(f"    const auto {sym} = {printer.doprint(expr)};\n" for sym, expr in replacements)
    name = trace.spec.name
    if name == "eom":
        body += "    return {{" + ", ".join(printer.doprint(e) for e in reduced) + "}};\n"
    elif name == "readout":
        body += "    auto hdf5 = output.hdf5();\n"
        body += "".join(
            f'    hdf5.scalar("{o.name}", static_cast<double>({printer.doprint(e)}));\n' for o, e in zip(outputs, reduced)
        )
    else:
        body += "".join(f"    {_target(cpp_hook, name, o)} = {printer.doprint(e)};\n" for o, e in zip(outputs, reduced))
        body += _defaults(cpp_hook, name, model, outputs)

    kinds = {info.kind for info in trace.reads} | set(trace.opaque_reads)
    bindings = _bindings(kinds) if cpp_hook.values == "tuple" else ""
    code = (
        f"  // @hook {name}\n  {cpp_hook.signature}\n  {{\n"
        f"{_using_declarations(body)}{bindings}{body}  }}\n"
    )
    return EmittedHook(code, printer.uses_select)


def emit_cpp_hook(name, body, cpp_hook, reads, available):
    """The C++ member function for a hook given as a C++ body (Model.cpp_hook).

    reads: the solution entries the body uses, or None for all `available` ones.
    """
    kinds = set(available) if reads is None else set(reads)
    bindings = _bindings(kinds) if cpp_hook.values == "tuple" else ""
    indented = "".join(f"    {line}\n" if line.strip() else "\n" for line in body.strip("\n").splitlines())
    return f"  // @hook {name} (C++)\n  {cpp_hook.signature}\n  {{\n{bindings}{indented}  }}\n"


def _component_kind(hook):
    return {"extract": "extractors", "dt_variables": "variables", "initial_condition_variables": "variables"}.get(
        hook, "functions"
    )


def _target(cpp_hook, hook, out):
    idx = index(_component_kind(hook), out.name, out.element)
    axis = "" if out.axis is None else f"[{out.axis}]"
    return f"{cpp_hook.target}[{idx}]{axis}"


def _defaults(cpp_hook, hook, model, outputs):
    """Assignments for the components a hook did not return: zero, or dt u for mass."""
    kind = _component_kind(hook)
    components = getattr(model, kind)
    written = {(o.name, o.element) for o in outputs}
    axes = range(model.dim) if hook in ("flux", "diffusion_flux") else [None]
    code = ""
    for name, size in components.items():
        for element in [None] if size is None else range(size):
            if (name, element) in written:
                continue
            idx = index(kind, name, element)
            for axis in axes:
                target = f"{cpp_hook.target}[{idx}]" + ("" if axis is None else f"[{axis}]")
                value = f"dt_u_i[{idx}]" if hook == "mass" else "0."
                code += f"    {target} = {value};\n"
    return code
