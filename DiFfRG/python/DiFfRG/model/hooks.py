"""The hooks a model can define, and how their traced results are collected."""

import difflib
import inspect
from dataclasses import dataclass, field

import numpy as np

from DiFfRG.model.escape import snippet
from DiFfRG.model.solution import SolutionView, point_view
from DiFfRG.model.trace import TraceError, Traced, is_condition, to_expr

_FIELD_INPUTS = ("functions", "derivatives", "hessians", "extractors", "variables")
_CONSTANTS = ("params", "k", "t")


@dataclass(frozen=True)
class HookSpec:
    """A hook: its Python name, what it returns and which entries of `sol` it may read.

    output: what the returned dict holds:
      "vector_per_function" one d-vector (list of dim values) per FE function (flux, diffusion_flux)
      "value_per_function"  one value per FE function (initial_condition, mass, source)
      "extractors"        one value per extractor
      "variables"         one value per variable
      "eom"               a list of dim values (not a dict)
      "readout"           {name: value} with names chosen freely
    """

    name: str
    takes_x: bool
    output: str
    allowed: tuple


HOOKS = {
    spec.name: spec
    for spec in (
        HookSpec("initial_condition", True, "value_per_function", _CONSTANTS),
        HookSpec("mass", True, "value_per_function", ("functions", "time_derivatives") + _CONSTANTS),
        HookSpec("flux", True, "vector_per_function", _FIELD_INPUTS + _CONSTANTS),
        HookSpec("source", True, "value_per_function", _FIELD_INPUTS + _CONSTANTS),
        HookSpec(
            "diffusion_flux", True, "vector_per_function", ("functions", "derivatives", "extractors", "variables") + _CONSTANTS
        ),
        HookSpec("eom", True, "eom", ("functions", "variables") + _CONSTANTS),
        HookSpec("extract", True, "extractors", ("functions", "derivatives", "hessians", "variables") + _CONSTANTS),
        HookSpec("dt_variables", False, "variables", ("variables", "extractors") + _CONSTANTS),
        HookSpec("initial_condition_variables", False, "variables", _CONSTANTS),
        HookSpec("readout", True, "readout", _FIELD_INPUTS + _CONSTANTS),
    )
}


# which components the dict returned by a hook is keyed by
_COMPONENT_KIND = {
    "vector_per_function": "functions",
    "value_per_function": "functions",
    "extractors": "extractors",
    "variables": "variables",
}


@dataclass(frozen=True)
class Output:
    """One value a hook writes: component `name` (entry `element` of an array component), direction `axis`."""

    name: str
    element: int | None
    axis: int | None
    expr: object


@dataclass
class HookTrace:
    """The result of tracing one hook."""

    spec: HookSpec
    outputs: list
    reads: frozenset  # SymbolInfos the outputs depend on
    source: str  # "file.py:line" of the hook function
    opaque_reads: frozenset = field(default_factory=frozenset)  # sol entries read by dm.cpp(...) snippets

    def reads_kind(self, kind):
        return kind in self.opaque_reads or any(info.kind == kind for info in self.reads)


def _source_location(fn):
    try:
        file = inspect.getsourcefile(fn) or "?"
        return f"{file}:{fn.__code__.co_firstlineno}"
    except (TypeError, AttributeError):
        return "?"


def _check_keys(hook, result, known, what):
    if not isinstance(result, dict):
        raise TraceError(f"{hook} must return a dict {{name: value}} of {what}, got {type(result).__name__}.")
    for key in result:
        if key not in known:
            close = difflib.get_close_matches(str(key), known, n=3)
            hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
            raise TraceError(f"{hook} returned unknown {what[:-1]} '{key}'.{hint} Known: {', '.join(known)}.")


def _as_list(value, n, what):
    if isinstance(value, Traced) or np.isscalar(value):
        raise TraceError(f"{what} must be a list of {n} values, got a single value.")
    values = list(value)
    if len(values) != n:
        raise TraceError(f"{what} must be a list of {n} values, got {len(values)}.")
    return values


def _collect(spec, result, model):
    hook = spec.name
    outputs = []

    def add(name, element, axis, value, what):
        expr = to_expr(value, what)
        if is_condition(expr):
            raise TraceError(f"{what} is a condition, not a number. Use np.where(condition, 1.0, 0.0) for an indicator.")
        outputs.append(Output(name, element, axis, expr))

    if spec.output == "eom":
        values = _as_list(result, model.dim, f"{hook} (one value per field-space direction)")
        for axis, value in enumerate(values):
            add("", None, axis, value, f"{hook}[{axis}]")
        return outputs

    if spec.output == "readout":
        if not isinstance(result, dict):
            raise TraceError(f"{hook} must return a dict {{name: value}}, got {type(result).__name__}.")
        for key, value in result.items():
            if not isinstance(key, str) or not key or key == "time":
                raise TraceError(f"{hook}: readout names must be non-empty strings other than 'time', got {key!r}.")
            add(key, None, None, value, f"{hook}['{key}']")
        return outputs

    kind = _COMPONENT_KIND[spec.output]
    components = getattr(model, kind)
    _check_keys(hook, result, list(components), kind)
    for name, value in result.items():
        size = components[name]
        elements = [(None, value)] if size is None else list(enumerate(_as_list(value, size, f"{hook}['{name}']")))
        for element, entry in elements:
            label = f"{hook}['{name}']" + ("" if element is None else f"[{element}]")
            if spec.output == "vector_per_function":
                example = "{'%s': [F_0%s]}" % (name, "".join(f", F_{i}" for i in range(1, model.dim)))
                vector = _as_list(entry, model.dim, f"{label} (one value per direction, e.g. {example})")
                for axis, v in enumerate(vector):
                    add(name, element, axis, v, f"{label}[{axis}]")
            else:
                add(name, element, None, entry, label)
    return outputs


def trace_hook(spec, fn, model):
    """Call `fn` with traced arguments and collect what it returns."""
    sol = SolutionView(spec.name, spec.allowed, model.solution_components(), model.parameter_types(), model.symbols, model.dim)
    args = (point_view(model.symbols, model.dim, spec.name), sol) if spec.takes_x else (sol,)
    try:
        result = fn(*args)
        outputs = _collect(spec, result, model)
    except TraceError as e:
        if hasattr(e, "add_note"):
            e.add_note(f"(while tracing the {spec.name} hook '{fn.__name__}' at {_source_location(fn)})")
        raise

    reads, opaque_reads = set(), set()
    for out in outputs:
        for symbol in out.expr.free_symbols:
            info = model.symbols.info(symbol)
            if info is not None:
                reads.add(info)
            elif snippet(symbol) is not None:
                opaque_reads |= set(snippet(symbol).reads)
    for kind in opaque_reads:
        if kind not in spec.allowed:
            raise TraceError(f"a dm.cpp(...) snippet in {spec.name} reads '{kind}', which {spec.name} does not have.")
    return HookTrace(spec, outputs, frozenset(reads), _source_location(fn), frozenset(opaque_reads))
