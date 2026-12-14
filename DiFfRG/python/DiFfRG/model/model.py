"""`Model`: the declaration of a DiFfRG model in Python."""

import keyword
import re
from dataclasses import dataclass

from DiFfRG.model.hooks import HOOKS, trace_hook
from DiFfRG.model.solution import SOLUTION_KINDS, SymbolTable


_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# Names the generated C++ uses itself, or that clash with DiFfRG through `using namespace DiFfRG`.
_RESERVED = {
    "Parameters", "Components", "FEFunctionDesc", "VariableDesc", "ExtractorDesc", "Model", "Mesh",
    "Discretization", "Assembler", "TimeStepper", "Reconstructor", "main", "DiFfRG", "dealii", "std", "prm",
    "AbstractModel", "Init", "Timer", "Point", "Tensor", "Config", "ConfigTree",
}

_CPP_KEYWORDS = {
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch", "char", "class", "concept",
    "const", "consteval", "constexpr", "constinit", "const_cast", "continue", "co_await", "co_return", "co_yield",
    "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export",
    "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
    "new", "noexcept", "not", "nullptr", "operator", "or", "private", "protected", "public", "register",
    "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef",
    "typeid", "typename", "union", "unsigned", "using", "virtual", "void", "volatile", "while", "xor", "uint",
}

BUILTIN_PARAMETERS = ("Lambda", "T")
_CPP_TYPES = ("double", "int", "uint", "bool", "string")


@dataclass(frozen=True)
class ParameterDeclaration:
    """A parameter of the model, read from `/physical/<name>`.

    default: the value `Executable.parameters()` starts with, or None if it must be set before a run.
    """

    name: str
    cpp_type: str
    default: object = None


def _check_name(name, what):
    usable = (
        isinstance(name, str)
        and _IDENTIFIER.match(name)
        and "__" not in name
        and not keyword.iskeyword(name)
        and name not in _CPP_KEYWORDS | _RESERVED
    )
    if not usable:
        raise ValueError(
            f"{what} name {name!r} is not usable: it must start with a letter, contain only letters, digits and "
            f"single underscores, and be neither a Python or C++ keyword nor one of {', '.join(sorted(_RESERVED))}."
        )


def _components(spec, what):
    """Normalize a list of names or a dict {name: size} to {name: None | size}."""
    if isinstance(spec, str):
        raise ValueError(f"{what} must be a list of names (or a dict {{name: size}}), not a single string.")
    items = spec.items() if isinstance(spec, dict) else ((name, None) for name in spec)
    result = {}
    for name, size in items:
        _check_name(name, what[:-1])
        if name in result:
            raise ValueError(f"{what}: '{name}' is declared twice.")
        if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < 1):
            raise ValueError(f"{what}: the size of '{name}' must be a positive int, got {size!r}.")
        result[name] = size
    return result


def _cpp_type_of(default):
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, str):
        return "string"
    return "double"


class Model:
    """A DiFfRG model: its unknowns, parameters and hooks.

    Args:
        name: name of the model; the generated C++ class and executable are called like this.
        dim: dimension of field space (the number of coordinates of x).
        functions: the FE functions u_i(x), as a list of names, or a dict {name: size} for array-valued ones.
        variables: the x-independent flowing variables, likewise.
        extractors: the values extracted at the EoM point, likewise.

    Hooks are added with decorators, e.g.::

        @model.flux
        def flux(x, sol):
            return {"u": [...]}

    Each hook is traced immediately, so mistakes are reported with the line of Python that caused them.
    """

    def __init__(self, name, *, dim, functions, variables=(), extractors=()):
        _check_name(name, "Model")
        if not isinstance(dim, int) or isinstance(dim, bool) or not 1 <= dim <= 3:
            raise ValueError(f"dim must be 1, 2 or 3, got {dim!r}.")
        self.name = name
        self.dim = dim
        self.functions = _components(functions, "functions")
        self.variables = _components(variables, "variables")
        self.extractors = _components(extractors, "extractors")
        if not self.functions:
            raise ValueError("A model needs at least one FE function.")
        self.symbols = SymbolTable()
        self.hooks = {}  # name -> HookTrace
        self.cpp_hooks = {}  # name -> (body, reads)
        self.cpp_member_code = []  # (code, reads)
        self.cpp_includes = []
        self._parameters = {
            "Lambda": ParameterDeclaration("Lambda", "double", None),
            "T": ParameterDeclaration("T", "double", 0.0),
        }

    # --- parameters ---------------------------------------------------------------------------------------------

    def parameters(self, *names, **defaults):
        """Declare model parameters, read from `/physical/<name>` and used in hooks as `sol.params.<name>`.

        Names without a value must be set before each run; a value given here is the default in
        `Executable.parameters()`, a runtime value (changing it does not recompile). Numbers become C++ doubles;
        use `parameter(...)` for another type. `Lambda` and `T` exist in every model and are not declared.

        Example: model.parameters("Nc", Nf=2, hPhi=7.2)
        """
        for name in names:
            self.parameter(name)
        for name, default in defaults.items():
            self.parameter(name, default)

    def parameter(self, name, default=None, *, cpp_type=None):
        """Declare one model parameter; `cpp_type` is one of double, int, uint, bool, string.

        Declaring a parameter again replaces its declaration.
        """
        _check_name(name, "Parameter")
        if name in BUILTIN_PARAMETERS:
            raise ValueError(f"'{name}' exists in every model and is not declared; set it at run time instead.")
        cpp_type = cpp_type or _cpp_type_of(default)
        if cpp_type not in _CPP_TYPES:
            raise ValueError(f"cpp_type must be one of {', '.join(_CPP_TYPES)}, got {cpp_type!r}.")
        if default is not None:
            default = _checked_value(name, cpp_type, default)
        self._parameters[name] = ParameterDeclaration(name, cpp_type, default)

    def parameter_declarations(self):
        return list(self._parameters.values())

    def parameter_types(self):
        """{name: C++ type} of all parameters, including Lambda and T."""
        return {p.name: p.cpp_type for p in self._parameters.values()}

    # --- hooks --------------------------------------------------------------------------------------------------

    def solution_components(self):
        """The components behind each entry of `sol`."""
        per_kind = {"variables": self.variables, "extractors": self.extractors}
        return {kind: per_kind.get(kind, self.functions) for kind in SOLUTION_KINDS}

    def _register(self, name, fn):
        if name in self.cpp_hooks:
            raise ValueError(f"The {name} hook is already given as C++ (cpp_hook).")
        if name in ("extract",) and not self.extractors:
            raise ValueError("extract needs extractors; declare them in Model(..., extractors=[...]).")
        if name in ("dt_variables", "initial_condition_variables") and not self.variables:
            raise ValueError(f"{name} needs variables; declare them in Model(..., variables=[...]).")
        self.hooks[name] = trace_hook(HOOKS[name], fn, self)
        return fn

    def initial_condition(self, fn):
        """`fn(x, sol) -> {function: value}`: the FE functions at t = 0. Required."""
        return self._register("initial_condition", fn)

    def mass(self, fn):
        """`fn(x, sol) -> {function: m}`: the mass term m_i(u, dt u, x). Components left out keep m_i = dt u_i."""
        return self._register("mass", fn)

    def flux(self, fn):
        """`fn(x, sol) -> {function: [F_0, ..., F_dim-1]}`: the flux F_i in m_i + div F_i + s_i = 0."""
        return self._register("flux", fn)

    def source(self, fn):
        """`fn(x, sol) -> {function: s}`: the source s_i in m_i + div F_i + s_i = 0."""
        return self._register("source", fn)

    def diffusion_flux(self, fn):
        """KT only: `fn(x, sol) -> {function: [D_0, ...]}`, the parabolic part of the flux."""
        return self._register("diffusion_flux", fn)

    def eom(self, fn):
        """`fn(x, sol) -> [e_0, ..., e_dim-1]`: its root is the EoM point x0. Default: [sol.functions.<first>]."""
        return self._register("eom", fn)

    def extract(self, fn):
        """`fn(x0, sol) -> {extractor: value}`: the extractors, evaluated at the EoM point x0."""
        return self._register("extract", fn)

    def dt_variables(self, fn):
        """`fn(sol) -> {variable: value}`: returns -dt v_a (note the sign, as in C++)."""
        return self._register("dt_variables", fn)

    def initial_condition_variables(self, fn):
        """`fn(sol) -> {variable: value}`: the variables at t = 0. Default: zero."""
        return self._register("initial_condition_variables", fn)

    def readout(self, fn):
        """`fn(x0, sol) -> {name: value}`: values written at the EoM point x0 to the HDF5 output (`/scalars`)."""
        return self._register("readout", fn)

    # --- C++ escape hatches -------------------------------------------------------------------------------------

    def cpp_hook(self, name, body, *, reads=None):
        """Give a hook as a C++ function body instead of Python.

        The signature is generated; the body uses the C++ names of the generated hook (see the generated
        model.hh). `reads` lists which solution entries the body uses ("functions", "derivatives", "hessians",
        "variables", "extractors"); None means unknown, and then nothing is skipped.
        """
        if name not in HOOKS:
            raise ValueError(f"Unknown hook '{name}'. Hooks: {', '.join(HOOKS)}. Use cpp_members for other C++.")
        if name in self.hooks:
            raise ValueError(f"The {name} hook is already defined in Python.")
        self.cpp_hooks[name] = (body, _checked_reads(reads))

    def cpp_members(self, code, *, reads=None):
        """Add C++ member functions or data to the model class, e.g. helper functions or extra DiFfRG hooks
        (extractor_point, EoM_postprocess, ...). `reads` as for cpp_hook, for any hooks defined here.
        Adding the same code again has no effect."""
        entry = (code, _checked_reads(reads))
        if entry not in self.cpp_member_code:
            self.cpp_member_code.append(entry)

    def cpp_include(self, *headers):
        """Include extra headers in the generated model.hh, e.g. "DiFfRG/physics/regulators.hh"."""
        self.cpp_includes.extend(h for h in headers if h not in self.cpp_includes)

    # --- generation and building --------------------------------------------------------------------------------

    def generate(self, **options):
        """Generate the C++ sources for the build options of `build` (without compiling)."""
        from DiFfRG.codegen.generate import generate

        return generate(self, **options)

    def build(self, *, jobs=None, rebuild=False, verbose=False, **options):
        """Compile the model and return the `Executable`.

        Only compile-time choices go here; runtime values go into the parameters passed to `Executable.run`.

        Args:
            discretization: "CG", "DG" or "KT".
            stepper: "IDA" (implicit) or "IDA_ABM" (implicit FE functions, explicit variables).
            jacobian: "AD" (default) or "FE_AD" (extractors frozen in the jacobian).
            kt_boundaries: KT only, "default" or "origin_odd".
            build_type: CMake build type, default "Release".
            jobs: parallel compile jobs; default from the available cores and memory.
            rebuild: compile even if an identical build is cached.
            verbose: print the compiler output.

        Builds are cached: an unchanged model is never compiled twice.
        """
        from DiFfRG.toolchain.builder import build

        return build(self, self.generate(**options), jobs=jobs, rebuild=rebuild, verbose=verbose)


def _checked_reads(reads):
    if reads is None:
        return None
    reads = tuple(sorted(set(reads)))
    for kind in reads:
        if kind not in SOLUTION_KINDS:
            raise ValueError(f"Unknown entry '{kind}' in reads; use any of {', '.join(SOLUTION_KINDS)}.")
    return reads


def _checked_value(name, cpp_type, value):
    """Check `value` against the C++ type of parameter `name`, and return it as stored in the parameter file."""
    if cpp_type == "bool":
        if isinstance(value, bool):
            return value
    elif cpp_type == "string":
        if isinstance(value, str):
            return value
    elif isinstance(value, bool):
        pass
    elif cpp_type == "double":
        if isinstance(value, (int, float)):
            return float(value)
    elif isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        if cpp_type == "int" or value >= 0:
            return int(value)
    raise ValueError(f"Parameter '{name}' is a {cpp_type}; {value!r} is not a valid value.")
