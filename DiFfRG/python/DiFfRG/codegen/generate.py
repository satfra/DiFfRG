"""Generate the C++ sources (model.hh, main.cc, CMakeLists.txt) of a model."""

from dataclasses import dataclass
from importlib import resources
from string import Template

from DiFfRG.codegen.emit import CPP_HOOKS, EOM_WITH_VARIABLES, emit_cpp_hook, emit_hook
from DiFfRG.codegen.printer import SELECT_HELPER
from DiFfRG.codegen.schemes import DISCRETIZATIONS, JACOBIANS, KT_BOUNDARIES, STEPPERS, BuildOptions
from DiFfRG.model.hooks import HOOKS
from DiFfRG.model.physics import DiFfRGFunction
from DiFfRG.simulation.parameters import Unset

_CONFIG_GETTERS = {"double": "get_double", "int": "get_int", "uint": "get_uint", "bool": "get_bool", "string": "get_string"}
_CPP_TYPES = {"double": "double", "int": "int", "uint": "uint", "bool": "bool", "string": "std::string"}
_ENTRY_KINDS = ("functions", "derivatives", "hessians", "variables", "extractors")


@dataclass
class GeneratedSources:
    """The generated sources of a model, plus what is needed to build and run it.

    files: {file name: content}; the build cache is keyed on these and on `options`.
    overlay: parameter values to add to the binary's own defaults (model parameters, preset choices).
    parameter_types: {path: C++ type} of the model parameters, e.g. {"/physical/N": "uint"}.
    hook_sources: {hook: "file.py:line"} of the Python hooks, to point build errors back to them.
    """

    model_name: str
    files: dict
    options: BuildOptions
    overlay: dict
    parameter_types: dict
    hook_sources: dict


def _template(name):
    return Template(resources.files("DiFfRG.codegen").joinpath("templates", name).read_text())


def _descriptor(kind, components):
    entries = [f'Scalar<"{n}">' if size is None else f'FunctionND<"{n}", {size}>' for n, size in components.items()]
    return f"{kind}<{', '.join(entries)}>"


def _descriptors(model):
    lines = [f"using FEFunctionDesc = {_descriptor('FEFunctionDescriptor', model.functions)};"]
    components = ["FEFunctionDesc"]
    if model.variables or model.extractors:
        lines.append(f"using VariableDesc = {_descriptor('VariableDescriptor', model.variables)};")
        components.append("VariableDesc")
    if model.extractors:
        lines.append(f"using ExtractorDesc = {_descriptor('ExtractorDescriptor', model.extractors)};")
        components.append("ExtractorDesc")
    lines.append(f"using Components = ComponentDescriptor<{', '.join(components)}>;")
    lines.append("constexpr auto idxf = FEFunctionDesc{};")
    if model.variables:
        lines.append("constexpr auto idxv = VariableDesc{};")
    if model.extractors:
        lines.append("constexpr auto idxe = ExtractorDesc{};")
    return "\n".join(lines) + "\n"


def _parameters(model):
    declarations = model.parameter_declarations()
    initializers = ",\n        ".join(
        f'{p.name}(config.{_CONFIG_GETTERS[p.cpp_type]}("/physical/{p.name}"))' for p in declarations
    )
    members = "".join(f"  {_CPP_TYPES[p.cpp_type]} {p.name};\n" for p in declarations)
    return initializers, members.rstrip("\n")


def _reads(model):
    """{entry kind: whether any hook reads it}; C++ given without `reads` counts as reading everything."""
    reads = {kind: False for kind in _ENTRY_KINDS}
    unknown = False
    for trace in model.hooks.values():
        for kind in reads:
            reads[kind] |= trace.reads_kind(kind)
    for _, kinds in list(model.cpp_hooks.values()) + model.cpp_member_code:
        if kinds is None:
            unknown = True
        else:
            for kind in kinds:
                reads[kind] = True
    if unknown:
        reads = {kind: True for kind in reads}
    return reads, unknown


def _traits(model, reads, unknown_cpp):
    traits = {
        "use_derivatives": reads["derivatives"] or reads["hessians"],
        "use_hessians": reads["hessians"],
        "use_diffusion_flux": "diffusion_flux" in model.hooks or "diffusion_flux" in model.cpp_hooks,
        # traced hooks cannot read the reconstructed potential, but C++ might
        "use_potential": unknown_cpp,
    }
    return "".join(f"  static constexpr bool {name} = false;\n" for name, value in traits.items() if not value)


def _validate(model, options, discretization):
    defined = set(model.hooks) | set(model.cpp_hooks)
    if "initial_condition" not in defined:
        raise ValueError("The model has no initial_condition hook; it is required.")
    for hook in defined:
        if hook == "diffusion_flux" and hook not in discretization.hooks:
            raise ValueError(f"diffusion_flux only exists for KT; with {discretization.name}, put it into the flux.")
    if not discretization.flux_reads_hessians:
        trace = model.hooks.get("flux")
        if trace is not None and trace.reads_kind("hessians"):
            raise ValueError(f"On {discretization.name}, the flux cannot read sol.hessians (faces have none).")
    if options.stepper == "IDA_ABM" and not model.variables:
        raise ValueError("stepper='IDA_ABM' integrates the variables explicitly; the model has no variables. Use 'IDA'.")


def _headers(model):
    headers = set()
    for trace in model.hooks.values():
        for out in trace.outputs:
            headers |= {f.header for f in out.expr.atoms(DiFfRGFunction)}
    lines = [f"#include <{h}>" for h in sorted(headers)]
    lines += [f"#include <{h}>" if not h.startswith(("<", '"')) else f"#include {h}" for h in model.cpp_includes]
    return "\n".join(lines)


def _hooks(model, discretization):
    code, uses_select = [], False
    for name in HOOKS:  # fixed order, so that the output is deterministic
        if name in model.hooks:
            trace = model.hooks[name]
            cpp_hook = CPP_HOOKS[name]
            if name == "eom" and trace.reads_kind("variables"):
                cpp_hook = EOM_WITH_VARIABLES
            emitted = emit_hook(trace, model, cpp_hook)
            code.append(emitted.code)
            uses_select |= emitted.uses_select
        elif name in model.cpp_hooks:
            body, reads = model.cpp_hooks[name]
            available = set(HOOKS[name].allowed)
            if name == "flux" and not discretization.flux_reads_hessians:
                available.discard("hessians")
            reads_variables = model.variables and (reads is None or "variables" in reads)
            cpp_hook = EOM_WITH_VARIABLES if name == "eom" and reads_variables else CPP_HOOKS[name]
            code.append(emit_cpp_hook(name, body, cpp_hook, reads, available))
    return "\n".join(code), uses_select


def _overlay(model, discretization):
    physical = {p.name: (Unset(p.cpp_type) if p.default is None else p.default) for p in model.parameter_declarations()}
    overlay = {"physical": physical, "output": {"hdf5": True, "vtk": False}}
    if discretization.fe_order is not None:
        overlay["discretization"] = {"fe_order": discretization.fe_order}
    return overlay


def generate(model, **options):
    """Generate the sources of `model` for the build options (see Model.build)."""
    options = BuildOptions(**options)
    discretization = DISCRETIZATIONS[options.discretization]
    _validate(model, options, discretization)

    reads, unknown_cpp = _reads(model)
    mixins = [m.replace("{boundaries}", KT_BOUNDARIES[options.kt_boundaries]) for m in discretization.mixins]
    mixins.append(JACOBIANS[options.jacobian])
    mixins = "".join(f",\n    public {m.replace('{M}', model.name)}" for m in mixins)

    hooks, uses_select = _hooks(model, discretization)
    members = "".join(f"\n  // @members\n  {code.strip()}\n" for code, _ in model.cpp_member_code)
    initializers, parameter_members = _parameters(model)
    model_hh = _template("model.hh.in").substitute(
        includes=_headers(model),
        parameter_initializers=initializers,
        parameter_members=parameter_members,
        descriptors=_descriptors(model),
        select_helper=("\n" + SELECT_HELPER + "\n") if uses_select else "",
        model=model.name,
        mixins=mixins,
        dim=model.dim,
        traits=_traits(model, reads, unknown_cpp),
        hooks=("\n" + hooks) if hooks else "",
        members=members,
    )
    main_cc = _template("main.cc.in").substitute(
        model=model.name,
        discretization=discretization.discretization,
        extra_types=discretization.extra_types,
        assembler=discretization.assembler,
        stepper=STEPPERS[options.stepper],
        flowing_variables=discretization.flowing_variables,
    )
    cmake = _template("CMakeLists.txt.in").substitute(model=model.name)
    return GeneratedSources(
        model_name=model.name,
        files={"model.hh": model_hh, "main.cc": main_cc, "CMakeLists.txt": cmake},
        options=options,
        overlay=_overlay(model, discretization),
        parameter_types={f"/physical/{name}": t for name, t in model.parameter_types().items()},
        hook_sources={name: trace.source for name, trace in model.hooks.items()},
    )
