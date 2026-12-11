import numpy as np
import pytest

import DiFfRG as dm
from DiFfRG.model import TraceError
from models import burgers, qm_lpa


def model(**kwargs):
    m = dm.Model("M", dim=1, functions=["u"], **kwargs)
    m.parameters("c")
    return m


def test_qm_traces():
    m = qm_lpa()
    kinds = {info.kind for info in m.hooks["flux"].reads}
    assert kinds == {"functions", "derivatives", "params", "k", "x"}


def test_unknown_function_suggests():
    m = model()
    with pytest.raises(TraceError, match="Did you mean 'u'"):
        m.flux(lambda x, sol: {"uu": [sol.functions.u]})
    with pytest.raises(TraceError, match="Did you mean 'u'"):
        m.flux(lambda x, sol: {"u": [sol.functions.uu]})


def test_flux_needs_a_list_per_direction():
    m = model()
    with pytest.raises(TraceError, match="list of 1 values"):
        m.flux(lambda x, sol: {"u": sol.functions.u})


def test_entries_not_available_in_a_hook():
    m = model()
    with pytest.raises(TraceError, match="not available in initial_condition"):
        m.initial_condition(lambda x, sol: {"u": sol.functions.u})


def test_unknown_parameter():
    m = model()
    with pytest.raises(TraceError, match="Declare it with model.parameters"):
        m.source(lambda x, sol: {"u": sol.params.d})


def test_derivative_index_checked():
    m = model()
    with pytest.raises(TraceError, match="out of range"):
        m.flux(lambda x, sol: {"u": [sol.derivatives.u[1]]})


def test_builtin_parameters():
    m = model()
    with pytest.raises(ValueError, match="exists in every model"):
        m.parameters(T=0.1)
    assert list(m.parameter_types())[:2] == ["Lambda", "T"]


def test_names_are_checked():
    with pytest.raises(ValueError):
        dm.Model("Model", dim=1, functions=["u"])
    with pytest.raises(ValueError):
        dm.Model("M", dim=1, functions=["1u"])
    with pytest.raises(ValueError):
        dm.Model("M", dim=1, functions="u")


def test_mass_keeps_time_derivative_of_omitted_components():
    m = dm.Model("M", dim=1, functions=["u", "v"])
    m.initial_condition(lambda x, sol: {"u": 0.0, "v": 0.0})
    m.mass(lambda x, sol: {"v": 0.0})
    code = m.generate(discretization="CG").files["model.hh"]
    assert 'm_i[idxf("u")] = dt_u_i[idxf("u")];' in code
    assert 'm_i[idxf("v")] = 0.0;' in code


def test_traits_follow_what_is_read():
    code = burgers().generate(discretization="CG").files["model.hh"]
    assert "use_hessians = false" in code and "use_derivatives" not in code
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.source(lambda x, sol: {"u": sol.functions.u})
    code = m.generate(discretization="CG").files["model.hh"]
    assert "use_derivatives = false" in code and "use_hessians = false" in code


def test_cpp_without_reads_switches_nothing_off():
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.cpp_hook("source", 's_i[idxf("u")] = fe_hessians[idxf("u")][0][0];')
    code = m.generate(discretization="CG").files["model.hh"]
    assert "use_hessians" not in code and "use_potential" not in code


def test_cpp_snippet_inside_python_hook():
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.source(lambda x, sol: {"u": 2 * dm.cpp('fe_derivatives[idxf("u")][0]', reads=["derivatives"])})
    code = m.generate(discretization="CG").files["model.hh"]
    assert '(fe_derivatives[idxf("u")][0])' in code
    assert 'get<"fe_derivatives">(sol)' in code
    assert "use_derivatives" not in code


def test_discretization_capabilities():
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.flux(lambda x, sol: {"u": [sol.hessians.u[0][0]]})
    with pytest.raises(ValueError, match="hessians"):
        m.generate(discretization="KT")
    m.generate(discretization="CG")

    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.diffusion_flux(lambda x, sol: {"u": [-sol.derivatives.u[0]]})
    with pytest.raises(ValueError, match="only exists for KT"):
        m.generate(discretization="CG")
    assert "use_diffusion_flux" not in m.generate(discretization="KT").files["model.hh"]


def test_initial_condition_required():
    m = model()
    with pytest.raises(ValueError, match="initial_condition"):
        m.generate(discretization="CG")


def test_ida_abm_needs_variables():
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    with pytest.raises(ValueError, match="no variables"):
        m.generate(discretization="CG", stepper="IDA_ABM")


def test_unknown_options():
    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    with pytest.raises(ValueError, match="Unknown discretization"):
        m.generate(discretization="FEM")


def test_where_emits_select():
    m = model()
    m.initial_condition(lambda x, sol: {"u": np.where(x[0] < 1, x[0], 1.0)})
    code = m.generate(discretization="CG").files["model.hh"]
    assert "diffrg_generated::select(x[0] < 1.0, x[0], 1.0)" in code
    assert "namespace diffrg_generated" in code


def test_integer_parameters_are_used_as_doubles():
    m = model()
    m.parameter("n", 2, cpp_type="int")
    m.parameter("N", 3, cpp_type="uint")
    m.initial_condition(lambda x, sol: {"u": sol.params.n / sol.params.N + x[0] - sol.params.N})
    code = m.generate(discretization="CG").files["model.hh"]
    assert "prm.n" not in code.replace("static_cast<double>(prm.n)", "")
    assert "prm.N" not in code.replace("static_cast<double>(prm.N)", "")


def test_component_names_do_not_collide():
    m = dm.Model("M", dim=1, functions={"u": 2, "u_e0": None})
    m.initial_condition(lambda x, sol: {"u": [0.0, 0.0], "u_e0": sol.params.T})
    m.source(lambda x, sol: {"u_e0": sol.functions.u[0] + 10 * sol.functions.u_e0})
    code = m.generate(discretization="CG").files["model.hh"]
    assert 'fe_functions[idxf("u") + 0]' in code and '10.0*fe_functions[idxf("u_e0")]' in code
    with pytest.raises(ValueError):
        dm.Model("M", dim=1, functions=["u__v"])


def test_cpp_keywords_are_refused():
    with pytest.raises(ValueError, match="C\\+\\+ keyword"):
        dm.Model("double", dim=1, functions=["u"])
    with pytest.raises(ValueError):
        model().parameters("new")


def test_cpp_hook_binds_only_existing_entries():
    m = dm.Model("M", dim=1, functions=["u"], variables=["v"], extractors=["e"])
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.cpp_hook("dt_variables", 'r_a[idxv("v")] = -extractors[idxe("e")];')
    m.cpp_hook("eom", 'return {{u[idxf("u")] - variables[idxv("v")]}};')
    code = m.generate(discretization="KT", stepper="IDA_ABM").files["model.hh"]
    body = code[code.index("// @hook dt_variables") :]
    body = body[: body.index("\n  }\n")]
    assert "fe_functions" not in body and 'get<"extractors">' in body
    assert "const Variables &variables" in code


def test_build_errors_point_to_cpp_members(tmp_path):
    from DiFfRG.toolchain.builder import error_summary

    m = model()
    m.initial_condition(lambda x, sol: {"u": x[0]})
    m.cpp_members("double helper() const { return oops; }")
    hh = m.generate(discretization="CG").files["model.hh"]
    (tmp_path / "model.hh").write_text(hh)
    line = hh.splitlines().index("  double helper() const { return oops; }") + 1
    summary = error_summary(f"{tmp_path}/model.hh({line}): error: identifier undefined", tmp_path, {})
    assert "cpp_members" in summary


def test_redeclaring_replaces():
    m = model()
    m.parameters(c=2.0)
    assert m.parameter_declarations()[-1].default == 2.0
    m.cpp_members("int f() const { return 1; }")
    m.cpp_members("int f() const { return 1; }")
    assert len(m.cpp_member_code) == 1


def test_conditions_are_not_numbers():
    m = model()
    with pytest.raises(TraceError, match="condition"):
        m.initial_condition(lambda x, sol: {"u": x[0] > 0})
    with pytest.raises(TraceError, match="condition"):
        m.initial_condition(lambda x, sol: {"u": (x[0] > 0) * 1.0})
    with pytest.raises(TraceError, match="condition"):
        m.initial_condition(lambda x, sol: {"u": np.where(x[0], 1.0, 0.0)})


def test_string_parameters_only_in_cpp():
    m = model()
    m.parameter("label", "a")
    with pytest.raises(TraceError, match="string"):
        m.initial_condition(lambda x, sol: {"u": sol.params.label})
