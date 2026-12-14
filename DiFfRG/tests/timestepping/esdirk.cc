#include "DiFfRG/discretization/FV/assembler/KurganovTadmor.hh"
#include "DiFfRG/discretization/FV/discretization.hh"
#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/timestepping/timestep_control/pi.hh>
#include <boilerplate/kt_models.hh>
#include <boilerplate/models.hh>
#include <boilerplate/timestepping.hh>

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace DiFfRG;

namespace
{
  constexpr uint dim = 1;
  template <typename Model> using DGDisc = DG::Discretization<Model, RectangularMeshSerial<dim>>;
  template <typename Model> using DGAsm = DG::Assembler<DGDisc<Model>>;

  const double esdirk_kind = static_cast<double>(ImplicitTimestepperKind::esdirk);

  /// Largest error at t = 1 of du/dt = u (exact in space on this DG space), integrated with fixed steps dt.
  double exponential_error(const std::string &method, const double dt)
  {
    using Model = Testing::ModelExp<dim>;
    using Assembler = DGAsm<Model>;
    ConfigTree config =
        json::value({{"physical", {{"Lambda", 1.}}},
                     {"discretization",
                      {{"fe_order", 1},
                       {"overintegration", 0},
                       {"output_subdivisions", 1},
                       {"EoM_abs_tol", 1e-10},
                       {"EoM_max_iter", 0},
                       {"grid", {{"x_grid", "0:0.25:1"}, {"y_grid", "0:0.1:1"}, {"z_grid", "0:0.1:1"}, {"refine", 0}}},
                       {"adaptivity",
                        {{"start_adapt_at", 0.},
                         {"adapt_dt", 1e-1},
                         {"level", 0},
                         {"refine_percent", 1e-1},
                         {"coarsen_percent", 5e-2}}}}},
                     // minimal_dt = maximal_dt = dt: every step is accepted, so the steps are fixed. The tolerances
                     // only set the Newton tolerance; the problem is linear, so Newton is exact anyway.
                     {"timestepping",
                      {{"final_time", 1.},
                       {"output_dt", 1.},
                       {"implicit",
                        {{"dt", dt},
                         {"minimal_dt", dt},
                         {"maximal_dt", dt},
                         {"abs_tol", 1e-14},
                         {"rel_tol", 1e-12},
                         {"esdirk_method", method}}}}},
                     {"output", {{"verbosity", 0}, {"vtk", false}}}});
    Testing::PhysicalParameters p_prm;
    p_prm.initial_x0[0] = 1.;
    p_prm.initial_x1[0] = 1.;
    Model model(p_prm);
    RectangularMeshSerial<dim> mesh{Config::ConfigurationMesh<dim>(config)};
    DGDisc<Model> discretization(mesh, config);
    Assembler assembler(discretization, model, config);
    const auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "esdirk_order_" + method,
                                            "esdirk_order_" + method);
    OutputSession<Assembler> data_out(path, config);
    TimeStepperESDIRK<Assembler> stepper(config, assembler, data_out);
    FE::FlowingVariables<DGDisc<Model>> state(discretization);
    state.interpolate(model);
    stepper.run(state, 0., 1.);

    model.set_time(1.);
    const auto &support_points = discretization.get_support_points();
    double error = 0.;
    for (uint i = 0; i < support_points.size(); ++i)
      error = std::max(error, std::abs(state.spatial_data()[i] - model.solution(support_points[i])[0]));
    return error;
  }

  /// ModelBurgersKT, with the hook giving every cell the absolute tolerance 1e-3.
  template <bool with_hook> class BurgersKT : public Testing::ModelBurgersKT<dim>
  {
  public:
    using Testing::ModelBurgersKT<dim>::ModelBurgersKT;
    template <int d, typename Solution, size_t n>
    void abs_tolerances(std::array<double, n> &atol, const dealii::Point<d> &, const Solution &, double, double) const
      requires with_hook
    {
      atol.fill(1e-3);
    }
  };

  /// Largest error at t = 1 of the KT Burgers model with abs_tol = rel_tol = 1e-10. Its profile u = x / (t + 1) stays
  /// linear, which the reconstruction reproduces, so the error is that of the time integration.
  template <bool with_hook> double burgers_kt_error()
  {
    using Model = BurgersKT<with_hook>;
    using Discretization = FV::Discretization<Model, RectangularMeshSerial<dim>>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model>;
    ConfigTree config = json::value(
        {{"physical", {{"Lambda", 1.}}},
         {"discretization",
          {{"fe_order", 0},
           {"overintegration", 0},
           {"output_subdivisions", 1},
           {"EoM_abs_tol", 1e-10},
           {"EoM_max_iter", 0},
           {"grid", {{"x_grid", "0:0.1:1"}, {"y_grid", "0:0.1:1"}, {"z_grid", "0:0.1:1"}, {"refine", 0}}},
           {"adaptivity",
            {{"start_adapt_at", 0.},
             {"adapt_dt", 1e-1},
             {"level", 0},
             {"refine_percent", 1e-1},
             {"coarsen_percent", 5e-2}}}}},
         {"timestepping",
          {{"final_time", 1.},
           {"output_dt", 1.},
           {"implicit",
            {{"dt", 1e-3}, {"minimal_dt", 1e-10}, {"maximal_dt", 1.}, {"abs_tol", 1e-10}, {"rel_tol", 1e-10}}}}},
         {"output", {{"verbosity", 0}, {"vtk", false}}}});
    Testing::PhysicalParameters p_prm;
    p_prm.initial_x0[0] = 0.;
    p_prm.initial_x1[0] = 1.;
    Model model(p_prm);
    RectangularMeshSerial<dim> mesh{Config::ConfigurationMesh<dim>(config)};
    Discretization discretization(mesh, config);
    Assembler assembler(discretization, model, config);
    const auto path =
        OutputPath::temporary(TemporaryRetention::remove_on_destruction, "esdirk_tolerances", "esdirk_tolerances");
    OutputSession<Assembler> data_out(path, config);
    TimeStepperESDIRK<Assembler> stepper(config, assembler, data_out);
    FV::FlowingVariables<Discretization> state(discretization);
    state.interpolate(model);
    stepper.run(state, 0., 1.);

    model.set_time(1.);
    const auto &support_points = discretization.get_support_points();
    double error = 0.;
    for (uint i = 0; i < support_points.size(); ++i)
      error = std::max(error, std::abs(state.spatial_data()[i] - model.solution(support_points[i])[0]));
    return error;
  }

  /// ModelHybridSmooth, counting the evaluations of the variables' flow.
  std::size_t variable_flow_evaluations = 0;
  class HybridModel : public Testing::ModelHybridSmooth<dim>
  {
  public:
    using Testing::ModelHybridSmooth<dim>::ModelHybridSmooth;
    template <typename Vector, typename Solution> void dt_variables(Vector &r_a, const Solution &sol) const
    {
      ++variable_flow_evaluations;
      Testing::ModelHybridSmooth<dim>::dt_variables(r_a, sol);
    }
  };
  using HybridDiscretization = CG::Discretization<HybridModel, RectangularMeshSerial<dim>>;
  using HybridAssembler = CG::Assembler<HybridDiscretization>;

  struct HybridResult {
    std::vector<double> u, v;
    std::size_t variable_flow_evaluations;
  };

  /// ModelHybridSmooth (FE function and variable) from 0 to final_time.
  HybridResult run_hybrid(const ConfigTree &config)
  {
    Testing::PhysicalParameters p_prm{};
    HybridModel model(p_prm);
    RectangularMeshSerial<dim> mesh{Config::ConfigurationMesh<dim>(config)};
    HybridDiscretization discretization(mesh, config);
    HybridAssembler assembler(discretization, model, config);
    const auto path =
        OutputPath::temporary(TemporaryRetention::remove_on_destruction, "esdirk_hybrid", "esdirk_hybrid");
    OutputSession<HybridAssembler> data_out(path, config);
    TimeStepperESDIRK<HybridAssembler> stepper(config, assembler, data_out);
    FE::FlowingVariables<HybridDiscretization> state(discretization);
    state.interpolate(model);
    variable_flow_evaluations = 0;
    stepper.run(state, 0., config.get_double("/timestepping/final_time"));
    return {{state.spatial_data().begin(), state.spatial_data().end()},
            {state.variable_data().begin(), state.variable_data().end()},
            variable_flow_evaluations};
  }

  ConfigTree hybrid_config(const json::value &implicit, const json::value &explicit_section, const double final_time,
                           const double output_dt)
  {
    json::object timestepping{{"final_time", final_time}, {"output_dt", output_dt}, {"implicit", implicit}};
    if (!explicit_section.is_null()) timestepping["explicit"] = explicit_section;
    return ConfigTree(
        json::value({{"physical", {{"Lambda", 1.}}},
                     {"discretization",
                      {{"fe_order", 1},
                       {"overintegration", 0},
                       {"output_subdivisions", 1},
                       {"EoM_abs_tol", 1e-12},
                       {"EoM_max_iter", 0},
                       {"grid", {{"x_grid", "0:0.1:1"}, {"y_grid", "0:0.1:1"}, {"z_grid", "0:0.1:1"}, {"refine", 0}}},
                       {"adaptivity", {{"start_adapt_at", 0.}, {"adapt_dt", 1e-1}, {"level", 0}}}}},
                     {"timestepping", timestepping},
                     {"output", {{"verbosity", 0}, {"vtk", false}}}}));
  }

  const json::value hybrid_implicit = {{"dt", 1e-3}, {"abs_tol", 1e-8}, {"rel_tol", 1e-6}};
  const json::value hybrid_explicit = {{"dt", 1e-2}, {"abs_tol", 1e-8}, {"rel_tol", 1e-6}};
} // namespace

TEST_CASE("ESDIRK methods have their order", "[timestepping][esdirk]")
{
  const auto order = [](const std::string &method, const double dt) {
    return std::log2(exponential_error(method, dt) / exponential_error(method, dt / 2.));
  };
  CHECK_THAT(order("euler", 0.05), Catch::Matchers::WithinAbs(1., 0.1));
  CHECK_THAT(order("trbdf2", 0.1), Catch::Matchers::WithinAbs(2., 0.1));
  CHECK_THAT(order("esdirk4", 0.2), Catch::Matchers::WithinAbs(4., 0.2));
  CHECK_THAT(order("esdirk5", 0.25), Catch::Matchers::WithinAbs(5., 0.3));
}

TEST_CASE("ESDIRK solves the DG and KT test models", "[timestepping][esdirk]")
{
  for (const std::string method : {"euler", "trbdf2", "esdirk4", "esdirk5"}) {
    DYNAMIC_SECTION(method)
    {
      // The local error control limits the time error: the global error accumulates over the steps, hence the
      // per-step tolerance of precision / 100 (see run()).
      const double precision = method == "euler" ? 5e-2 : 1e-3;
      {
        using Model = Testing::ModelConstant<dim>;
        REQUIRE(run<Model, DGDisc<Model>, DGAsm<Model>, TimeStepperESDIRK<DGAsm<Model>>>(
            "test_esdirk_constant_" + method, precision, "jacobian_diagnostics.csv", esdirk_kind, {1u}, true, method));
      }
      {
        using Model = Testing::ModelExp<dim>;
        REQUIRE(run<Model, DGDisc<Model>, DGAsm<Model>, TimeStepperESDIRK<DGAsm<Model>>>(
            "test_esdirk_exponential_" + method, precision, {}, std::numeric_limits<double>::quiet_NaN(), {}, true,
            method));
        if (method != "euler")
          REQUIRE(run<Model, DGDisc<Model>, DGAsm<Model>, TimeStepperESDIRK<DGAsm<Model>>>(
              "test_esdirk_exponential_tight_" + method, 1e-6, {}, std::numeric_limits<double>::quiet_NaN(), {}, true,
              method));
      }
      {
        using Model = Testing::ModelBurgers<dim>;
        REQUIRE(run<Model, DGDisc<Model>, DGAsm<Model>, TimeStepperESDIRK<DGAsm<Model>>>(
            "test_esdirk_burgers_" + method, precision, {}, std::numeric_limits<double>::quiet_NaN(), {}, true,
            method));
      }
      {
        using Model = Testing::ModelBurgersKT<dim>;
        using Discretization = FV::Discretization<Model, RectangularMeshSerial<dim>>;
        using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model>;
        REQUIRE(run<Model, Discretization, Assembler, TimeStepperESDIRK<Assembler>>(
            "test_esdirk_burgers_kt_" + method, 5e-2, {}, std::numeric_limits<double>::quiet_NaN(), {}, true, method));
      }
    }
  }
}

TEST_CASE("ESDIRK on a 2D KT system and a two-component KT system", "[timestepping][esdirk][kt]")
{
  {
    using Model = Testing::ModelBurgers2DKT;
    using Discretization = FV::Discretization<Model, RectangularMeshSerial<2>>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model>;
    REQUIRE(run<Model, Discretization, Assembler, TimeStepperESDIRK<Assembler>>("test_esdirk_burgers_2d_kt", 6e-2));
  }
  {
    using Model = Testing::ModelTwoComponentBurgersKT<dim>;
    using Discretization = FV::Discretization<Model, RectangularMeshSerial<dim>>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization, Model>;
    REQUIRE(run<Model, Discretization, Assembler, TimeStepperESDIRK<Assembler>>("test_esdirk_two_component_kt", 5e-2));
  }
}

TEST_CASE("ESDIRK rejects invalid settings", "[timestepping][esdirk]")
{
  const auto attempt = [](const json::value &implicit, const json::value &explicit_section) {
    run_hybrid(hybrid_config(implicit, explicit_section, 0.1, 0.1));
  };

  // The model has variables, which need the explicit section.
  REQUIRE_THROWS_AS(attempt(hybrid_implicit, nullptr), std::invalid_argument);
  REQUIRE_NOTHROW(attempt(hybrid_implicit, hybrid_explicit));

  json::value unknown_method = hybrid_implicit;
  unknown_method.as_object()["esdirk_method"] = "rk4";
  REQUIRE_THROWS_AS(attempt(unknown_method, hybrid_explicit), std::invalid_argument);

  for (const char *coupling : {"lookahead", "ahead"}) {
    json::value bad_coupling = hybrid_explicit;
    bad_coupling.as_object()["coupling"] = coupling;
    REQUIRE_THROWS_WITH(attempt(hybrid_implicit, bad_coupling),
                        Catch::Matchers::ContainsSubstring(std::string("\"") + coupling + "\"") &&
                            Catch::Matchers::ContainsSubstring("choose half_step_ahead or trailing"));
  }
  json::value bad_method = hybrid_explicit;
  bad_method.as_object()["method"] = "euler";
  REQUIRE_THROWS_AS(attempt(hybrid_implicit, bad_method), std::invalid_argument);

  // The key that /timestepping/explicit/coupling replaced.
  json::value old_key = hybrid_explicit;
  old_key.as_object()["coupling_mode"] = 1;
  REQUIRE_THROWS_AS(attempt(hybrid_implicit, old_key), std::invalid_argument);
}

TEST_CASE("ESDIRK reads the model's per-dof absolute tolerances", "[timestepping][esdirk]")
{
  // The tolerances of 1e-10 alone resolve the flow far better than the model's 1e-3 does.
  const double tight = burgers_kt_error<false>(), loose = burgers_kt_error<true>();
  INFO("error with abs_tol: " << tight << ", with the model's tolerances: " << loose);
  REQUIRE(loose > 100. * tight);
  REQUIRE(loose < 1e-1);
}

TEST_CASE("ESDIRK output frames cost no evaluations of the variables' flow", "[timestepping][esdirk]")
{
  // Frames between explicit steps must neither shorten them nor evaluate the variables' flow: with or without error
  // control, the flow ends in the same state at the same cost however many frames it writes.
  for (const std::string method : {"abm", "rk45"})
    for (const bool error_control : {true, false}) {
      DYNAMIC_SECTION(method << (error_control ? ", error control" : ", fixed step"))
      {
        json::value explicit_section = hybrid_explicit;
        explicit_section.as_object()["method"] = method;
        explicit_section.as_object()["error_control"] = error_control;
        explicit_section.as_object()["dt"] = 0.03;
        const auto few = run_hybrid(hybrid_config(hybrid_implicit, explicit_section, 0.5, 0.5));
        const auto many = run_hybrid(hybrid_config(hybrid_implicit, explicit_section, 0.5, 0.01));
        REQUIRE(few.variable_flow_evaluations == many.variable_flow_evaluations);
        REQUIRE(few.v == many.v);
        REQUIRE(few.u == many.u);
      }
    }
}

TEST_CASE("ESDIRK's step control fails after 10 steps forced to minimal_dt", "[timestepping][esdirk]")
{
  // Every step succeeds, but the first `bad_steps` report an error of 100, which shrinks the step 4-5 fold each time,
  // below minimal_dt after 8 steps; the steps after that report 1e-3.
  struct ErrorSource {
    double error = 0.;
    double get_error() const { return error; }
    void set_ignore_nonconv(bool) {}
  };
  const auto run = [](const unsigned int bad_steps) {
    ErrorSource source;
    TC_PI<ErrorSource> tc(source, 1, 0., 1., 1e-2, 1e-7, 1e-1);
    unsigned int n = 0;
    auto step = [&](double, double) { source.error = ++n <= bad_steps ? 100. : 1e-3; };
    while (!tc.finished())
      tc.advance(step);
  };
  REQUIRE_NOTHROW(run(12));
  REQUIRE_THROWS_WITH(run(1000), Catch::Matchers::ContainsSubstring("minimal_dt"));
}
