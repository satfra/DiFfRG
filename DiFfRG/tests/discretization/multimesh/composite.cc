#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <discretization/FEM/cg_test_model.hh>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/multimesh/composite.hh>

#include <cmath>
#include <string>

using namespace dealii;
using namespace DiFfRG;
using namespace cg_test;

namespace
{
  template <bool extractors>
  using Extractors = std::conditional_t<extractors, ExtractorDescriptor<Scalar<"a">, Scalar<"b">>, ExtractorDescriptor<>>;

  /// owned_extractors: @p name if the models have extractors.
  template <bool extractors> constexpr auto owned(const char *name)
  {
    if constexpr (extractors)
      return std::array{name};
    else
      return std::array<const char *, 0>{};
  }

  /// One field u; its flux reads the extractor b of the other model, its source the extractor a it owns.
  template <bool extractors>
  class ModelU : public def::AbstractModel<ModelU<extractors>, ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">>,
                                                                                    VariableDescriptor<>, Extractors<extractors>>>,
                 public def::Time,
                 public def::NoNumFlux<ModelU<extractors>>,
                 public def::FlowBoundaries<ModelU<extractors>>,
                 public def::AD<ModelU<extractors>>
  {
  public:
    static constexpr bool use_hessians = false;
    static constexpr auto owned_extractors = owned<extractors>("a");

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = 1. + 0.3 * std::sin(2. * x[0]);
    }
    template <int d, typename Vector> std::array<double, 1> EoM(const Point<d> &x, const Vector &) const
    {
      return {{x[0] - 0.37}};
    }
    template <typename NT, typename Solution>
    void extract(std::array<NT, Extractors<extractors>::total_size> &e, const Point<1> &, const Solution &sol) const
    {
      if constexpr (extractors) e[0] = get<"fe_functions">(sol)[0] * get<"fe_functions">(sol)[0];
    }
    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, 1, NT>, 1> &F, const Point<1> &, const Solution &sol) const
    {
      NT b = 0.;
      if constexpr (extractors) b = get<"extractors">(sol)[1];
      F[0][0] = -(0.2 + 0.1 * b * b) * get<"fe_derivatives">(sol)[0][0];
    }
    template <typename NT, typename Solution>
    void source(std::array<NT, 1> &S, const Point<1> &, const Solution &sol) const
    {
      NT a = 0.;
      if constexpr (extractors) a = get<"extractors">(sol)[0];
      S[0] = get<"fe_functions">(sol)[0] * (0.1 + a);
    }
  };

  /// Two fields p, q; the flux of q reads the extractor a of the other model, b = p q at the EoM is its own.
  template <bool extractors>
  class ModelPQ
      : public def::AbstractModel<ModelPQ<extractors>,
                                  ComponentDescriptor<FEFunctionDescriptor<Scalar<"p">, Scalar<"q">>, VariableDescriptor<>,
                                                      Extractors<extractors>>>,
        public def::Time,
        public def::LLFFlux<ModelPQ<extractors>>,
        public def::FlowBoundaries<ModelPQ<extractors>>,
        public def::AD<ModelPQ<extractors>>
  {
  public:
    static constexpr bool use_hessians = false;
    static constexpr auto owned_extractors = owned<extractors>("b");

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = 0.5 + 0.2 * std::cos(3. * x[0]);
      values[1] = 1. - 0.3 * x[0] * x[0];
    }
    template <int d, typename Vector> std::array<double, 1> EoM(const Point<d> &x, const Vector &) const
    {
      return {{x[0] - 0.61}};
    }
    template <typename NT, typename Solution>
    void extract(std::array<NT, Extractors<extractors>::total_size> &e, const Point<1> &, const Solution &sol) const
    {
      if constexpr (extractors) e[1] = get<"fe_functions">(sol)[0] * get<"fe_functions">(sol)[1];
    }
    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      NT a = 0.;
      if constexpr (extractors) a = get<"extractors">(sol)[0];
      const auto &u = get<"fe_functions">(sol);
      F[0][0] = 0.3 * u[0] * u[1];
      F[1][0] = 0.2 * u[1] * u[1] + 0.1 * a * u[0];
    }
    template <typename NT, typename Solution>
    void source(std::array<NT, 2> &S, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      S[0] = u[0] * u[1];
      S[1] = -0.5 * u[0];
    }
  };

  constexpr double weight = 1.3, weight_mass = 0.7;

  ConfigTree make_composite_config()
  {
    auto config = make_config(1, 2, "0:0.1:1");
    config().as_object()["discretization"].as_object()["grids"] =
        json::value({{"PQ", {{"fe_order", 1}, {"grid", {{"x_grid", "0:0.0625:1"}}}}}});
    return config;
  }

  /// u on a CG grid, (p, q) on a DG grid of another resolution and order.
  template <bool extractors> struct CompositeSetup {
    using DiscretizationU = CG::Discretization<ModelU<extractors>, RectangularMeshSerial<1>>;
    using DiscretizationPQ = DG::Discretization<ModelPQ<extractors>, RectangularMeshSerial<1>>;
    using Assembler = Composite::Assembler<Composite::Part<DiscretizationU, ModelU<extractors>>,
                                           Composite::Part<DiscretizationPQ, ModelPQ<extractors>>>;

    CompositeSetup(const ConfigTree &config)
        : config_u(MultiMesh::grid_config(config, "U")), config_pq(MultiMesh::grid_config(config, "PQ")),
          mesh_u(Config::ConfigurationMesh<1>(config_u)), mesh_pq(Config::ConfigurationMesh<1>(config_pq)),
          discretization_u(mesh_u, config_u), discretization_pq(mesh_pq, config_pq),
          assembler(config, Composite::part(discretization_u, model_u, "U"),
                    Composite::part(discretization_pq, model_pq, "PQ")),
          state(assembler)
    {
      state.interpolate();
      u = state.spatial_data();
      u_dot = u;
      for (uint i = 0; i < u_dot.size(); ++i)
        u_dot[i] = std::sin(1. + i);
    }

    Vector<double> residual(const Vector<double> &at)
    {
      Vector<double> r(at.size());
      assembler.residual(r, at, weight, u_dot, weight_mass);
      return r;
    }

    SparseMatrix<double> &jacobian()
    {
      assembler.reinit_matrix(J);
      assembler.jacobian(J, u, weight, u_dot, 0., weight_mass);
      return J;
    }

    ConfigTree config_u, config_pq;
    ModelU<extractors> model_u;
    ModelPQ<extractors> model_pq;
    RectangularMeshSerial<1> mesh_u, mesh_pq;
    DiscretizationU discretization_u;
    DiscretizationPQ discretization_pq;
    Assembler assembler;
    MultiMesh::FlowingVariables<Assembler> state;
    Vector<double> u, u_dot;
    SparseMatrix<double> J;
  };
} // namespace

TEST_CASE("A composite of decoupled models reproduces each model on its own", "[multimesh]")
{
  DiFfRG::Init();
  CompositeSetup<false> composite(make_composite_config());
  CG::Assembler<typename CompositeSetup<false>::DiscretizationU> alone_u(composite.discretization_u, composite.model_u,
                                                                          composite.config_u);
  DG::Assembler<typename CompositeSetup<false>::DiscretizationPQ> alone_pq(composite.discretization_pq,
                                                                           composite.model_pq, composite.config_pq);
  const auto n_u = composite.discretization_u.get_dof_handler().n_dofs();
  const auto n_pq = composite.discretization_pq.get_dof_handler().n_dofs();
  REQUIRE(composite.assembler.n_dofs() == n_u + n_pq);

  const auto slice = [](const Vector<double> &v, const size_t first, const size_t n) {
    Vector<double> s(n);
    for (size_t i = 0; i < n; ++i)
      s[i] = v[first + i];
    return s;
  };
  const auto r = composite.residual(composite.u);
  const auto &J = composite.jacobian();
  const auto check = [&](auto &alone, const size_t first, const size_t n) {
    const auto u = slice(composite.u, first, n), u_dot = slice(composite.u_dot, first, n);
    Vector<double> r_alone(n);
    alone.residual(r_alone, u, weight, u_dot, weight_mass);
    REQUIRE(max_abs(r_alone) > 0.);
    for (size_t i = 0; i < n; ++i)
      REQUIRE(r_alone[i] == r[first + i]);
    SparseMatrix<double> J_alone;
    alone.reinit_matrix(J_alone);
    alone.jacobian(J_alone, u, weight, u_dot, 0., weight_mass);
    for (const auto &entry : J_alone)
      REQUIRE(entry.value() == J.el(first + entry.row(), first + entry.column()));
  };
  check(alone_u, 0, n_u);
  check(alone_pq, n_u, n_pq);
  // Nothing couples the two grids.
  for (const auto &entry : J)
    if ((entry.row() < n_u) != (entry.column() < n_u)) REQUIRE(entry.value() == 0.);
}

TEST_CASE("Extractors owned by the other grid enter the composite jacobian exactly", "[multimesh]")
{
  DiFfRG::Init();
  CompositeSetup<true> composite(make_composite_config());
  require_jacobian_matches_finite_differences(composite);
}

TEST_CASE("A composite flow restores from its snapshot state", "[multimesh]")
{
  DiFfRG::Init();
  CompositeSetup<true> source(make_composite_config()), target(make_composite_config());
  Vector<double> u = source.u;
  for (uint i = 0; i < u.size(); ++i)
    u[i] += 0.01 * std::cos(3. * i);
  const auto state = source.assembler.capture_snapshot_state(u);
  Vector<double> restored;
  target.assembler.restore_snapshot_state(state, restored);
  REQUIRE(restored.size() == u.size());
  for (uint i = 0; i < u.size(); ++i)
    REQUIRE(restored[i] == u[i]);
}
