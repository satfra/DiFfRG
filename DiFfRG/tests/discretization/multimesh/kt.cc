#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <boilerplate/kt_models.hh>
#include <discretization/FEM/cg_test_model.hh>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/data/output_path.hh>
#include <DiFfRG/discretization/mesh/no_adaptivity.hh>
#include <DiFfRG/discretization/multimesh/composite.hh>
#include <DiFfRG/discretization/multimesh/split.hh>
#include <DiFfRG/timestepping/sundials_ida.hh>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <vector>

using namespace dealii;
using namespace DiFfRG;
using namespace cg_test;

namespace
{
  constexpr double weight = 1.3, weight_mass = 0.7;

  /// Two fields with coupled advective fluxes, diffused under KT; the KT boundary ghosts hold the initial values.
  class CoupledKT : public def::AbstractModel<CoupledKT, ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>>>,
                    public def::Time,
                    public def::LLFFlux<CoupledKT>,
                    public def::FlowBoundaries<CoupledKT>,
                    public def::FVDefaultBoundaries<CoupledKT>,
                    public def::AD<CoupledKT>
  {
  public:
    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      const auto s = solution(x);
      values[0] = s[0];
      values[1] = s[1];
    }
    std::array<double, 2> solution(const Point<1> &x) const
    {
      return {1. + 0.3 * std::sin(2. * x[0]), 0.5 + 0.2 * x[0]};
    }
    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      F[0][0] = 0.5 * u[0] * u[0] * (1. + 0.2 * u[1]);
      F[1][0] = 0.3 * u[1] + 0.1 * u[0];
    }
    template <typename NT, typename Solution>
    void diffusion_flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      const auto &du = get<"fe_derivatives">(sol);
      F[0] = -0.1 * du[0];
      F[1] = -0.05 * du[1];
    }
    template <int mdim, typename NumberType, size_t n_components>
    bool apply_boundary_stencil(def::BoundaryStencilValues<mdim, NumberType, n_components> &u_stencil,
                                def::BoundaryStencilPoints<mdim> &x_stencil, const Point<mdim> &x_face) const
    {
      Testing::fill_face_ghost_solution_boundary_stencil(u_stencil, x_stencil, x_face,
                                                         [this](const Point<1> &x) { return solution(x); });
      return true;
    }
  };

  /// CoupledKT with u and v in wave-speed blocks of their own.
  class CoupledKTBlocks : public CoupledKT
  {
  public:
    template <size_t n> void wave_speed_blocks(std::array<int, n> &blocks) const { blocks = {0, 1}; }
  };

  ConfigTree with_grid(ConfigTree config, const std::string &label, const std::string &grid)
  {
    config().as_object()["discretization"].as_object()["grids"] =
        json::value({{label, {{"grid", {{"x_grid", grid}}}}}});
    return config;
  }

  template <typename Assembler> struct Fixture {
    Vector<double> u, u_dot;
    SparseMatrix<double> J;
    Assembler *assembler;

    template <typename State> void set(Assembler &a, const State &state)
    {
      assembler = &a;
      u = state.spatial_data();
      u_dot = u;
      for (uint i = 0; i < u_dot.size(); ++i)
        u_dot[i] = std::sin(1. + i);
    }
    Vector<double> residual(const Vector<double> &at)
    {
      Vector<double> r(at.size());
      assembler->residual(r, at, weight, u_dot, weight_mass);
      return r;
    }
    SparseMatrix<double> &jacobian()
    {
      assembler->reinit_matrix(J);
      assembler->jacobian(J, u, weight, u_dot, 0., weight_mass);
      return J;
    }
  };
  /**
   * u: Burgers-like with a v-dependent speed, for KT; v: diffused and sourced by u, for CG, which reads flux() only.
   * The wave speeds of u alone set KT's dissipation of u, whatever v's flux.
   */
  class FlowKT : public def::AbstractModel<FlowKT, ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>>>,
                 public def::Time,
                 public def::LLFFlux<FlowKT>,
                 public def::FlowBoundaries<FlowKT>,
                 public def::FVDefaultBoundaries<FlowKT>,
                 public def::AD<FlowKT>
  {
  public:
    static constexpr bool use_hessians = false;

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      const auto s = solution(x);
      values[0] = s[0];
      values[1] = s[1];
    }
    std::array<double, 2> solution(const Point<1> &x) const
    {
      return {1. + 0.3 * std::sin(3. * x[0]), 0.5 + 0.2 * std::cos(2. * x[0])};
    }
    template <size_t n> void wave_speed_blocks(std::array<int, n> &blocks) const { blocks = {0, 1}; }
    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      F[0][0] = 0.25 * u[0] * u[0] * (1. + 0.5 * u[1]);
      F[1][0] = -0.05 * get<"fe_derivatives">(sol)[1][0];
    }
    template <typename NT, typename Solution>
    void diffusion_flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      F[0] = -0.02 * get<"fe_derivatives">(sol)[0];
      F[1] = 0.;
    }
    template <typename NT, typename Solution>
    void source(std::array<NT, 2> &S, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      S[0] = 0.;
      S[1] = -0.3 * u[0];
    }
    template <int mdim, typename NumberType, size_t n_components>
    bool apply_boundary_stencil(def::BoundaryStencilValues<mdim, NumberType, n_components> &u_stencil,
                                def::BoundaryStencilPoints<mdim> &x_stencil, const Point<mdim> &x_face) const
    {
      Testing::fill_face_ghost_solution_boundary_stencil(u_stencil, x_stencil, x_face,
                                                         [this](const Point<1> &x) { return solution(x); });
      return true;
    }
  };

  /// The x_grid of @p n cells on [0, 1].
  std::string cells(const int n) { return "0:" + std::to_string(1. / n) + ":1"; }

  /// The parameters of the flows, with grid "u" on @p grid_u and grid "v" on @p grid_v.
  ConfigTree flow_config(const std::string &grid_u, const std::string &grid_v)
  {
    auto config = with_grid(make_config(1, 2, grid_u), "v", grid_v);
    config().as_object()["timestepping"] = json::value(
        {{"final_time", 0.1},
         {"output_dt", 0.1},
         {"implicit",
          {{"dt", 1e-3}, {"minimal_dt", 1e-8}, {"maximal_dt", 1e-2}, {"abs_tol", 1e-11}, {"rel_tol", 1e-9}}}});
    config().as_object()["output"] = json::value({{"verbosity", 0}, {"vtk", false}, {"hdf5", false}});
    return config;
  }

  /// Run @p assembler with IDA from @p state to the final time.
  template <typename Assembler, typename State> void run_flow(const ConfigTree &config, Assembler &assembler, State &state)
  {
    const auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "kt_flow", "kt_flow");
    OutputSession<Assembler> data_out(path, config);
    NoAdaptivity<Vector<double>> adaptor;
    TimeStepperSUNDIALS_IDA<Assembler> time_stepper(config, assembler, data_out, adaptor);
    time_stepper.run(state, 0., config.get_double("/timestepping/final_time"));
  }

  /// The end of a split flow: the global state, the global index of every dof of grid u and of grid v, and the
  /// centre and u of every cell of grid u.
  struct SplitFlowResult {
    Vector<double> state;
    std::vector<types::global_dof_index> global_u, global_v;
    std::vector<std::pair<double, double>> u;
  };

  /// A split flow with u on a KT grid @p grid_u and v on a grid @p grid_v of scheme @p Scheme.
  template <template <typename...> class Scheme>
  SplitFlowResult split_flow(const std::string &grid_u, const std::string &grid_v)
  {
    using Discretization = Split::Discretization<FlowKT, Split::Grid<FV::Discretization, RectangularMeshSerial<1>, "u">,
                                                 Split::Grid<Scheme, RectangularMeshSerial<1>, "v">>;
    using Assembler = Split::Assembler<Discretization>;
    const auto config = flow_config(grid_u, grid_v);
    FlowKT model;
    RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))},
        mesh_v{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v"))};
    Discretization discretization(mesh_u, mesh_v, config);
    Assembler assembler(discretization, model, config);
    MultiMesh::FlowingVariables state(assembler);
    state.interpolate();
    run_flow(config, assembler, state);

    SplitFlowResult result{state.spatial_data(), assembler.dof_map(0).global, assembler.dof_map(1).global, {}};
    std::vector<types::global_dof_index> dofs(2);
    for (const auto &cell : discretization.template grid<0>().get_dof_handler().active_cell_iterators()) {
      cell->get_dof_indices(dofs);
      result.u.emplace_back(cell->center()[0], result.state[result.global_u[dofs[0]]]);
    }
    return result;
  }
} // namespace

TEST_CASE("A KT grid in a composite assembles as on its own", "[multimesh]")
{
  DiFfRG::Init();
  using ModelCG = ModelRich<1, false, false, false>;
  using DiscretizationCG = CG::Discretization<ModelCG, RectangularMeshSerial<1>>;
  using DiscretizationKT = FV::Discretization<CoupledKT, RectangularMeshSerial<1>>;
  const auto config = with_grid(make_config(1, 2, "0:0.1:1"), "KT", "0:0.05:1");
  const auto config_cg = MultiMesh::grid_config(config, "CG"), config_kt = MultiMesh::grid_config(config, "KT");
  ModelCG model_cg;
  CoupledKT model_kt;
  RectangularMeshSerial<1> mesh_cg{Config::ConfigurationMesh<1>(config_cg)},
      mesh_kt{Config::ConfigurationMesh<1>(config_kt)};
  DiscretizationCG discretization_cg(mesh_cg, config_cg);
  DiscretizationKT discretization_kt(mesh_kt, config_kt);
  Composite::Assembler assembler(config, Composite::part(discretization_cg, model_cg, "CG"),
                                 Composite::part(discretization_kt, model_kt, "KT"));
  MultiMesh::FlowingVariables state(assembler);
  state.interpolate();
  Fixture<decltype(assembler)> composite;
  composite.set(assembler, state);

  FV::KurganovTadmor::Assembler<DiscretizationKT> alone(discretization_kt, model_kt, config_kt);
  const size_t first = discretization_cg.get_dof_handler().n_dofs(), n = discretization_kt.get_dof_handler().n_dofs();
  REQUIRE(assembler.n_dofs() == first + n);
  Vector<double> u(n), u_dot(n), r_alone(n);
  for (size_t i = 0; i < n; ++i) {
    u[i] = composite.u[first + i];
    u_dot[i] = composite.u_dot[first + i];
  }
  alone.residual(r_alone, u, weight, u_dot, weight_mass);
  const auto r = composite.residual(composite.u);
  REQUIRE(max_abs(r_alone) > 0.);
  for (size_t i = 0; i < n; ++i)
    REQUIRE(r_alone[i] == r[first + i]);
  SparseMatrix<double> J_alone;
  alone.reinit_matrix(J_alone);
  alone.jacobian(J_alone, u, weight, u_dot, 0., weight_mass);
  const auto &J = composite.jacobian();
  for (const auto &entry : J_alone)
    REQUIRE(entry.value() == J.el(first + entry.row(), first + entry.column()));
}

TEST_CASE("Split with u on a KT grid and v on a coarse CG grid: the jacobian matches finite differences",
          "[multimesh]")
{
  DiFfRG::Init();
  using Discretization = Split::Discretization<CoupledKT, Split::Grid<FV::Discretization, RectangularMeshSerial<1>, "u">,
                                               Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "v">>;
  const auto config = with_grid(make_config(1, 2, "0:0.05:1"), "v", "0:0.25:1");
  CoupledKT model;
  RectangularMeshSerial<1> mesh_u(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))),
      mesh_v(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v")));
  Discretization discretization(mesh_u, mesh_v, config);
  Split::Assembler<Discretization> assembler(discretization, model, config);
  MultiMesh::FlowingVariables state(assembler);
  state.interpolate();
  Fixture<Split::Assembler<Discretization>> split;
  split.set(assembler, state);
  // As in the single-grid KT tests: the limited reconstruction is only piecewise smooth.
  require_jacobian_matches_finite_differences(split, 1e-4);
}

TEST_CASE("On a KT grid, the fields of other grids stay out of the wave speeds of its own", "[multimesh]")
{
  DiFfRG::Init();
  // CoupledKT puts u and v into one wave-speed block; split onto two KT grids, each grid's own field gets its own.
  using Discretization = Split::Discretization<CoupledKT, Split::Grid<FV::Discretization, RectangularMeshSerial<1>, "u">,
                                               Split::Grid<FV::Discretization, RectangularMeshSerial<1>, "v">>;
  const auto config = with_grid(make_config(1, 2, "0:0.05:1"), "v", "0:0.05:1");
  CoupledKT model;
  RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))},
      mesh_v{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v"))};
  Discretization discretization(mesh_u, mesh_v, config);
  Split::Assembler<Discretization> assembler(discretization, model, config);
  MultiMesh::FlowingVariables state(assembler);
  state.interpolate();
  Fixture<Split::Assembler<Discretization>> split;
  split.set(assembler, state);
  const auto r_split = split.residual(split.u);

  // The deviation of the split residual from that of a single KT grid with the wave-speed blocks of @p single.
  const auto deviation = [&](auto single) {
    using Single = FV::Discretization<decltype(single), RectangularMeshSerial<1>>;
    RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config)};
    Single discretization_single(mesh, config);
    FV::KurganovTadmor::Assembler<Single> alone(discretization_single, single, config);
    const size_t n = discretization_single.get_dof_handler().n_dofs();
    REQUIRE(n == assembler.n_dofs());
    // Both grids number their dofs as the single grid does.
    std::vector<types::global_dof_index> global(n);
    for (size_t i = 0; i < n; ++i)
      global[i] = assembler.dof_map(0).global[i] != MultiMesh::DofMap::foreign ? assembler.dof_map(0).global[i]
                                                                               : assembler.dof_map(1).global[i];
    Vector<double> u(n), u_dot(n), r(n);
    for (size_t i = 0; i < n; ++i) {
      u[i] = split.u[global[i]];
      u_dot[i] = split.u_dot[global[i]];
    }
    alone.residual(r, u, weight, u_dot, weight_mass);
    double worst = 0.;
    for (size_t i = 0; i < n; ++i)
      worst = std::max(worst, std::abs(r[i] - r_split[global[i]]));
    return worst;
  };
  const double shared = deviation(CoupledKT{}), separate = deviation(CoupledKTBlocks{});
  INFO("deviation from one shared block " << shared << ", from separate blocks " << separate);
  REQUIRE(shared > 1e-8);
  REQUIRE(separate < 1e-13);
}

TEST_CASE("A KT flow split onto identical grids is the single-grid KT flow", "[multimesh]")
{
  DiFfRG::Init();
  const auto config = flow_config(cells(40), cells(40));
  using Discretization = FV::Discretization<FlowKT, RectangularMeshSerial<1>>;
  FlowKT model;
  RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config)};
  Discretization discretization(mesh, config);
  FV::KurganovTadmor::Assembler<Discretization> assembler(discretization, model, config);
  FV::FlowingVariables<Discretization> state(discretization);
  state.interpolate(model);
  run_flow(config, assembler, state);

  // Both grids number their dofs as the single grid does; u is owned by grid u, v by grid v.
  const auto split = split_flow<FV::Discretization>(cells(40), cells(40));
  const auto &single = state.spatial_data();
  REQUIRE(split.state.size() == single.size());
  double worst = 0.;
  for (const auto &cell : discretization.get_dof_handler().active_cell_iterators()) {
    std::vector<types::global_dof_index> dofs(2);
    cell->get_dof_indices(dofs);
    for (const auto i : dofs) {
      const auto global = split.global_u[i] != MultiMesh::DofMap::foreign ? split.global_u[i] : split.global_v[i];
      worst = std::max(worst, std::abs(single[i] - split.state[global]));
    }
  }
  INFO("max deviation " << worst);
  REQUIRE(worst < 1e-8);
}

TEST_CASE("A split flow with u on KT and v on a 4x coarser CG grid converges at second order", "[multimesh]")
{
  DiFfRG::Init();
  // u averaged over the 20 cells of the coarsest KT grid, which the finer ones refine.
  constexpr int n_coarse = 20;
  std::vector<std::array<double, n_coarse>> u;
  for (const int n : {n_coarse, 2 * n_coarse, 4 * n_coarse, 8 * n_coarse}) {
    auto &averages = u.emplace_back();
    averages.fill(0.);
    for (const auto &[x, u_cell] : split_flow<CG::Discretization>(cells(n), cells(n / 4)).u)
      averages[std::min(n_coarse - 1, int(x * n_coarse))] += u_cell * n_coarse / n;
  }
  std::vector<double> difference(u.size() - 1, 0.);
  for (size_t k = 0; k < difference.size(); ++k)
    for (int i = 0; i < n_coarse; ++i) {
      REQUIRE(std::isfinite(u[k + 1][i]));
      difference[k] = std::max(difference[k], std::abs(u[k + 1][i] - u[k][i]));
    }
  INFO("max |u(n) - u(2n)| for n = 20, 40, 80: " << difference[0] << ", " << difference[1] << ", " << difference[2]);
  // First order would halve them.
  REQUIRE(difference[1] < difference[0] / 2.5);
  REQUIRE(difference[2] < difference[1] / 2.5);
}

namespace
{
  /// Transfer component 1 of FV-like cell averages of a linear field onto a Q2 grid of another mesh.
  template <int dim> double linear_field_transfer_error()
  {
    const auto f = [](const Point<dim> &x) {
      double value = 0.3;
      for (int d = 0; d < dim; ++d)
        value += (1.2 - 1.9 * d) * x[d];
      return value;
    };
    Point<dim> lo, hi;
    std::vector<unsigned int> cells_source(dim), cells_target(dim);
    for (int d = 0; d < dim; ++d) {
      lo[d] = -0.5 + 0.1 * d;
      hi[d] = 1.0 + 0.2 * d;
      cells_source[d] = 7 - 2 * d;
      cells_target[d] = 3 + d;
    }
    Triangulation<dim> mesh_source, mesh_target;
    GridGenerator::subdivided_hyper_rectangle(mesh_source, cells_source, lo, hi);
    GridGenerator::subdivided_hyper_rectangle(mesh_target, cells_target, lo, hi);
    DoFHandler<dim> source(mesh_source), target(mesh_target);
    source.distribute_dofs(FESystem<dim>(FE_DGQ<dim>(0), 2));
    target.distribute_dofs(FE_Q<dim>(2));

    // Cell averages of a linear field are its values at the cell centres.
    Vector<double> averages(source.n_dofs());
    std::vector<types::global_dof_index> dofs(2);
    for (const auto &cell : source.active_cell_iterators()) {
      cell->get_dof_indices(dofs);
      averages[dofs[0]] = std::sin(5. * cell->center()[0]);
      averages[dofs[1]] = f(cell->center());
    }
    const auto support = DoFTools::map_dofs_to_support_points(MappingQ1<dim>(), target);
    const auto P = MultiMesh::l2_transfer(target, 0, source, 1);
    double worst = 0.;
    for (const auto &[i, x] : support) {
      double value = 0.;
      for (const auto &[j, w] : P[i])
        value += w * averages[j];
      worst = std::max(worst, std::abs(value - f(x)));
    }
    return worst;
  }
} // namespace

TEST_CASE("A field of cell averages is read on another grid as its linear reconstruction", "[multimesh]")
{
  DiFfRG::Init();
  // Exact for a linear field: the cell averages alone would be steps.
  REQUIRE(linear_field_transfer_error<1>() < 1e-12);
  REQUIRE(linear_field_transfer_error<2>() < 1e-12);
}
