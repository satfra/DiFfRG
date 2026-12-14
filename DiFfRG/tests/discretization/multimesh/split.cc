#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <discretization/FEM/cg_test_model.hh>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/FEM/assembler/cg.hh>
#include <DiFfRG/discretization/data/data.hh>
#include <DiFfRG/discretization/multimesh/split.hh>

#include <cmath>
#include <mutex>
#include <set>
#include <string>

using namespace dealii;
using namespace DiFfRG;
using namespace cg_test;

namespace
{
  constexpr double weight = 1.3, weight_mass = 0.7;

  /// The base parameters on @p grid_u, with grid "v" on @p grid_v, of order @p fe_order_v (default: fe_order).
  ConfigTree make_split_config(const int fe_order, const std::string &grid_u, const std::string &grid_v,
                               const int fe_order_v = 0)
  {
    auto config = make_config(1, fe_order, grid_u);
    config().as_object()["discretization"].as_object()["grids"] = json::value(
        {{"v", {{"fe_order", fe_order_v > 0 ? fe_order_v : fe_order}, {"grid", {{"x_grid", grid_v}}}}}});
    return config;
  }

  /// The FE component of every dof.
  std::vector<unsigned int> dof_components(const DoFHandler<1> &dof_handler)
  {
    std::vector<unsigned int> component(dof_handler.n_dofs());
    std::vector<types::global_dof_index> dofs(dof_handler.get_fe().n_dofs_per_cell());
    for (const auto &cell : dof_handler.active_cell_iterators()) {
      cell->get_dof_indices(dofs);
      for (unsigned int i = 0; i < dofs.size(); ++i)
        component[dofs[i]] = dof_handler.get_fe().system_to_component_index(i).first;
    }
    return component;
  }

  /// u on grid "u", v on grid "v", both CG.
  template <bool hessians, bool extractors> struct SplitSetup {
    using Model = ModelRich<1, false, hessians, extractors>;
    using Discretization = Split::Discretization<Model, Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "u">,
                                                 Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "v">>;
    using Assembler = Split::Assembler<Discretization>;
    using VectorType = Vector<double>;
    using SparseMatrixType = SparseMatrix<double>;

    SplitSetup(const ConfigTree &config)
        : config(config), mesh_u(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))),
          mesh_v(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v"))),
          discretization(mesh_u, mesh_v, config), assembler(discretization, model, config), state(assembler)
    {
      state.interpolate();
      u = state.spatial_data();
      u_dot = u;
      for (uint i = 0; i < u_dot.size(); ++i)
        u_dot[i] = std::sin(1. + i);
    }

    VectorType residual(const VectorType &at)
    {
      VectorType r(at.size());
      assembler.residual(r, at, weight, u_dot, weight_mass);
      return r;
    }

    SparseMatrixType &jacobian()
    {
      assembler.reinit_matrix(J);
      assembler.jacobian(J, u, weight, u_dot, 0., weight_mass);
      return J;
    }

    ConfigTree config;
    Model model;
    RectangularMeshSerial<1> mesh_u, mesh_v;
    Discretization discretization;
    Assembler assembler;
    MultiMesh::FlowingVariables<Assembler> state;
    VectorType u, u_dot;
    SparseMatrixType J;
  };

  /// The same model on one grid.
  template <bool hessians, bool extractors> struct SingleSetup {
    using Model = ModelRich<1, false, hessians, extractors>;
    using Discretization = CG::Discretization<Model, RectangularMeshSerial<1>>;

    SingleSetup(const ConfigTree &config)
        : config(config), mesh(Config::ConfigurationMesh<1>(config)), discretization(mesh, config),
          assembler(discretization, model, config)
    {
    }

    ConfigTree config;
    Model model;
    RectangularMeshSerial<1> mesh;
    Discretization discretization;
    CG::Assembler<Discretization> assembler;
  };
  /// Two coupled fields; evaluate_batch computes only the requested components and records which those were.
  class MaskModel : public def::AbstractModel<MaskModel, ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>>>,
                    public def::Time,
                    public def::NoNumFlux<MaskModel>,
                    public def::FlowBoundaries<MaskModel>,
                    public def::AD<MaskModel>
  {
  public:
    static constexpr bool use_hessians = false;

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = 1. + 0.3 * std::sin(2. * x[0]);
      values[1] = 0.5 + 0.4 * std::cos(3. * x[0]);
    }

    template <typename Out, typename Batch> void evaluate_batch(Out &out, const Batch &batch) const
    {
      {
        std::lock_guard lock(mutex);
        requests.insert({out.requested_component(0), out.requested_component(1)});
      }
      const auto u = batch.values(0), v = batch.values(1);
      const auto du = batch.derivatives(0, 0), dv = batch.derivatives(1, 0);
      for (size_t i = 0; i < batch.size(); ++i) {
        if (out.requested_component(0)) {
          out.flux(0, 0)[i] = 0.2 * du[i] * (1. + v[i] * v[i]);
          if (out.requested(Term::source)) out.source(0)[i] = u[i] * v[i];
        }
        if (out.requested_component(1)) {
          out.flux(1, 0)[i] = 0.1 * dv[i] + u[i] * u[i];
          if (out.requested(Term::source)) out.source(1)[i] = -v[i] * du[i];
        }
      }
    }

    mutable std::mutex mutex;
    mutable std::set<std::pair<bool, bool>> requests;
  };
} // namespace

TEST_CASE("Split onto identical grids reproduces the single-grid assembly", "[multimesh]")
{
  DiFfRG::Init();
  const int fe_order = GENERATE(1, 2);
  const auto config = make_split_config(fe_order, "0:0.0625:1", "0:0.0625:1");
  SplitSetup<true, true> split(config);
  SingleSetup<true, true> single(config);

  // Both grids carry both fields with the single grid's numbering; the global index of a dof is that of the grid
  // owning its field.
  const auto component = dof_components(single.discretization.get_dof_handler());
  const auto n = component.size();
  std::vector<types::global_dof_index> global(n);
  for (uint i = 0; i < n; ++i)
    global[i] = split.assembler.dof_map(component[i]).global[i];
  REQUIRE(split.assembler.n_dofs() == n);

  Vector<double> u(n), u_dot(n);
  for (uint i = 0; i < n; ++i) {
    u[i] = split.u[global[i]];
    u_dot[i] = split.u_dot[global[i]];
  }
  Vector<double> r_single(n);
  single.assembler.residual(r_single, u, weight, u_dot, weight_mass);
  const auto r_split = split.residual(split.u);
  REQUIRE(max_abs(r_single) > 0.);
  double worst = 0.;
  for (uint i = 0; i < n; ++i)
    worst = std::max(worst, std::abs(r_single[i] - r_split[global[i]]));
  INFO("residual deviation " << worst);
  REQUIRE(worst <= 1e-12 * max_abs(r_single));

  SparseMatrix<double> J_single;
  single.assembler.reinit_matrix(J_single);
  single.assembler.jacobian(J_single, u, weight, u_dot, 0., weight_mass);
  const auto &J_split = split.jacobian();
  std::vector<types::global_dof_index> local(n);
  for (uint i = 0; i < n; ++i)
    local[global[i]] = i;
  double scale = 0.;
  worst = 0.;
  for (const auto &entry : J_single) {
    scale = std::max(scale, std::abs(entry.value()));
    worst =
        std::max(worst, std::abs(entry.value() - J_split.el(global[entry.row()], global[entry.column()])));
  }
  for (const auto &entry : J_split)
    worst = std::max(worst, std::abs(entry.value() - J_single.el(local[entry.row()], local[entry.column()])));
  INFO("jacobian deviation " << worst << ", scale " << scale);
  REQUIRE(scale > 0.);
  REQUIRE(worst <= 1e-12 * scale);
}

TEST_CASE("The split jacobian, cross-grid blocks and extractor columns included, matches finite differences",
          "[multimesh]")
{
  DiFfRG::Init();
  const int fe_order = GENERATE(1, 2);
  SECTION("nested grids, ratio 3")
  {
    SplitSetup<true, true> split(make_split_config(fe_order, "0:0.125:1.5", "0:0.375:1.5"));
    require_jacobian_matches_finite_differences(split);
  }
  SECTION("unrelated grids")
  {
    SplitSetup<true, true> split(make_split_config(fe_order, "0:0.1:1", "0:0.3:1"));
    require_jacobian_matches_finite_differences(split);
  }
  SECTION("nested grids, the coarse one of lower order")
  {
    SplitSetup<true, true> split(make_split_config(fe_order + 1, "0:0.125:1.5", "0:0.375:1.5", fe_order));
    require_jacobian_matches_finite_differences(split);
  }
}

TEST_CASE("The L2 transfer reproduces fields of the target space and averages finer ones", "[multimesh]")
{
  DiFfRG::Init();
  // Q3 on the fine grid, Q2 on the nested coarse one: every fine cell lies in one coarse cell.
  const auto config = make_split_config(3, "0:0.125:1.5", "0:0.375:1.5", 2);
  SplitSetup<false, false> split(config);
  const auto &fine = split.discretization.grid<0>().get_dof_handler();
  const auto &coarse = split.discretization.grid<1>().get_dof_handler();

  // A quadratic is in both spaces: coarse -> fine and fine -> coarse are exact.
  const auto quadratic = [](const Point<1> &x) { return 0.3 + x[0] - 0.7 * x[0] * x[0]; };
  const auto nodal = [&](const auto &dof_handler, const auto &f) {
    std::vector<Point<1>> points(dof_handler.n_dofs());
    DoFTools::map_dofs_to_support_points(MappingQ1<1>(), dof_handler, points);
    Vector<double> v(dof_handler.n_dofs());
    for (uint i = 0; i < points.size(); ++i)
      v[i] = f(points[i]);
    return v;
  };
  const auto apply = [](const std::vector<MultiMesh::SparseRow> &P, const Vector<double> &source, const uint i) {
    double value = 0.;
    for (const auto &[j, w] : P[i])
      value += w * source[j];
    return value;
  };
  const auto component = [](const auto &dof_handler) { return dof_components(dof_handler); };
  for (const auto &[target, source] : {std::pair(&fine, &coarse), std::pair(&coarse, &fine)}) {
    const auto P = MultiMesh::l2_transfer(*target, 1, *source, 1);
    const auto exact = nodal(*target, quadratic), source_values = nodal(*source, quadratic);
    const auto c = component(*target);
    for (uint i = 0; i < c.size(); ++i)
      if (c[i] == 1) REQUIRE(std::abs(apply(P, source_values, i) - exact[i]) < 1e-12);
      else REQUIRE(P[i].empty());
  }

  // Constants are reproduced, so every row of a transfer sums to 1.
  const auto P = MultiMesh::l2_transfer(coarse, 1, fine, 1);
  const auto c = component(coarse);
  for (uint i = 0; i < c.size(); ++i)
    if (c[i] == 1) {
      double sum = 0.;
      for (const auto &term : P[i])
        sum += term.second;
      REQUIRE(std::abs(sum - 1.) < 1e-12);
    }
}

TEST_CASE("A split flow restores from its snapshot state", "[multimesh]")
{
  DiFfRG::Init();
  const auto config = make_split_config(2, "0:0.125:1.5", "0:0.375:1.5");
  SplitSetup<false, true> source(config), target(config);
  Vector<double> u = source.u;
  for (uint i = 0; i < u.size(); ++i)
    u[i] += 0.01 * std::cos(3. * i);
  const auto state = source.assembler.capture_snapshot_state(u);
  REQUIRE(state.parts.size() == 1);

  Vector<double> restored;
  target.assembler.restore_snapshot_state(state, restored);
  REQUIRE(restored.size() == u.size());
  for (uint i = 0; i < u.size(); ++i)
    REQUIRE(restored[i] == u[i]);
}

TEST_CASE("Each grid asks the model only for the fields it owns", "[multimesh]")
{
  DiFfRG::Init();
  using Discretization =
      Split::Discretization<MaskModel, Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "u">,
                            Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "v">>;
  const auto config = make_split_config(2, "0:0.125:1.5", "0:0.375:1.5");
  MaskModel model;
  RectangularMeshSerial<1> mesh_u(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))),
      mesh_v(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v")));
  Discretization discretization(mesh_u, mesh_v, config);
  Split::Assembler<Discretization> assembler(discretization, model, config);
  MultiMesh::FlowingVariables state(assembler);
  state.interpolate();
  const auto &u = state.spatial_data();

  Vector<double> residual(u.size());
  assembler.residual(residual, u, 1., u, 0.);
  SparseMatrix<double> jacobian;
  assembler.reinit_matrix(jacobian);
  assembler.jacobian(jacobian, u, 1., u, 0., 0.);
  REQUIRE(model.requests == std::set<std::pair<bool, bool>>{{true, false}, {false, true}});
  REQUIRE(residual.l2_norm() > 0.);
}
