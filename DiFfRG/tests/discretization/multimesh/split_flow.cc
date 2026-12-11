#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/data/output_path.hh>
#include <DiFfRG/discretization/mesh/no_adaptivity.hh>
#include <DiFfRG/discretization/multimesh/split.hh>
#include <DiFfRG/model/model.hh>
#include <DiFfRG/timestepping/sundials_ida.hh>

#include <cmath>
#include <string>
#include <vector>

using namespace dealii;
using namespace DiFfRG;

namespace
{
  /// u diffuses with a v-dependent coefficient, v is advected and sourced by u.
  class Model : public def::AbstractModel<Model, ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>>>,
                public def::Time,
                public def::NoNumFlux<Model>,
                public def::FlowBoundaries<Model>,
                public def::AD<Model>
  {
  public:
    static constexpr bool use_hessians = false;

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = 1. + 0.5 * std::sin(6. * x[0]);
      values[1] = 0.5 + 0.4 * std::cos(2. * x[0]);
    }

    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, 1, NT>, 2> &F, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      const auto &du = get<"fe_derivatives">(sol);
      F[0][0] = -0.2 * (1. + u[1] * u[1]) * du[0][0];
      F[1][0] = -0.05 * du[1][0] + 0.1 * u[0] * u[0];
    }

    template <typename NT, typename Solution>
    void source(std::array<NT, 2> &S, const Point<1> &, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      S[0] = 0.1 * u[0] * u[1];
      S[1] = -0.2 * u[0];
    }
  };

  using Discretization = Split::Discretization<Model, Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "u">,
                                               Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "v">>;
  using Assembler = Split::Assembler<Discretization>;

  ConfigTree make_config(const std::string &grid_v)
  {
    return json::value(
        {{"physical", {{"Lambda", 1.}}},
         {"discretization",
          {{"fe_order", 2},
           {"overintegration", 0},
           {"output_subdivisions", 1},
           {"grid", {{"x_grid", "0:0.025:1"}, {"refine", 0}}},
           {"grids", {{"v", {{"grid", {{"x_grid", grid_v}}}}}}}}},
         {"timestepping",
          {{"final_time", 0.1},
           {"output_dt", 0.1},
           {"implicit",
            {{"dt", 1e-3}, {"minimal_dt", 1e-8}, {"maximal_dt", 1e-2}, {"abs_tol", 1e-11}, {"rel_tol", 1e-9}}}}},
         {"output", {{"verbosity", 0}, {"vtk", false}, {"hdf5", false}}}});
  }

  /// u at the end of the flow, at the dofs of its grid, with v on @p grid_v.
  std::vector<double> u_after_flow(const std::string &grid_v)
  {
    const auto config = make_config(grid_v);
    Model model;
    RectangularMeshSerial<1> mesh_u(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))),
        mesh_v(Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "v")));
    Discretization discretization(mesh_u, mesh_v, config);
    Assembler assembler(discretization, model, config);
    const auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "split_flow", "split_flow");
    OutputSession<Assembler> data_out(path, config);
    NoAdaptivity<Vector<double>> adaptor;
    TimeStepperSUNDIALS_IDA<Assembler> time_stepper(config, assembler, data_out, adaptor);
    MultiMesh::FlowingVariables state(assembler);
    state.interpolate();
    time_stepper.run(state, 0., config.get_double("/timestepping/final_time"));

    std::vector<double> u;
    for (const auto global : assembler.dof_map(0).global)
      if (global != MultiMesh::DofMap::foreign) u.push_back(state.spatial_data()[global]);
    return u;
  }
} // namespace

TEST_CASE("A split flow converges to the single-grid flow as the coarse grid is refined", "[multimesh]")
{
  DiFfRG::Init();
  // On identical grids, the split system is the single-grid one.
  const auto reference = u_after_flow("0:0.025:1");
  const auto deviation = [&](const std::string &grid_v) {
    const auto u = u_after_flow(grid_v);
    REQUIRE(u.size() == reference.size());
    double worst = 0.;
    for (size_t i = 0; i < u.size(); ++i)
      worst = std::max(worst, std::abs(u[i] - reference[i]));
    return worst;
  };
  const double coarse = deviation("0:0.2:1"), finer = deviation("0:0.1:1");
  INFO("max |u - u_reference|: v on 5 cells " << coarse << ", on 10 cells " << finer);
  // u = O(1); the error of v on a grid h drops at least like h^3.
  REQUIRE(coarse < 5e-3);
  REQUIRE(finer < 0.125 * coarse);
}
