#define CATCH_CONFIG_MAIN
#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/FV/assembler/KurganovTadmor.hh>
#include <DiFfRG/discretization/FV/discretization.hh>
#include <DiFfRG/discretization/mesh/rectangular_mesh.hh>
#include <DiFfRG/model/model.hh>
#include <catch2/catch_all.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace
{
  using namespace DiFfRG;
  using namespace dealii;
  using Components = ComponentDescriptor<FEFunctionDescriptor<Scalar<"ux">, Scalar<"uy">>>;
  class BoundaryModel : public def::AbstractModel<BoundaryModel, Components>,
                        public def::Time,
                        public def::AD<BoundaryModel>,
                        public def::OriginOddLinearExtrapolationBoundaries<BoundaryModel>
  {
  public:
    double ghost_shift = 0., ghost_scale = 1.;
    template <int dim, typename NT, size_t n>
    bool apply_boundary_stencil(def::BoundaryStencilValues<dim, NT, n> &u, def::BoundaryStencilPoints<dim> &x,
                                const Point<dim> &face) const
    {
      def::OriginOddLinearExtrapolationBoundaries<BoundaryModel>::apply_boundary_stencil(u, x, face);
      using namespace def::BoundaryStencilIndex;
      const bool lower = (face - x[physical_cell])[0] + (face - x[physical_cell])[1] < 0.;
      const auto inner = lower ? lower_inner : upper_inner;
      const auto outer = lower ? lower_outer : upper_outer;
      for (auto i : {inner, outer}) {
        x[i] = x[physical_cell] + ghost_scale * (x[i] - x[physical_cell]);
        const unsigned int axis =
            std::abs(face[0] - x[physical_cell][0]) > std::abs(face[1] - x[physical_cell][1]) ? 0 : 1;
        u[i][axis] += ghost_shift;
      }
      return true;
    }
  };

  struct Setup {
    using Discretization = FV::Discretization<BoundaryModel, RectangularMeshSerial<2>, double>;
    using BaseAssembler = FV::KurganovTadmor::Assembler<Discretization, BoundaryModel>;
    struct Assembler : BaseAssembler {
      using BaseAssembler::BaseAssembler;
      using BaseAssembler::locate_EoM;
    };
    ConfigTree config;
    BoundaryModel model;
    RectangularMeshSerial<2> mesh;
    Discretization discretization;
    Assembler assembler;
    typename Discretization::VectorType solution;

    static ConfigTree make_config()
    {
      DiFfRG::Init();
      if (!spdlog::get("log")) spdlog::stdout_color_mt("log");
      return json::value(
          {{"physical", {{"Lambda", 1.}}},
           {"discretization",
            {{"fe_order", 0},
             {"overintegration", 0},
             {"EoM_abs_tol", 1e-12},
             {"EoM_max_iter", 200},
             {"grid",
              {{"x_grid", "-0.05:0.1:0.85"}, {"y_grid", "-0.05:0.1:0.85"}, {"z_grid", "0:1:1"}, {"refine", 0}}}}},
           {"output", {{"verbosity", 0}}}});
    }
    explicit Setup(ConfigTree configuration = make_config())
        : config(std::move(configuration)), mesh(Config::ConfigurationMesh<2>(config)), discretization(mesh, config),
          assembler(discretization, model, config)
    {
      solution.reinit(discretization.get_dof_handler().n_dofs());
    }
    template <typename Field> void fill(const Field &field)
    {
      const auto &dofs = discretization.get_dof_handler();
      const auto &fe = dofs.get_fe();
      std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators()) {
        cell->get_dof_indices(indices);
        const auto values = field(cell->center());
        for (unsigned int i = 0; i < indices.size(); ++i)
          solution[indices[i]] = values[fe.system_to_component_index(i).first];
      }
    }
    template <typename State> auto value(const State &state, const Point<2> &point) const
    {
      const auto &mapping = discretization.get_mapping();
      const auto cell = GridTools::find_active_cell_around_point(mapping, *state.dof_handler, point).first;
      return DiFfRG::internal::LocalSolution<2, Vector<double>>(state.values, *state.dof_handler, mapping, cell)(point);
    }
  };
} // namespace

TEST_CASE("FV EoM ghost stencils remove transverse slope from a separable curved field", "[EoM][FV][boundary]")
{
  Setup setup;
  // Exact cell averages of a separable convex cubic gradient. The tiny transverse curvature makes
  // the old boundary-fit error large enough to reject an otherwise stable interior root.
  setup.fill(
      [](const auto &p) { return std::array<double, 2>{p[0] + p[0] * p[0] * p[0] + .0025 * p[0], 1e-4 * p[1]}; });
  const auto state = setup.assembler.reconstruct_eom_state(setup.solution);
  REQUIRE(state.full_rank);
  const auto a = setup.value(state, Point<2>(.31, -.025));
  const auto b = setup.value(state, Point<2>(.31, .025));
  CHECK(a[0] == Catch::Approx(b[0]).margin(1e-13));
  CHECK((b[1] - a[1]) / .05 == Catch::Approx(1e-4).margin(1e-13));
  auto cell = setup.discretization.get_dof_handler().begin_active();
  const auto eom = [](const auto &, const auto &u) { return std::array<double, 2>{u[0] - .33, u[1] - 2e-6}; };
  const auto result =
      setup.assembler.locate_EoM(cell, setup.solution, eom, [](const auto &p, const auto &) { return p; });
  CHECK(result.search_point[0] > .2);
  CHECK(result.search_point[0] < .4);
  CHECK(result.search_point[1] == Catch::Approx(.02).margin(1e-9));
  REQUIRE(result.hessian.has_value());
  CHECK((*result.hessian)[0][1] == Catch::Approx(0.).margin(1e-12));
  CHECK((*result.hessian)[1][1] == Catch::Approx(1e-4).margin(1e-12));
}

TEST_CASE("FV EoM vertex averages preserve model parity at edges and corners", "[EoM][FV][boundary]")
{
  Setup setup;
  // Gradient of x^2/2+y^2+3x^2y^2/2, including exact rectangular cell-average corrections.
  setup.fill([](const auto &p) {
    return std::array<double, 2>{p[0] * (1. + 3. * (p[1] * p[1] + .01 / 12.)),
                                 p[1] * (2. + 3. * (p[0] * p[0] + .01 / 12.))};
  });
  const auto state = setup.assembler.reconstruct_eom_state(setup.solution);
  for (const auto &p : {Point<2>(.31, .025), Point<2>(.025, .31), Point<2>(.025, .025)}) {
    CAPTURE(p);
    const auto positive = setup.value(state, p);
    for (unsigned int axis = 0; axis < 2; ++axis) {
      if (p[axis] > .05) continue;
      auto reflected = p;
      reflected[axis] = -p[axis];
      const auto negative = setup.value(state, reflected);
      for (unsigned int c = 0; c < 2; ++c)
        CHECK(negative[c] == Catch::Approx((c == axis ? -1. : 1.) * positive[c]).margin(1e-12));
    }
  }
  for (const auto &p : {Point<2>(.31, 0.), Point<2>(0., .31), Point<2>(0., 0.)}) {
    const auto value = setup.value(state, p);
    for (unsigned int axis = 0; axis < 2; ++axis)
      if (p[axis] == 0.) CHECK(value[axis] == Catch::Approx(0.).margin(1e-12));
  }
}

TEST_CASE("FV EoM cache refreshes solution model values and ghost geometry", "[EoM][FV][boundary][cache]")
{
  Setup setup;
  setup.fill([](const auto &p) { return std::array<double, 2>{p[0], 2 * p[1]}; });
  const auto first = setup.assembler.reconstruct_eom_state(setup.solution);
  setup.solution *= 3.;
  const auto second = setup.assembler.reconstruct_eom_state(setup.solution);
  CHECK(first.dof_handler == second.dof_handler);
  for (unsigned int i = 0; i < first.values.size(); ++i)
    CHECK(second.values[i] == Catch::Approx(3. * first.values[i]).margin(1e-12));
  // Model-owned ghost coordinates can change while the source mesh stays fixed.
  setup.model.ghost_scale = 2.;
  const auto moved = setup.assembler.reconstruct_eom_state(setup.solution);
  const auto before = setup.value(second, Point<2>(.31, .025));
  const auto after = setup.value(moved, Point<2>(.31, .025));
  CHECK(std::abs(before[1] - after[1]) > .001);
  setup.model.ghost_scale = 1.;
  setup.fill([](const auto &) { return std::array<double, 2>{0., 0.}; });
  setup.model.ghost_shift = .1;
  const auto changed = setup.assembler.reconstruct_eom_state(setup.solution);
  CHECK(changed.values.linfty_norm() > .01);
  const auto interior = setup.value(changed, Point<2>(.35, .35));
  CHECK(interior[0] == Catch::Approx(0.).margin(1e-12));
  CHECK(interior[1] == Catch::Approx(0.).margin(1e-12));
}

TEST_CASE("FV model boundary readout retains vacuum accuracy under mesh coarsening", "[EoM][FV][boundary][accuracy]")
{
  const double h = GENERATE(.005, .01, .02, .04, .05, .1);
  const unsigned int mode = GENERATE(0u, 1u, 2u);
  CAPTURE(h, mode);
  auto configuration = Setup::make_config();
  const auto grid = std::to_string(-h / 2.) + ":" + std::to_string(h) + ":" + std::to_string(.2 + h / 2.);
  configuration.set_string("/discretization/grid/x_grid", grid);
  configuration.set_string("/discretization/grid/y_grid", grid);
  Setup setup(std::move(configuration));
  // Same vacuum field and tolerances as the existing direct FV coarsening test, now using
  // the production model-boundary reconstruction rather than the standalone DG0 fallback.
  setup.fill([h](const auto &p) {
    return std::array<double, 2>{.7 * p[0], .94 * p[1] + .1 * p[1] * (p[1] * p[1] + h * h / 4.)};
  });
  const auto state = setup.assembler.reconstruct_eom_state(setup.solution);
  auto config = Config::EoMConfig(1e-12, 200);
  config.patch_order = mode == 0 ? 0 : 3;
  if (mode == 2) {
    config.patch_parity = {{-1, 1}, {1, -1}};
    config.patch_direction = {1., 0.};
    config.patch_skip_layers = 0;
  }
  auto cell = setup.discretization.get_dof_handler().begin_active();
  const DiFfRG::internal::EoMSearchBox<2> bounds{Point<2>(0., 0.), Point<2>(.2, .2)};
  const auto result = get_EoM_result<2>(
      cell, setup.solution, setup.discretization.get_dof_handler(), setup.discretization.get_mapping(),
      [](const auto &, const auto &u) { return std::array<double, 2>{u[0] - .00175, u[1]}; },
      [](const auto &p, const auto &) { return p; }, config, std::optional<Point<2>>{}, nullptr, &bounds,
      EoMDataKind::finite_volume, &state);
  REQUIRE(result.candidates.size() == 1);
  CHECK(result.reconstruction_full_rank);
  CHECK(result.candidates[0].residual < 1e-10);
  CHECK(result.point.distance(Point<2>(.00175 / .7, 0.)) < .01 * h);
  REQUIRE(result.hessian.has_value());
  CHECK(std::abs((*result.hessian)[1][1] - .94) < .01 * .94);
  if (mode == 2) {
    REQUIRE(result.local_fit != nullptr);
    CHECK(result.point.distance(Point<2>(.00175 / .7, 0.)) < 1e-10);
    Tensor<2, 2> exact;
    exact[0][0] = .7;
    exact[1][1] = .94;
    CHECK((*result.hessian - exact).norm() < 1e-10);
    for (const auto order : result.local_fit->orders)
      CHECK(order == 3);
  }
}
