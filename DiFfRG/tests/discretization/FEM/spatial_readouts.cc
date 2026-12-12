#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/discretization/FEM/cg.hh>
#include <DiFfRG/discretization/FEM/dg.hh>
#include <DiFfRG/discretization/FEM/ldg.hh>
#include <DiFfRG/discretization/FV/assembler/KurganovTadmor.hh>
#include <DiFfRG/discretization/FV/discretization.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/discretization/discretization.hh>
#include <DiFfRG/model/model.hh>

#include <limits>
#include <spdlog/sinks/stdout_color_sinks.h>

namespace
{
  using namespace dealii;
  using namespace DiFfRG;

  template <typename Derived, typename Components_>
  class SpatialReadoutProbeBase : public def::AbstractModel<Derived, Components_>, public def::Time
  {
  public:
    using Components = Components_;

    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = 2. * (x[0] - 0.2) + field_offset;
    }

    template <typename Vector> std::array<double, 1> EoM(const Point<1> &, const Vector &values) const
    {
      return {{values[0] - 0.6}};
    }

    template <typename NT, typename Solution>
    void extract(std::array<NT, 1> &extractors, const Point<1> &x, const Solution &sol) const
    {
      static_assert(Solution::size == 4 + Components::count_fe_subsystems());
      extractor_point = x[0];
      extractors[0] = get<"fe_functions">(sol)[0] + get<"fe_derivatives">(sol)[0][0];
    }

    template <typename DataOut, typename Solution>
    void capture_readout(const uint index, DataOut &, const Point<1> &x, const Solution &sol) const
    {
      static_assert(Solution::size == 4 + Components::count_fe_subsystems());
      readout_point[index] = x[0];
      extractor_point_at_readout[index] = extractor_point;
      field_value[index] = get<"fe_functions">(sol)[0];
      field_derivative[index] = get<"fe_derivatives">(sol)[0][0];
      readout_extractor[index] = get<"extractors">(sol)[0];
    }

    template <typename Helper, typename DataOut> void readouts_multiple(Helper &helper, DataOut &) const
    {
      helper(
          "left", [](const auto &, const auto &values) { return std::array<double, 1>{{values[0] - 0.2}}; },
          [&](auto &output, const auto &x, const auto &sol) { capture_readout(0, output, x, sol); });
      helper(
          "right", [](const auto &, const auto &values) { return std::array<double, 1>{{values[0] - 0.6}}; },
          [&](auto &output, const auto &x, const auto &sol) { capture_readout(1, output, x, sol); });
    }

    double field_offset = 0.;
    static constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    mutable std::array<double, 2> readout_point{{nan, nan}};
    mutable std::array<double, 2> extractor_point_at_readout{{nan, nan}};
    mutable double extractor_point = std::numeric_limits<double>::quiet_NaN();
    mutable std::array<double, 2> field_value{{nan, nan}};
    mutable std::array<double, 2> field_derivative{{nan, nan}};
    mutable std::array<double, 2> readout_extractor{{nan, nan}};
  };

  using ProbeComponents =
      ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">>, VariableDescriptor<>, ExtractorDescriptor<Scalar<"e">>>;

  class SpatialReadoutProbe : public SpatialReadoutProbeBase<SpatialReadoutProbe, ProbeComponents>,
                              public def::LLFFlux<SpatialReadoutProbe>,
                              public def::FlowBoundaries<SpatialReadoutProbe>,
                              public def::FVDefaultBoundaries<SpatialReadoutProbe>,
                              public def::AD<SpatialReadoutProbe>
  {
  };

  using LDGProbeComponents = ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">>, VariableDescriptor<>,
                                                 ExtractorDescriptor<Scalar<"e">>, FEFunctionDescriptor<Scalar<"du">>>;

  class SpatialReadoutLDGProbe : public SpatialReadoutProbeBase<SpatialReadoutLDGProbe, LDGProbeComponents>,
                                 public def::NoNumFlux<SpatialReadoutLDGProbe>,
                                 public def::FlowBoundaries<SpatialReadoutLDGProbe>,
                                 public def::AD<SpatialReadoutLDGProbe>
  {
  public:
    template <uint dependent, int dim, typename NT, typename Solutions_s, typename Solutions_n>
    void ldg_numflux(std::array<Tensor<1, dim, NT>, 1> &, const Tensor<1, dim> &, const Point<dim> &,
                     const Solutions_s &, const Solutions_n &) const
    {
    }
  };

  ConfigTree make_json(const int fe_order)
  {
    return json::value({{"physical", {}},
                        {"discretization",
                         {{"fe_order", fe_order},
                          {"threads", 1},
                          {"overintegration", 0},
                          {"output_subdivisions", 1},
                          {"EoM_abs_tol", 1e-12},
                          {"EoM_max_iter", 100},
                          {"EoM_patch_order", 0},
                          {"EoM_patch_radius", 7.},
                          {"grid", {{"x_grid", "0:0.1:1"}, {"y_grid", "0:1:1"}, {"z_grid", "0:1:1"}, {"refine", 0}}}}},
                        {"output", {{"verbosity", 0}, {"vtk", false}, {"hdf5", false}}}});
  }

  template <typename Discretization, typename Assembler, typename Model>
  void check_spatial_readout(Model &model, const int fe_order, const bool origin_centered)
  {
    auto json = make_json(fe_order);
    if (origin_centered) model.field_offset = 1.2;
    RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(json),
                                  RectangularMeshOptions{.origin_cell_centered = origin_centered}};
    Discretization discretization(mesh, json);
    Assembler assembler(discretization, model, json);
    FE::FlowingVariables state(discretization);
    state.interpolate(model);

    auto output_path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "spatial_readout", "output");
    OutputSession<Discretization> output(output_path, json);
    output.write_frame(0., [&](auto &frame) {
      assembler.attach_data_output(frame, state.spatial_data(), typename Discretization::VectorType());
    });

    const std::array<double, 2> expected_point =
        origin_centered ? std::array<double, 2>{0., 0.} : std::array<double, 2>{.3, .5};
    const std::array<double, 2> expected_gradient =
        origin_centered ? std::array<double, 2>{.8, .8} : std::array<double, 2>{.2, .6};
    for (uint i = 0; i < 2; ++i) {
      CHECK(model.readout_point[i] == Catch::Approx(expected_point[i]).margin(1e-9));
      CHECK(model.extractor_point_at_readout[i] == Catch::Approx(model.readout_point[i]).margin(1e-12));
      CHECK(model.field_value[i] == Catch::Approx(expected_gradient[i]).margin(1e-9));
      if (!origin_centered) CHECK(model.field_derivative[i] == Catch::Approx(2.).margin(1e-8));
      CHECK(model.readout_extractor[i] == Catch::Approx(expected_gradient[i] + model.field_derivative[i]).margin(1e-8));
    }
  }
} // namespace

TEST_CASE("Spatial assemblers expose FE values and derivatives to readouts and "
          "extractors",
          "[discretization][readout]")
{
  try {
    spdlog::stdout_color_mt("log");
  } catch (const spdlog::spdlog_ex &) {
  }

  const bool origin_centered = GENERATE(false, true);

  SECTION("CG")
  {
    SpatialReadoutProbe model;
    using Discretization = CG::Discretization<SpatialReadoutProbe, RectangularMeshSerial<1>>;
    check_spatial_readout<Discretization, CG::Assembler<Discretization>>(model, 2, origin_centered);
  }
  SECTION("DG")
  {
    SpatialReadoutProbe model;
    using Discretization = DG::Discretization<SpatialReadoutProbe, RectangularMeshSerial<1>>;
    check_spatial_readout<Discretization, DG::Assembler<Discretization>>(model, 1, origin_centered);
  }
  SECTION("LDG")
  {
    SpatialReadoutLDGProbe model;
    using Discretization = LDG::Discretization<SpatialReadoutLDGProbe, RectangularMeshSerial<1>>;
    check_spatial_readout<Discretization, LDG::Assembler<Discretization>>(model, 1, origin_centered);
  }
  SECTION("KT-FV")
  {
    SpatialReadoutProbe model;
    using Discretization = FV::Discretization<SpatialReadoutProbe, RectangularMeshSerial<1>>;
    using Assembler = FV::KurganovTadmor::Assembler<Discretization>;
    check_spatial_readout<Discretization, Assembler>(model, 0, origin_centered);
  }
}

namespace
{
  template <typename Base> class EoMProbeAssembler : public Base
  {
  public:
    using Base::Base;
    template <typename Vector> auto locate(const Vector &solution) const
    {
      auto cell = this->get_discretization().get_dof_handler().begin_active();
      return this->locate_EoM(
          cell, solution, [](const auto &, const auto &u) { return std::array<double, 1>{u[0] - .6}; },
          [](const auto &p, const auto &) { return p; });
    }
  };
} // namespace

TEST_CASE("Assemblers select cell-average refinement only for FV data", "[discretization][EoM][FV][DG0]")
{
  try {
    spdlog::stdout_color_mt("log");
  } catch (const spdlog::spdlog_ex &) {
  }
  SpatialReadoutProbe model;
  auto config = make_json(0);
  config.set_uint("/discretization/EoM_patch_order", 3);
  RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config)};
  const auto check = [&]<typename Discretization, typename Assembler>() {
    Discretization discretization(mesh, config);
    EoMProbeAssembler<Assembler> assembler(discretization, model, config);
    FE::FlowingVariables state(discretization);
    state.interpolate(model);
    return assembler.locate(state.spatial_data());
  };
  using DGSpace = DG::Discretization<SpatialReadoutProbe, RectangularMeshSerial<1>>;
  const auto dg = check.template operator()<DGSpace, DG::Assembler<DGSpace>>();
  CHECK_FALSE(dg.local_fit);
  CHECK(dg.point[0] == Catch::Approx(.5).margin(1e-10));
  using FVSpace = FV::Discretization<SpatialReadoutProbe, RectangularMeshSerial<1>>;
  const auto fv = check.template operator()<FVSpace, FV::KurganovTadmor::Assembler<FVSpace>>();
  REQUIRE(fv.local_fit != nullptr);
  CHECK(fv.point[0] == Catch::Approx(.5).margin(1e-10));
  CHECK((*fv.hessian)[0][0] == Catch::Approx(2.).margin(1e-10));
}

namespace
{
  class PolynomialReadoutProbe : public SpatialReadoutProbeBase<PolynomialReadoutProbe, ProbeComponents>,
                                 public def::LLFFlux<PolynomialReadoutProbe>,
                                 public def::FlowBoundaries<PolynomialReadoutProbe>,
                                 public def::FVDefaultBoundaries<PolynomialReadoutProbe>,
                                 public def::AD<PolynomialReadoutProbe>
  {
  public:
    double postprocess_shift = 0.;
    mutable std::array<double, 2> field_second_derivative{};

    double value(const double x) const
    {
      const double s = x - .2;
      return 2. * s + 3. * s * s + .5 * s * s * s + field_offset;
    }

    template <int dim, typename Vector> Point<dim> EoM_postprocess(Point<dim> point, const Vector &) const
    {
      point[0] += postprocess_shift;
      return point;
    }

    template <typename Helper, typename DataOut> void readouts_multiple(Helper &helper, DataOut &) const
    {
      for (uint i = 0; i < 2; ++i)
        helper(
            i == 0 ? "left" : "right",
            [i](const auto &, const auto &u) { return std::array<double, 1>{u[0] - (i == 0 ? .2 : .6)}; },
            [&, i](auto &output, const auto &point, const auto &sol) {
              capture_readout(i, output, point, sol);
              field_second_derivative[i] = get<"fe_hessians">(sol)[0][0][0];
            });
    }
  };
} // namespace

TEST_CASE("FV readouts use the accepted one-sided polynomial at the output point",
          "[discretization][readout][FV][patch]")
{
  if (!spdlog::get("log")) spdlog::stdout_color_mt("log");
  PolynomialReadoutProbe model;
  auto config = make_json(0);
  config.set_string("/discretization/grid/x_grid", "0:0.05:1");
  config.set_uint("/discretization/EoM_patch_order", 3);
  bool expect_fit = true;
  bool origin_centered = false;
  SECTION("Successful upper-side cubic fit") {}
  SECTION("Successful quadratic fit") { config.set_uint("/discretization/EoM_patch_order", 2); }
  SECTION("Evaluate after model postprocessing") { model.postprocess_shift = .017; }
  SECTION("Constrained root at the origin")
  {
    model.field_offset = 1.2;
    origin_centered = true;
  }
  SECTION("Disabled fit uses the continuous search field")
  {
    config.set_uint("/discretization/EoM_patch_order", 0);
    expect_fit = false;
  }
  SECTION("Empty patch uses the continuous search field")
  {
    config.set_double("/discretization/EoM_patch_radius", .01);
    expect_fit = false;
  }

  RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config),
                                RectangularMeshOptions{.origin_cell_centered = origin_centered}};
  using Space = FV::Discretization<PolynomialReadoutProbe, RectangularMeshSerial<1>>;
  using Base = FV::KurganovTadmor::Assembler<Space>;
  Space discretization(mesh, config);
  EoMProbeAssembler<Base> assembler(discretization, model, config);
  FE::FlowingVariables state(discretization);
  state.interpolate(model);
  // The fit consumes true cell averages, including the cell straddling the
  // origin.
  const auto &dofs = discretization.get_dof_handler();
  const auto &mapping = discretization.get_mapping();
  const QGauss<1> quadrature(4);
  std::vector<types::global_dof_index> indices(1);
  for (const auto &cell : dofs.active_cell_iterators()) {
    cell->get_dof_indices(indices);
    double average = 0.;
    for (uint q = 0; q < quadrature.size(); ++q)
      average += quadrature.weight(q) * model.value(mapping.transform_unit_to_real_cell(cell, quadrature.point(q))[0]);
    state.spatial_data()[indices[0]] = average;
  }
  const auto result = assembler.locate(state.spatial_data());
  REQUIRE(bool(result.local_fit) == expect_fit);
  // A non-null hessian also exists when the polynomial fit is disabled or
  // rejected.
  REQUIRE(result.hessian.has_value());
  auto output_path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "patch_readout", "output");
  OutputSession<Space> output(output_path, config);
  output.write_frame(
      0., [&](auto &frame) { assembler.attach_data_output(frame, state.spatial_data(), Space::VectorType()); });
  for (uint i = 0; i < 2; ++i) {
    const double x = model.readout_point[i], s = x - .2;
    CAPTURE(i, x, expect_fit);
    CHECK(model.readout_extractor[i] == Catch::Approx(model.field_value[i] + model.field_derivative[i]).margin(1e-10));
    if (expect_fit && result.local_fit->requested_order == 3) {
      CHECK(model.field_value[i] == Catch::Approx(model.value(x)).margin(1e-10));
      CHECK(model.field_derivative[i] == Catch::Approx(2. + 6. * s + 1.5 * s * s).margin(1e-10));
      CHECK(model.field_second_derivative[i] == Catch::Approx(6. + 3. * s).margin(1e-10));
      if (origin_centered) CHECK(x == Catch::Approx(0.).margin(1e-10));
      if (!origin_centered && model.postprocess_shift == 0.)
        CHECK(model.field_value[i] == Catch::Approx(i == 0 ? .2 : .6).margin(1e-10));
      if (i == 1) CHECK(x == Catch::Approx(result.point[0] + model.postprocess_shift).margin(1e-10));
    } else if (!expect_fit) {
      const Point<1> point(x);
      const auto search = assembler.reconstruct_eom_state(state.spatial_data());
      const auto cell = GridTools::find_active_cell_around_point(mapping, *search.dof_handler, point).first;
      std::vector<types::global_dof_index> indices(2);
      cell->get_dof_indices(indices);
      const double left = cell->vertex(0)[0], right = cell->vertex(1)[0];
      const double slope = (search.values[indices[1]] - search.values[indices[0]]) / (right - left);
      const double value = search.values[indices[0]] + slope * (x - left);
      CHECK(model.field_value[i] == Catch::Approx(value).margin(1e-12));
      CHECK(model.field_derivative[i] == Catch::Approx(slope).margin(1e-12));
      CHECK(model.field_second_derivative[i] == Catch::Approx(0.).margin(1e-12));
      if (!origin_centered && model.postprocess_shift == 0.)
        CHECK(model.field_value[i] == Catch::Approx(i == 0 ? .2 : .6).margin(1e-10));
    }
  }
}

namespace
{
  class ChargedEoMProbe : public def::AbstractModel<ChargedEoMProbe, ProbeComponents>,
                          public def::Time,
                          public def::LLFFlux<ChargedEoMProbe>,
                          public def::FlowBoundaries<ChargedEoMProbe>,
                          public def::FVDefaultBoundaries<ChargedEoMProbe>,
                          public def::AD<ChargedEoMProbe>
  {
  public:
    static constexpr double mu = .31, mass2 = .2, lambda = 50., k2 = 1e-4;
    mutable double point = 0., residual = 0., readout_gap = 0., readout_extractor = 0.;

    double value(double x) const { return mass2 * x + lambda * x * x * x; }
    template <typename Vector> void initial_condition(const Point<1> &x, Vector &values) const
    {
      values[0] = value(x[0]);
    }
    template <typename Vector> std::array<double, 1> EoM(const Point<1> &x, const Vector &values) const
    {
      return {{values[0] - 4. * mu * mu * x[0]}};
    }
    template <typename NT, typename Solution>
    void extract(std::array<NT, 1> &values, const Point<1> &x, const Solution &sol) const
    {
      const auto &u = get<"fe_functions">(sol);
      point = x[0];
      residual = double(u[0]) - 4. * mu * mu * point;
      values[0] = k2 + u[0] / point - 4. * mu * mu;
    }
    template <int d, typename DataOut, typename Solution>
    void readouts(DataOut &, const Point<d> &x, const Solution &sol) const
    {
      readout_gap = k2 + double(get<"fe_functions">(sol)[0]) / x[0] - 4. * mu * mu;
      readout_extractor = get<"extractors">(sol)[0];
    }
  };
} // namespace

TEST_CASE("FV EoM extraction preserves the charged gap identity on the search field",
          "[discretization][EoM][FV][extractor][consistency]")
{
  if (!spdlog::get("log")) spdlog::stdout_color_mt("log");
  auto config = make_json(0);
  config.set_string("/discretization/grid/x_grid", "0.025:0.005:0.15");
  const unsigned int order = GENERATE(0u, 2u, 3u);
  config.set_uint("/discretization/EoM_patch_order", order);
  ChargedEoMProbe model;
  RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config)};
  using Space = FV::Discretization<ChargedEoMProbe, RectangularMeshSerial<1>>;
  using Assembler = FV::KurganovTadmor::Assembler<Space>;
  Space discretization(mesh, config);
  Assembler assembler(discretization, model, config);
  FE::FlowingVariables state(discretization);
  state.interpolate(model);
  const QGauss<1> quadrature(4);
  std::vector<types::global_dof_index> indices(1);
  for (const auto &cell : discretization.get_dof_handler().active_cell_iterators()) {
    cell->get_dof_indices(indices);
    double average = 0.;
    for (unsigned int q = 0; q < quadrature.size(); ++q)
      average += quadrature.weight(q) *
                 model.value(discretization.get_mapping().transform_unit_to_real_cell(cell, quadrature.point(q))[0]);
    state.spatial_data()[indices[0]] = average;
  }
  std::array<double, 1> extracted{};
  assembler.extract(extracted, state.spatial_data(), Space::VectorType(), true, true, true);
  CAPTURE(order, model.point, model.residual, extracted[0]);
  CHECK(model.point == Catch::Approx(std::sqrt((4. * model.mu * model.mu - model.mass2) / model.lambda))
                           .margin(order == 3 ? 1e-10 : .005));
  CHECK(std::abs(model.residual) < 1e-11);
  CHECK(extracted[0] == Catch::Approx(model.k2).margin(1e-11));
  CHECK(extracted[0] > 0.);

  SECTION("Readout and evolution use the same charged gap")
  {
    auto output_path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "charged_eom", "output");
    OutputSession<Space> output(output_path, config);
    output.write_frame(
        0., [&](auto &frame) { assembler.attach_data_output(frame, state.spatial_data(), Space::VectorType()); });
    CHECK(model.readout_gap == Catch::Approx(model.k2).margin(1e-11));
    CHECK(model.readout_extractor == Catch::Approx(model.readout_gap).margin(1e-12));
  }
  SECTION("A cached position is evaluated on the current state")
  {
    const double cached_point = model.point;
    const auto search = assembler.reconstruct_eom_state(state.spatial_data());
    const auto cell = GridTools::find_active_cell_around_point(discretization.get_mapping(), *search.dof_handler,
                                                               Point<1>(cached_point))
                          .first;
    std::vector<types::global_dof_index> indices(2);
    cell->get_dof_indices(indices);
    const double slope =
        (search.values[indices[1]] - search.values[indices[0]]) / (cell->vertex(1)[0] - cell->vertex(0)[0]);
    const double value = search.values[indices[0]] + slope * (cached_point - cell->vertex(0)[0]);
    const double old_continuous_gap = model.k2 + value / cached_point - 4. * model.mu * model.mu;
    state.spatial_data().add(.001);
    assembler.extract(extracted, state.spatial_data(), Space::VectorType(), false, false, false);
    CHECK(model.point == Catch::Approx(cached_point).margin(1e-12));
    // No new search: the old point has a nonzero EoM residual on the new field.
    CHECK(extracted[0] == Catch::Approx(old_continuous_gap + .001 / cached_point).margin(1e-9));
  }
}

namespace
{
  class FixedExtractorChargedProbe : public ChargedEoMProbe
  {
  public:
    template <int d, typename NT> Point<d> extractor_point(const Point<d> &, const SolutionSample<d, NT> &) const
    {
      return Point<d>(.091);
    }
  };
} // namespace

TEST_CASE("FV explicit extractor points retain their native point reconstruction",
          "[discretization][EoM][FV][extractor-point][consistency]")
{
  if (!spdlog::get("log")) spdlog::stdout_color_mt("log");
  auto config = make_json(0);
  config.set_string("/discretization/grid/x_grid", "0.025:0.005:0.15");
  FixedExtractorChargedProbe model;
  RectangularMeshSerial<1> mesh{Config::ConfigurationMesh<1>(config)};
  using Space = FV::Discretization<FixedExtractorChargedProbe, RectangularMeshSerial<1>>;
  Space discretization(mesh, config);
  FV::KurganovTadmor::Assembler<Space> assembler(discretization, model, config);
  FE::FlowingVariables state(discretization);
  state.interpolate(model);
  const Point<1> x(.091);
  const auto cell = GridTools::find_active_cell_around_point(discretization.get_dof_handler(), x);
  const auto native = assembler.evaluate_at(x, cell, state.spatial_data());
  const double expected = model.k2 + native.values[0] / x[0] - 4. * model.mu * model.mu;
  std::array<double, 1> extracted{};
  assembler.extract(extracted, state.spatial_data(), Space::VectorType(), true, true, true);
  CHECK(model.point == Catch::Approx(x[0]).margin(1e-12));
  CHECK(extracted[0] == Catch::Approx(expected).margin(1e-12));
  auto output_path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "fixed_extractor", "output");
  OutputSession<Space> output(output_path, config);
  output.write_frame(
      0., [&](auto &frame) { assembler.attach_data_output(frame, state.spatial_data(), Space::VectorType()); });
  CHECK(model.readout_gap == Catch::Approx(model.k2).margin(1e-11));
  CHECK(model.readout_extractor == Catch::Approx(expected).margin(1e-12));
}
