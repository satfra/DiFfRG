#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include "cg_test_model.hh"

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/data/data.hh>

#include <tbb/global_control.h>

#include <cmath>
#include <optional>

using namespace dealii;
using namespace DiFfRG;
using namespace cg_test;

namespace
{
  constexpr double weight = 1.3, weight_mass = 0.7;

  /// Everything a test needs: the assembler on a nontrivial state.
  template <uint dim, bool batched, bool hessians, bool extractors> struct Setup {
    using Model = ModelRich<dim, batched, hessians, extractors>;
    // Serial linear algebra (plain-assembly comparisons, serial sparsity pattern): a plain
    // RectangularMesh is partitioned in an MPI build, which would select PETSc types.
    using Discretization = CG::Discretization<Model, RectangularMeshSerial<dim>>;
    using VectorType = typename Discretization::VectorType;
    using SparseMatrixType = typename Discretization::SparseMatrixType;

    Setup(const int fe_order, const std::string &grid)
        : config(make_config(dim, fe_order, grid)), mesh(Config::ConfigurationMesh<dim>(config)),
          discretization(mesh, config), assembler(discretization, model, config), state(discretization)
    {
      state.interpolate(model);
      u = state.spatial_data();
      u_dot = u;
      for (uint i = 0; i < u_dot.size(); ++i)
        u_dot[i] = std::sin(1. + i);
    }

    VectorType residual(const VectorType &at)
    {
      VectorType r(at);
      r = 0;
      assembler.residual(r, at, weight, u_dot, weight_mass);
      return r;
    }

    /// d(residual)/du: the mass term enters through beta = weight_mass, u_dot is held fixed.
    SparseMatrixType &jacobian()
    {
      J.reinit(assembler.get_sparsity_pattern_jacobian());
      assembler.jacobian(J, u, weight, u_dot, 0., weight_mass);
      return J;
    }

    ConfigTree config;
    Model model;
    RectangularMeshSerial<dim> mesh;
    Discretization discretization;
    CG::Assembler<Discretization> assembler;
    FE::FlowingVariables<Discretization> state;
    VectorType u, u_dot;
    SparseMatrixType J;
  };

  /// The residual assembled the plain way, point by point and serially, as an independent reference.
  template <typename S> typename S::VectorType reference_residual(S &s)
  {
    constexpr uint dim = S::Discretization::dim;
    const auto &fe = s.discretization.get_fe();
    const QGauss<dim> quadrature(fe.degree + 1);
    const QGauss<dim - 1> quadrature_face(fe.degree + 1);
    const UpdateFlags flags = update_values | update_gradients | update_hessians | update_quadrature_points |
                              update_JxW_values | update_normal_vectors;
    FEValues<dim> fe_v(s.discretization.get_mapping(), fe, quadrature, flags);
    FEFaceValues<dim> fe_fv(s.discretization.get_mapping(), fe, quadrature_face, flags);

    typename S::VectorType r(s.u);
    r = 0;
    std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
    std::vector<Vector<double>> u(quadrature.size(), Vector<double>(2)), u_dot(u);
    std::vector<std::vector<Tensor<1, dim>>> du(quadrature.size(), std::vector<Tensor<1, dim>>(2));
    std::vector<std::vector<Tensor<2, dim>>> ddu(quadrature.size(), std::vector<Tensor<2, dim>>(2));
    const std::array<double, 0> no_extractors{};
    const auto at = [&](const uint q) { return batch_tie<true, true>(u[q], du[q], ddu[q], no_extractors, s.u); };

    for (const auto &cell : s.discretization.get_dof_handler().active_cell_iterators()) {
      cell->get_dof_indices(dofs);
      fe_v.reinit(cell);
      fe_v.get_function_values(s.u, u);
      fe_v.get_function_values(s.u_dot, u_dot);
      fe_v.get_function_gradients(s.u, du);
      fe_v.get_function_hessians(s.u, ddu);
      for (const auto q : fe_v.quadrature_point_indices()) {
        std::array<Tensor<1, dim>, 2> F{};
        std::array<double, 2> src{}, m{};
        s.model.flux(F, fe_v.quadrature_point(q), at(q));
        s.model.source(src, fe_v.quadrature_point(q), at(q));
        s.model.mass(m, fe_v.quadrature_point(q), u[q], u_dot[q]);
        for (uint i = 0; i < dofs.size(); ++i) {
          const uint c = fe.system_to_component_index(i).first;
          r[dofs[i]] +=
              fe_v.JxW(q) *
              (weight * (-fe_v.shape_grad_component(i, q, c) * F[c] + fe_v.shape_value_component(i, q, c) * src[c]) +
               weight_mass * fe_v.shape_value_component(i, q, c) * m[c]);
        }
      }
      for (const auto f : cell->face_indices()) {
        if (!cell->at_boundary(f)) continue;
        fe_fv.reinit(cell, f);
        fe_fv.get_function_values(s.u, u);
        fe_fv.get_function_gradients(s.u, du);
        fe_fv.get_function_hessians(s.u, ddu);
        for (const auto q : fe_fv.quadrature_point_indices()) {
          std::array<Tensor<1, dim>, 2> F{};
          s.model.boundary_numflux(F, fe_fv.normal_vector(q), fe_fv.quadrature_point(q), at(q));
          for (uint i = 0; i < dofs.size(); ++i) {
            const uint c = fe.system_to_component_index(i).first;
            r[dofs[i]] +=
                weight * fe_fv.JxW(q) * fe_fv.shape_value_component(i, q, c) * (F[c] * fe_fv.normal_vector(q));
          }
        }
      }
    }
    return r;
  }

} // namespace

TEST_CASE("CG residual matches a plain per-point assembly", "[discretization][cg]")
{
  DiFfRG::Init();
  const int fe_order = GENERATE(1, 2, 3);
  const auto check = [&](auto &s) {
    const auto r = s.residual(s.u);
    auto deviation = r;
    deviation -= reference_residual(s);
    REQUIRE(max_abs(r) > 0.);
    INFO("worst deviation " << max_abs(deviation) << ", scale " << max_abs(r));
    REQUIRE(max_abs(deviation) <= 1e-12 * max_abs(r));
  };
  SECTION("1D, hessians")
  {
    Setup<1, false, true, false> s(fe_order, "0:0.1:1");
    check(s);
  }
  SECTION("2D, hessians")
  {
    Setup<2, false, true, false> s(fe_order, "0:0.25:1");
    check(s);
  }
}

TEST_CASE("CG jacobian matches finite differences of the residual", "[discretization][cg]")
{
  DiFfRG::Init();
  const int fe_order = GENERATE(1, 2, 3);
  SECTION("1D, batched model, hessians, extractor")
  {
    Setup<1, true, true, true> s(fe_order, "0:0.1:1");
    require_jacobian_matches_finite_differences(s);
  }
  SECTION("1D, per-point model, no hessians")
  {
    Setup<1, false, false, false> s(fe_order, "0:0.1:1");
    require_jacobian_matches_finite_differences(s);
  }
  SECTION("2D, batched model, hessians")
  {
    Setup<2, true, true, false> s(fe_order, "0:0.25:1");
    require_jacobian_matches_finite_differences(s);
  }
}

TEST_CASE("A model's own evaluate_batch matches the per-point default", "[discretization][cg]")
{
  DiFfRG::Init();
  const auto check = [](auto &batched, auto &per_point) {
    const auto r_b = batched.residual(batched.u), r_p = per_point.residual(per_point.u);
    auto deviation = r_b;
    deviation -= r_p;
    REQUIRE(max_abs(deviation) <= 1e-12 * max_abs(r_p));
    const auto [worst, scale] = matrix_deviation(per_point.jacobian(), batched.jacobian());
    REQUIRE(worst <= 1e-12 * scale);
  };
  SECTION("1D with extractor")
  {
    Setup<1, true, true, true> b(2, "0:0.1:1");
    Setup<1, false, true, true> p(2, "0:0.1:1");
    check(b, p);
  }
  SECTION("2D")
  {
    Setup<2, true, true, false> b(2, "0:0.25:1");
    Setup<2, false, true, false> p(2, "0:0.25:1");
    check(b, p);
  }
}

// Thousands of cells, so that the cells of one color really are assembled on many threads at once. The
// result must not depend on the thread count at all; a coloring that lets two concurrently written
// cells share a row breaks that.
TEST_CASE("CG assembly does not depend on the thread count", "[discretization][cg]")
{
  DiFfRG::Init();
  Setup<1, true, false, false> s(2, "0:0.00025:1");
  const auto r_all = s.residual(s.u);
  typename decltype(s)::SparseMatrixType J_all(s.assembler.get_sparsity_pattern_jacobian());
  J_all.copy_from(s.jacobian());
  std::optional<tbb::global_control> serial;
  serial.emplace(tbb::global_control::max_allowed_parallelism, 1);
  const auto r_one = s.residual(s.u);
  const auto &J_one = s.jacobian();
  serial.reset();

  auto deviation = r_all;
  deviation -= r_one;
  REQUIRE(max_abs(r_all) > 0.);
  REQUIRE(max_abs(deviation) == 0.);
  const auto [worst, scale] = matrix_deviation(J_all, J_one);
  REQUIRE(scale > 0.);
  REQUIRE(worst == 0.);
}
