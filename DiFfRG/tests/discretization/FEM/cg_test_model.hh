#pragma once

// Shared by cg_consistency.cc and the multi-mesh tests: a nonlinear two-component model, its parameters, and
// comparisons of residuals and jacobians.

#include <DiFfRG/common/configuration_helper.hh>
#include <DiFfRG/discretization/FEM/cg.hh>
#include <DiFfRG/model/model.hh>

#include <catch2/catch_all.hpp>

#include <cmath>

namespace cg_test
{
  using namespace dealii;
  using namespace DiFfRG;

  template <bool extractors>
  using RichComponents = std::conditional_t<extractors,
                                            ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>,
                                                                VariableDescriptor<>, ExtractorDescriptor<Scalar<"e">>>,
                                            ComponentDescriptor<FEFunctionDescriptor<Scalar<"u">, Scalar<"v">>>>;

  /**
   * Two components; flux and source depend nonlinearly on values, derivatives, (optionally) hessians,
   * the position and (optionally) an extractor. With `batched`, the model evaluates them itself in
   * evaluate_batch from the batch columns; otherwise it uses the default, which calls flux/source.
   */
  template <uint dim, bool batched, bool hessians, bool extractors>
  class ModelRich
      : public def::AbstractModel<ModelRich<dim, batched, hessians, extractors>, RichComponents<extractors>>,
        public def::Time,
        public def::NoNumFlux<ModelRich<dim, batched, hessians, extractors>>,
        public def::FlowBoundaries<ModelRich<dim, batched, hessians, extractors>>,
        public def::AD<ModelRich<dim, batched, hessians, extractors>>
  {
  public:
    static constexpr bool use_hessians = hessians;

    template <typename Vector> void initial_condition(const Point<dim> &x, Vector &values) const
    {
      double y = dim > 1 ? x[dim - 1] : 0.;
      values[0] = 1. + 0.3 * std::sin(2. * x[0]) + 0.2 * x[0] * x[0] + 0.4 * y * y * x[0];
      values[1] = 0.5 + 0.4 * std::cos(3. * x[0]) - 0.3 * y;
    }

    template <int d, typename Vector> std::array<double, 1> EoM(const Point<d> &x, const Vector &) const
    {
      return {{x[0] - 0.37}};
    }

    template <typename NT, typename Solution>
    void extract(std::array<NT, 1> &e, const Point<dim> &, const Solution &sol) const
    {
      e[0] = get<"fe_functions">(sol)[0] * get<"fe_functions">(sol)[1];
    }

    // The physics, shared by the per-point and the batched path.
    template <typename NT, typename E>
    static void evaluate(std::array<Tensor<1, dim, NT>, 2> &F, std::array<NT, 2> &S, const Point<dim> &x,
                         const std::array<NT, 2> &u, const std::array<Tensor<1, dim, NT>, 2> &du,
                         const std::array<Tensor<2, dim, NT>, 2> &ddu, const E &e)
    {
      using std::exp;
      using std::sin;
      NT lap = 0.;
      if constexpr (hessians)
        for (uint d = 0; d < dim; ++d)
          lap += ddu[0][d][d] + 0.3 * ddu[1][d][(d + 1) % dim];
      NT ext = 0.;
      if constexpr (extractors) ext = e[0];
      for (uint d = 0; d < dim; ++d) {
        F[0][d] = u[0] * u[1] + 0.3 * sin(x[0] + d) * du[0][d] + 0.1 * ext * u[0] * u[0] + 0.05 * u[1] * lap;
        F[1][d] = u[1] * u[1] * du[1][d] + 0.2 * u[0] * du[0][(d + 1) % dim];
      }
      S[0] = u[0] * u[0] * u[0] - ext * u[1] + 0.1 * lap * u[0];
      S[1] = exp(0.1 * u[0]) * u[1] + du[0][0] * du[1][0];
    }

    // With use_hessians = false the per-point tuple has no hessians: the physics then sees zeros.
    template <typename NT, typename Solution> static auto hessians_of(const Solution &sol)
    {
      if constexpr (tuple_has<"fe_hessians", Solution>)
        return as_tensors<NT, 2>(get<"fe_hessians">(sol));
      else
        return std::array<Tensor<2, dim, NT>, 2>{};
    }

    template <typename NT, typename Solution>
    void flux(std::array<Tensor<1, dim, NT>, 2> &F, const Point<dim> &x, const Solution &sol) const
    {
      std::array<NT, 2> S;
      evaluate(F, S, x, as_array<NT>(get<"fe_functions">(sol)), as_tensors<NT, 1>(get<"fe_derivatives">(sol)),
               hessians_of<NT>(sol), get<"extractors">(sol));
    }

    template <typename NT, typename Solution>
    void source(std::array<NT, 2> &S, const Point<dim> &x, const Solution &sol) const
    {
      std::array<Tensor<1, dim, NT>, 2> F;
      evaluate(F, S, x, as_array<NT>(get<"fe_functions">(sol)), as_tensors<NT, 1>(get<"fe_derivatives">(sol)),
               hessians_of<NT>(sol), get<"extractors">(sol));
    }

    template <typename Out, typename Batch> void evaluate_batch(Out &out, const Batch &batch) const
    {
      if constexpr (!batched) {
        def::AbstractModel<ModelRich, RichComponents<extractors>>::evaluate_batch(out, batch);
        return;
      }
      using NT = typename Batch::number_type;
      const auto u = batch.values(0), v = batch.values(1);
      for (size_t i = 0; i < batch.size(); ++i) {
        std::array<NT, 2> ui{{u[i], v[i]}};
        std::array<Tensor<1, dim, NT>, 2> dui;
        std::array<Tensor<2, dim, NT>, 2> ddui;
        Point<dim> x;
        for (uint d1 = 0; d1 < dim; ++d1) {
          x[d1] = batch.coordinates(d1)[i];
          for (uint c = 0; c < 2; ++c) {
            dui[c][d1] = batch.derivatives(c, d1)[i];
            if constexpr (hessians)
              for (uint d2 = 0; d2 < dim; ++d2)
                ddui[c][d1][d2] = batch.hessians(c, d1, d2)[i];
          }
        }
        std::array<Tensor<1, dim, NT>, 2> F;
        std::array<NT, 2> S;
        evaluate(F, S, x, ui, dui, ddui, batch.extractors());
        for (uint c = 0; c < 2; ++c) {
          for (uint d = 0; d < dim; ++d)
            out.flux(c, d)[i] = F[c][d];
          if (out.requested(Term::source)) out.source(c)[i] = S[c];
        }
      }
    }

  private:
    template <typename NT, typename V> static std::array<NT, 2> as_array(const V &v) { return {{NT(v[0]), NT(v[1])}}; }
    template <typename NT, int rank, typename V> static std::array<Tensor<rank, dim, NT>, 2> as_tensors(const V &v)
    {
      std::array<Tensor<rank, dim, NT>, 2> t;
      for (uint c = 0; c < 2; ++c)
        t[c] = v[c];
      return t;
    }
  };

  inline ConfigTree make_config(const uint dim, const int fe_order, const std::string &grid)
  {
    return ConfigTree(json::value({{"physical", {}},
                                   {"discretization",
                                    {{"fe_order", fe_order},
                                     {"overintegration", 0},
                                     {"output_subdivisions", 1},
                                     {"EoM_abs_tol", 1e-10},
                                     {"EoM_max_iter", 100},
                                     {"grid", {{"x_grid", grid}, {"y_grid", grid}, {"z_grid", grid}, {"refine", 0}}},
                                     {"adaptivity",
                                      {{"start_adapt_at", 0.},
                                       {"adapt_dt", 1e-1},
                                       {"level", 0},
                                       {"refine_percent", 1e-1},
                                       {"coarsen_percent", 5e-2}}}}},
                                   {"output", {{"live_plot", false}, {"verbosity", 0}}}}));
  }

  template <typename V> double max_abs(const V &v)
  {
    double m = 0.;
    for (uint i = 0; i < v.size(); ++i)
      m = std::max(m, std::abs(v[i]));
    return m;
  }

  /// max |a - b| over the entries of both (they share a sparsity pattern), and max |a|.
  template <typename M> std::pair<double, double> matrix_deviation(const M &a, const M &b)
  {
    double worst = 0., scale = 0.;
    for (const auto &entry : a) {
      scale = std::max(scale, std::abs(entry.value()));
      worst = std::max(worst, std::abs(entry.value() - b.el(entry.row(), entry.column())));
    }
    return {worst, scale};
  }

  /// Central finite differences of the residual, column by column, against the assembled jacobian.
  template <typename S> void require_jacobian_matches_finite_differences(S &s, const double tolerance = 1e-6)
  {
    const auto &J = s.jacobian();
    double worst = 0., scale = 0.;
    for (uint j = 0; j < s.u.size(); ++j) {
      const double h = 1e-6 * std::max(1., std::abs(s.u[j]));
      auto plus = s.u, minus = s.u;
      plus[j] += h;
      minus[j] -= h;
      const auto r_plus = s.residual(plus), r_minus = s.residual(minus);
      for (uint i = 0; i < s.u.size(); ++i) {
        const double fd = (r_plus[i] - r_minus[i]) / (2 * h);
        scale = std::max(scale, std::abs(fd));
        worst = std::max(worst, std::abs(fd - J.el(i, j)));
      }
    }
    REQUIRE(scale > 0.);
    INFO("jacobian vs finite differences: worst " << worst << ", scale " << scale);
    REQUIRE(worst <= tolerance * scale);
  }
} // namespace cg_test
