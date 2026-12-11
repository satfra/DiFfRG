// external libraries
#include <deal.II/lac/block_vector.h>

// standard library
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

// DiFfRG
#include <DiFfRG/common/eigen.hh>
#include <DiFfRG/common/types.hh>
#include <DiFfRG/discretization/common/abstract_adaptor.hh>
#include <DiFfRG/discretization/common/abstract_assembler.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/timestepping/linear_solver/GMRES.hh>
#include <DiFfRG/timestepping/linear_solver/UMFPack.hh>
#include <DiFfRG/timestepping/timestep_control/local_error.hh>
#include <DiFfRG/timestepping/timestep_control/output_grid.hh>
#include <DiFfRG/timestepping/timestep_control/pi.hh>
#include <DiFfRG/timestepping/trbdf2.hh>

namespace DiFfRG
{
  namespace
  {
    /// Quadratic Lagrange extrapolation through (s0, a), (s1, b), (s2, c), evaluated at s.
    template <typename VectorType>
    void extrapolate_quadratic(VectorType &out, const double s, const double s0, const VectorType &a, const double s1,
                               const VectorType &b, const double s2, const VectorType &c)
    {
      out.reinit(c, true);
      out.equ((s - s1) * (s - s2) / ((s0 - s1) * (s0 - s2)), a);
      out.add((s - s0) * (s - s2) / ((s1 - s0) * (s1 - s2)), b, (s - s0) * (s - s1) / ((s2 - s0) * (s2 - s1)), c);
    }

    /// dst = matrix src, also for a block matrix acting on plain vectors.
    template <typename SparseMatrixType, typename VectorType>
    void matrix_vmult(const SparseMatrixType &matrix, VectorType &dst, const VectorType &src)
    {
      if constexpr (std::is_same_v<SparseMatrixType, dealii::SparseMatrix<double>>) {
        dst.reinit(src, true);
        matrix.vmult(dst, src);
      } else {
        dealii::BlockVector<double> block_src(matrix.get_column_indices()), block_dst(matrix.get_row_indices());
        block_src = src;
        matrix.vmult(block_dst, block_src);
        dst = block_dst;
      }
    }

    // Simplified Newton, see the class documentation. Tolerances are in the norm of the local error test.
    constexpr double newton_tolerance = 0.1;
    constexpr unsigned int newton_max_iterations = 5;
    // A contraction rate at which the iteration is abandoned.
    constexpr double newton_divergence_rate = 0.9;
    // Reassemble the Newton matrix for the next step if a stage contracted slower than this.
    constexpr double rebuild_rate = 0.3;
    // Safety factor on the rate carried over from an earlier stage, and how many stages in a row may use it before
    // the rate has to be measured again.
    constexpr double carried_rate_safety = 2.;
    constexpr unsigned int max_carried_rate_uses = 3;
    // Rescale and refactorize the Newton matrix if the step changed by more than this fraction. For a stiff mode,
    // a matrix for the step dt_A contracts Newton by about |dt / dt_A - 1|.
    constexpr double refactorize_step_change = 0.5;

    enum class NewtonResult { converged, failed, invalid_predictor };
  } // namespace

  template <typename VectorType, typename SparseMatrixType, uint dim, template <typename...> typename LinearSolver>
  void TimeStepperTRBDF2_impl<VectorType, SparseMatrixType, dim, LinearSolver>::run_segment(
      AbstractFlowingVariables<NumberType, VectorType> &initial_condition, double start, double stop)
  {
    this->require_no_variables(initial_condition, "TimeStepperTRBDF2");

    const double gamma = 2. - std::sqrt(2.);
    // Both stages read u' = (u - stage_base) / (d dt) off the solution, so both have the Newton matrix M + d dt J.
    const double d = gamma / 2.;
    // The BDF2 stage base, c_gamma u_gamma - c_n u_n.
    const double c_gamma = 1. / (gamma * (2. - gamma));
    const double c_n = powr<2>(1. - gamma) * c_gamma;
    // Local error estimate of Bank et al. (1985), see the class documentation.
    const double k_err = (-3. * gamma * gamma + 4. * gamma - 2.) / (12. * (2. - gamma));

    // Solution values: u_n, u_gamma, u_np1 of the current step and u_nm1, u_gamma_nm1 of the previous one, which
    // feed the predictors. f_n, f_np1: u' at u_n, u_np1.
    VectorType u_n = initial_condition.spatial_data();
    VectorType u_gamma = u_n, u_np1 = u_n, u_nm1, u_gamma_nm1, f_n, f_np1, slope_defect;
    VectorType stage_base, u_dot, newton_residual, newton_initial, stage_predictor, du, error_combination, error_rhs,
        error, frame_state;
    double dt_nm1 = 0.;
    bool history_valid = false, attempt_failed = false;
    // f_n_valid: f_n lives on the current mesh (it is zero before the first step there). slope_corrected:
    // slope_defect holds m(u_n, f_n) + R(u_n), and the trapezoidal stage corrects for it.
    bool f_n_valid = false, slope_corrected = false;

    TC_PI tc(*this, 2, start, stop, impl.dt, impl.minimal_dt, impl.maximal_dt);
    // A dead band would keep the Newton matrix valid for longer, but rescaling it is cheap, and keeping a step the
    // controller wants to shrink only leads to rejected steps.
    tc.set_dead_band(1., 1.);
    assembler.set_time(start);

    // The Newton matrix A = M + d dt_A J with M = dm/du' and J = dR/du + dm/du, and M alone, from which A is rescaled
    // to a new step size.
    SparseMatrixType A, M;
    auto reinit_matrices = [&]() {
      A.reinit(assembler.get_sparsity_pattern_jacobian());
      M.reinit(assembler.get_sparsity_pattern_jacobian());
    };
    reinit_matrices();
    double dt_A = 0.;
    bool matrix_valid = false;   // A holds a factorized Newton matrix for the current mesh
    bool matrix_current = false; // A was assembled during the current step attempt
    bool rebuild_matrix = true;  // reassemble A at the start of the next step attempt
    // Contraction rate measured with the current factorization (negative if none), and the number of stages since.
    double carried_rate = -1.;
    unsigned int carried_rate_uses = 0;

    LinearSolver<SparseMatrixType, VectorType> linSolver;
    linSolver.set_report_port(this->log);
    // Iterative refinement buys nothing here: Newton solves with an approximate matrix anyway, and the error estimate
    // needs only a few digits.
    if constexpr (requires { linSolver.set_iterative_refinement(false); }) linSolver.set_iterative_refinement(false);
    const bool jacobian_diagnostics_enabled = impl.jacobian_diagnostics;
    const DiagnosticPort jacobian_diagnostic_port =
        jacobian_diagnostics_enabled ? data_out.diagnostic_port() : DiagnosticPort{};

    // Factorize A, which belongs to the step size dt and to the stage at t_stage.
    auto factorize = [&](const ImplicitTimestepperStage stage, const double t_stage, const double dt) {
      matrix_valid = false;
      const auto build_diagnostics = this->jacobian_diagnostics_state.make_build(
          this->next_jacobian_build_id++, ImplicitTimestepperKind::trbdf2, stage, dt, 1., d * dt, d * dt);
      JacobianMatrixDiagnostics matrix_diagnostics;
      matrix_diagnostics.n_rows = A.m();
      JacobianFactorizationDiagnostics factorization_diagnostics;
      bool diagnostics_recorded = false;
      const auto record_diagnostics = [&]() {
        if (diagnostics_recorded) return;
        diagnostics_recorded = true;
        record_jacobian_diagnostics(jacobian_diagnostic_port, "jacobian_diagnostics.csv", t_stage, build_diagnostics,
                                    matrix_diagnostics, factorization_diagnostics);
      };
      try {
        if (jacobian_diagnostics_enabled) matrix_diagnostics = analyze_jacobian_matrix(A);
        linSolver.init(A);
        factorize_with_diagnostics(linSolver, A, factorization_diagnostics, jacobian_diagnostics_enabled);
        record_diagnostics();
      } catch (...) {
        if constexpr (decltype(linSolver)::performs_factorization)
          if (std::isnan(factorization_diagnostics.factorization_success))
            factorization_diagnostics.factorization_success = 0.;
        record_diagnostics();
        rebuild_matrix = true;
        throw;
      }
      dt_A = dt;
      carried_rate = -1.;
      matrix_valid = true;
    };
    // u' of the current stage at u.
    auto set_u_dot = [&](const VectorType &u, const double dt) {
      u_dot.reinit(u, true);
      u_dot.equ(1. / (d * dt), u);
      u_dot.add(-1. / (d * dt), stage_base);
    };
    auto assemble_matrix = [&](const VectorType &u, const ImplicitTimestepperStage stage, const double t_stage,
                               const double dt) {
      matrix_valid = false;
      rebuild_matrix = true;
      assembler.set_time(t_stage);
      set_u_dot(u, dt);
      A = 0;
      assembler.jacobian(A, u, d * dt, u_dot, 1., d * dt);
      M = 0;
      assembler.jacobian_mass(M, u, u_dot, 1., 0.);
      ++jacobians_last_step;
      this->log.progress({.topic = stage == ImplicitTimestepperStage::trapezoidal
                                       ? progress_topics::trapezoidal_jacobian
                                       : progress_topics::bdf2_jacobian,
                          .time = t_stage,
                          .minimum_verbosity = 2});
      factorize(stage, t_stage, dt);
      matrix_current = true;
      rebuild_matrix = false;
    };
    // A = M + d dt_A J  ->  M + d dt J
    auto rescale_matrix = [&](const double dt) {
      const double ratio = dt / dt_A;
      A *= ratio;
      A.add(1. - ratio, M);
    };

    // Solve d dt [m(u, u') + R(u) + stage_offset] = 0 at t_stage, u' = (u - stage_base) / (d dt); u is the predictor
    // on entry.
    const VectorType *stage_offset = nullptr;
    double max_rate = 0.;
    auto newton = [&](VectorType &u, const double t_stage, const double dt) {
      newton_initial = u;
      max_rate = 0.;
      double previous_norm = 0.;
      for (unsigned int it = 0; it < newton_max_iterations; ++it) {
        assembler.set_time(t_stage);
        set_u_dot(u, dt);
        newton_residual.reinit(u);
        if (stage_offset) newton_residual.add(d * dt, *stage_offset);
        assembler.residual(newton_residual, u, d * dt, u_dot, d * dt);
        const double residual_norm = newton_residual.l2_norm();
        // Non-finite at the predictor: the step is too long. After an update: Newton diverged.
        if (!std::isfinite(residual_norm)) return it == 0 ? NewtonResult::invalid_predictor : NewtonResult::failed;
        du.reinit(u);
        linSolver.solve(newton_residual, du, std::min(impl.abs_tol, impl.rel_tol * residual_norm));
        u.add(-1., du);
        const double norm = internal::weighted_rms(du, newton_initial, u, impl.abs_tol, impl.rel_tol);
        if (!std::isfinite(norm)) return NewtonResult::failed;
        if (it == 0) {
          if (norm <= 0.1 * newton_tolerance) return NewtonResult::converged;
          if (carried_rate >= 0. && carried_rate_uses < max_carried_rate_uses) {
            ++carried_rate_uses;
            const double rate = std::min(carried_rate_safety * carried_rate, newton_divergence_rate);
            if (rate / (1. - rate) * norm <= newton_tolerance) return NewtonResult::converged;
          }
        } else {
          const double rate = norm / previous_norm;
          max_rate = std::max(max_rate, rate);
          carried_rate = max_rate;
          carried_rate_uses = 0;
          if (rate >= newton_divergence_rate) break;
          if (rate / (1. - rate) * norm <= newton_tolerance) return NewtonResult::converged;
          // Give up early if the remaining iterations cannot reach the tolerance at this rate.
          if (std::pow(rate, newton_max_iterations - 1 - it) / (1. - rate) * norm > newton_tolerance) break;
        }
        previous_norm = norm;
      }
      return ignore_nonconv ? NewtonResult::converged : NewtonResult::failed;
    };
    auto solve_stage = [&](VectorType &u, const ImplicitTimestepperStage stage, const double t_stage, const double dt) {
      stage_predictor = u;
      NewtonResult result = newton(u, t_stage, dt);
      // A Newton matrix from an earlier step may be the culprit: rebuild it here and try once more.
      if (result == NewtonResult::failed && !matrix_current) {
        u = stage_predictor;
        assemble_matrix(u, stage, t_stage, dt);
        result = newton(u, t_stage, dt);
      }
      if (result != NewtonResult::converged) {
        rebuild_matrix = true;
        throw std::runtime_error(std::string("TRBDF2: Newton failed in the ") +
                                 (stage == ImplicitTimestepperStage::trapezoidal ? "trapezoidal" : "BDF2") + " stage" +
                                 (result == NewtonResult::invalid_predictor ? " (non-finite residual)" : ""));
      }
      if (max_rate > rebuild_rate) rebuild_matrix = true;
    };

    // Frames on the grid start + n output_dt, interpolated quadratically through u_n, u_gamma and u_np1 within the
    // step that reaches them (second order, like the method).
    auto save_data = [&](double t, const VectorType &u) {
      assembler.set_time(t);
      data_out.write_frame(t, [&](auto &frame) { assembler.attach_data_output(frame, u); });
    };
    internal::OutputGrid output_grid(start, output_dt);

    auto dt_step = [&](const double t, const double dt) {
      error_estimate = std::numeric_limits<double>::infinity();
      jacobians_last_step = 0;
      matrix_current = false;
      // f_n is read off the last stage, so an under-converged stage leaves it inconsistent with u_n, which can fail
      // every retry whatever its step size. After a failed attempt, and without an f_n, measure the defect.
      if (!slope_corrected && (attempt_failed || !f_n_valid)) {
        if (!f_n_valid) f_n.reinit(u_n);
        f_n_valid = true;
        assembler.set_time(t);
        slope_defect.reinit(u_n);
        assembler.residual(slope_defect, u_n, 1., f_n, 1.);
        slope_corrected = true;
      }
      attempt_failed = true;

      // Trapezoidal stage.
      const double t_gamma = t + gamma * dt;
      if (history_valid)
        extrapolate_quadratic(u_gamma, gamma * dt, -dt_nm1, u_nm1, (gamma - 1.) * dt_nm1, u_gamma_nm1, 0., u_n);
      else
        u_gamma = u_n;
      stage_base = u_n;
      stage_base.add(d * dt, f_n);
      stage_offset = slope_corrected ? &slope_defect : nullptr;
      if (rebuild_matrix || !matrix_valid)
        assemble_matrix(u_gamma, ImplicitTimestepperStage::trapezoidal, t_gamma, dt);
      else if (std::abs(dt / dt_A - 1.) > refactorize_step_change) {
        rescale_matrix(dt);
        factorize(ImplicitTimestepperStage::trapezoidal, t_gamma, dt);
      }
      solve_stage(u_gamma, ImplicitTimestepperStage::trapezoidal, t_gamma, dt);

      // BDF2 stage.
      if (history_valid)
        extrapolate_quadratic(u_np1, dt, (gamma - 1.) * dt_nm1, u_gamma_nm1, 0., u_n, gamma * dt, u_gamma);
      else {
        u_np1 = u_n;
        u_np1.sadd(1. - 1. / gamma, 1. / gamma, u_gamma);
      }
      stage_base.equ(c_gamma, u_gamma);
      stage_base.add(-c_n, u_n);
      stage_offset = nullptr;
      solve_stage(u_np1, ImplicitTimestepperStage::bdf2, t + dt, dt);
      set_u_dot(u_np1, dt);
      f_np1.swap(u_dot);

      // Local error estimate, filtered by the Newton matrix: M (f_n / gamma - f_gamma / (gamma (1 - gamma))
      // + f_np1 / (1 - gamma)) with f_gamma = (u_gamma - u_n) / (d dt) - f_n and the M stored with A. A slope
      // correction replaces M f_n by M f_n - slope_defect.
      const double c_f_gamma = -1. / (gamma * (1. - gamma));
      error_combination.reinit(u_n, true);
      error_combination.equ(1. / gamma - c_f_gamma, f_n);
      error_combination.add(1. / (1. - gamma), f_np1, c_f_gamma / (d * dt), u_gamma);
      error_combination.add(-c_f_gamma / (d * dt), u_n);
      matrix_vmult(M, error_rhs, error_combination);
      if (slope_corrected) error_rhs.add(c_f_gamma - 1. / gamma, slope_defect);
      error_rhs *= 2. * k_err * dt;
      error.reinit(u_n);
      // The estimate needs only a few digits.
      linSolver.solve(error_rhs, error, std::max(impl.abs_tol, 1e-3 * error_rhs.l2_norm()));
      error_estimate = internal::weighted_rms(error, u_n, u_np1, impl.abs_tol, impl.rel_tol);
      if (error_estimate > 1. && dt > impl.minimal_dt * (1. + 1e-10))
        throw internal::StepRejected("TRBDF2: local error estimate " + std::to_string(error_estimate) + " > 1");

      output_grid.advance_to(t + dt, [&](const double t_out) {
        const double theta = (t_out - t) / dt;
        // Lagrange polynomials on the nodes theta = 0, gamma, 1.
        const double l_n = (theta - gamma) * (theta - 1.) / gamma;
        const double l_gamma = theta * (theta - 1.) / (gamma * (gamma - 1.));
        const double l_np1 = theta * (theta - gamma) / (1. - gamma);
        frame_state.reinit(u_n);
        frame_state.add(l_n, u_n, l_gamma, u_gamma);
        frame_state.add(l_np1, u_np1);
        save_data(t_out, frame_state);
      });

      u_nm1.swap(u_n);
      u_gamma_nm1 = u_gamma;
      dt_nm1 = dt;
      history_valid = true;
      u_n = u_np1;
      f_n.swap(f_np1);
      slope_corrected = false;
      attempt_failed = false;
    };

    // the actual time loop
    save_data(start, u_n);
    while (!tc.finished()) {
      if (adaptor(tc.get_t(), u_n)) {
        reinit_matrices();
        matrix_valid = false;
        f_n_valid = false;
        slope_corrected = false;
        history_valid = false;
      }
      this->log.progress({.topic = progress_topics::timestep, .time = tc.get_t(), .minimum_verbosity = 1});
      const double t_before_attempt = tc.get_t();
      const double attempted_h = tc.get_dt();
      tc.advance(dt_step);
      this->jacobian_diagnostics_state.finish_attempt(tc.get_t() > t_before_attempt, attempted_h);
    }
    output_grid.finish(stop, [&](const double t) { save_data(t, u_n); });

    initial_condition.spatial_data() = u_n;
    this->drain_output();
  }

} // namespace DiFfRG

template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 1, DiFfRG::UMFPack>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 2, DiFfRG::UMFPack>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 3, DiFfRG::UMFPack>;

template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 1,
                                              DiFfRG::UMFPack>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 2,
                                              DiFfRG::UMFPack>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 3,
                                              DiFfRG::UMFPack>;

template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 1, DiFfRG::GMRES>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 2, DiFfRG::GMRES>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 3, DiFfRG::GMRES>;

template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 1,
                                              DiFfRG::GMRES>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 2,
                                              DiFfRG::GMRES>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 3,
                                              DiFfRG::GMRES>;

// The default-solver spelling. DefaultLinearSolver is deliberately an indirect alias and so
// stays a distinct template argument from UMFPack on every compiler, which means
// TimeStepper<Assembler> needs its own instantiations alongside TimeStepper<Assembler, UMFPack>.
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 1,
                                              DiFfRG::DefaultLinearSolver>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 2,
                                              DiFfRG::DefaultLinearSolver>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::SparseMatrix<double>, 3,
                                              DiFfRG::DefaultLinearSolver>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 1,
                                              DiFfRG::DefaultLinearSolver>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 2,
                                              DiFfRG::DefaultLinearSolver>;
template class DiFfRG::TimeStepperTRBDF2_impl<dealii::Vector<double>, dealii::BlockSparseMatrix<double>, 3,
                                              DiFfRG::DefaultLinearSolver>;
