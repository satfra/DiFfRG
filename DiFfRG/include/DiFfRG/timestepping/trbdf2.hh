#pragma once

// DiFfRG
#include <DiFfRG/common/linear_algebra.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/common/types.hh>
#include <DiFfRG/discretization/common/abstract_adaptor.hh>
#include <DiFfRG/discretization/common/abstract_assembler.hh>
#include <DiFfRG/discretization/common/abstract_data.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/timestepping/abstract_timestepper.hh>
#include <DiFfRG/timestepping/default_linear_solver.hh>
#include <DiFfRG/timestepping/timestep_control/pi.hh>

namespace DiFfRG
{
  /**
   * @brief TR-BDF2 with adaptive step size: a trapezoidal stage followed by a BDF2 stage, second order.
   *
   * With \f$\gamma = 2 - \sqrt 2\f$, \f$d = \gamma/2\f$ and the notation of abstract_timestepper.hh, the flow
   * \f$m(u, u') + R(u) = 0\f$ is solved first for \f$u_\gamma\f$ at \f$t_n + \gamma\Delta t\f$, then for
   * \f$u_{n+1}\f$. Each stage solves the flow at its own time, with \f$u'\f$ given by the stage formula
   * \f[
   *   u'_\gamma = \frac{u_\gamma - u_n}{d\,\Delta t} - u'_n\,, \qquad
   *   u'_{n+1} = \frac{u_{n+1} - c_\gamma u_\gamma + c_n u_n}{d\,\Delta t}\,, \qquad
   *   c_\gamma = \frac{1}{\gamma(2-\gamma)}\,,\quad c_n = (1-\gamma)^2 c_\gamma
   * \f]
   * (trapezoidal rule, then BDF2; \f$(1-\gamma)/(2-\gamma) = d\f$). Both stages thus have the Newton matrix
   * \f$A = M + d\,\Delta t\, J\f$ with \f$M = \partial m/\partial u'\f$ and
   * \f$J = \partial(m + R)/\partial u\f$. As in IDA, \f$u'\f$ is read off the stage formulas, so a step costs
   * one residual per Newton iteration and nothing else. A stage that converged poorly leaves \f$u'_n\f$ inconsistent
   * with \f$u_n\f$, though. After a failed attempt (and at the start or on a new mesh, with \f$u'_n = 0\f$) the
   * defect \f$r_n = m(u_n, u'_n) + R(u_n)\f$ is therefore evaluated, and the trapezoidal stage uses
   * \f$u'_n - M^{-1} r_n\f$, by adding \f$r_n\f$ to its residual.
   *
   * **Newton.** Each stage starts from the quadratic through the last three solution values (\f$u_{n-1}\f$,
   * \f$u_{\gamma, n-1}\f$, \f$u_n\f$ for the first stage; \f$u_{\gamma, n-1}\f$, \f$u_n\f$, \f$u_\gamma\f$ for the
   * second), extrapolated to the stage time. This keeps the iterates near the solution, which matters where the
   * flux is singular close to it (e.g. a propagator pole). The iteration is a simplified Newton with \f$A\f$ kept
   * across stages and steps; it has converged when the remaining error, estimated from the contraction rate
   * \f$\rho\f$ as \f$\rho/(1-\rho)\,\|\delta u\|\f$, is below 0.1 in the norm of the local error test. For the first
   * iteration of a stage the rate last measured with the same \f$A\f$ is used (times 2), in at most three stages in
   * a row. \f$A\f$ is reassembled at the next step if Newton contracted slower than \f$\rho = 0.3\f$, and right away
   * (once per stage) if Newton fails with an \f$A\f$ from an earlier step; it is rescaled and refactorized without
   * reassembly when \f$\Delta t\f$ changed by more than 50%. Direct solves skip iterative refinement
   * (/timestepping/implicit/iterative_refinement is ignored).
   *
   * **Step size.** A PI controller (TC_PI, without dead band) works from the local error estimate of Bank et al.
   * (1985),
   * \f[
   *   A\, e = 2 k \Delta t\, M \Big(\frac{u'_n}{\gamma}
   *   - \frac{u'_\gamma}{\gamma(1-\gamma)} + \frac{u'_{n+1}}{1-\gamma}\Big)\,, \qquad
   *   k = \frac{-3\gamma^2 + 4\gamma - 2}{12(2-\gamma)}\,.
   * \f]
   * A step is rejected and retried with a smaller \f$\Delta t\f$ if
   * \f$\sqrt{\frac1N\sum_i (e_i / (\text{atol} + \text{rtol}\max(|u_{n,i}|, |u_{n+1,i}|)))^2} > 1\f$, with atol, rtol =
   * /timestepping/implicit/abs_tol, rel_tol (the same norm measures the Newton error). Steps stay in
   * [implicit/minimal_dt, implicit/maximal_dt]; at minimal_dt a step is accepted regardless of the error estimate
   * and of Newton convergence.
   * Frames are written at \f$t_\text{start} + n\,\f$output_dt, and at the final time, interpolated within the step that
   * reaches them (quadratically through \f$u_n\f$, \f$u_\gamma\f$ and \f$u_{n+1}\f$).
   *
   * Only the FE part is integrated; a flow with variables throws. Serial only; the mesh adaptor is called
   * before every step.
   *
   * @tparam LinearSolver solver for the Newton systems; see DefaultLinearSolver.
   */
  template <typename VectorType, typename SparseMatrixType, uint dim, template <typename...> typename LinearSolver>
  class TimeStepperTRBDF2_impl : public AbstractTimestepper<VectorType, SparseMatrixType, dim>
  {
    static_assert(!is_distributed_la<VectorType>,
                  "TimeStepperTRBDF2 has no distributed (PETSc) implementation yet. "
                  "In an MPI build a plain RectangularMesh is partitioned and selects PETSc linear algebra: "
                  "use RectangularMeshSerial<dim>, or TimeStepperSUNDIALS_IDA / _IDA_BoostABM / _IDA_BoostRK "
                  "for a distributed run.");

    using Base = AbstractTimestepper<VectorType, SparseMatrixType, dim>;

  public:
    using NumberType = typename Base::NumberType;
    using BlockVectorType = typename Base::BlockVectorType;

    using Base::assembler, Base::data_out, Base::config, Base::adaptor;

    /// The public entry point, which handles snapshots and restarts; see AbstractTimestepper::run.
    using Base::run;

    // Not `using Base::Base;`: the base needs to know which /timestepping/ section to read, and it
    // cannot ask a virtual function for that from inside its own constructor.

    /// Construct without mesh adaptation; see AbstractTimestepper.
    TimeStepperTRBDF2_impl(const ConfigTree &config, AbstractAssembler<VectorType, SparseMatrixType, dim> &assembler,
                           OutputSession_impl<dim, VectorType> &data_out)
        : Base(config, assembler, data_out, /*implicit=*/true, /*explicit=*/false)
    {
    }
    /// Construct with a mesh adaptor; see AbstractTimestepper.
    TimeStepperTRBDF2_impl(const ConfigTree &config, AbstractAssembler<VectorType, SparseMatrixType, dim> &assembler,
                           OutputSession_impl<dim, VectorType> &data_out, AbstractAdaptor<VectorType> &adaptor)
        : Base(config, assembler, data_out, adaptor, /*implicit=*/true, /*explicit=*/false)
    {
    }
    using Base::output_dt, Base::impl, Base::expl;

    virtual void run_segment(AbstractFlowingVariables<NumberType, VectorType> &initial_condition, const double t_start,
                             const double t_stop) override;

    // The interface TC_PI uses to control the step; valid only during run().

    /// Jacobians assembled in the last attempted step.
    uint get_jacobians() const { return jacobians_last_step; }
    /// Weighted RMS norm of the local error estimate of the last attempted step (infinite if Newton failed).
    double get_error() const { return error_estimate; }
    /// Accept steps whose Newton iteration did not converge (non-finite residuals still fail the step).
    void set_ignore_nonconv(bool x) { ignore_nonconv = x; }

  private:
    double error_estimate = 0.;
    bool ignore_nonconv = false;
    uint jacobians_last_step = 0;
  };

  // ##############################################################################
  // Application-facing spelling
  // ##############################################################################
  //
  // The class above takes the linear algebra spelled out because it is compiled out of line: the
  // set of valid arguments is closed by the explicit instantiations in src/, and keying it on the
  // assembler would explode that set into one instantiation per model. Applications name the
  // assembler instead and let these aliases project it onto that fixed parameter list.
  //
  // Note that <Assembler> and <Assembler, UMFPack> are *different types* even in a serial build --
  // see the comment on DefaultLinearSolver -- so both need their own explicit instantiation.

  /// TR-BDF2 timestepper for an assembler; see TimeStepperTRBDF2_impl.
  template <typename Assembler, template <typename...> typename LinearSolver = DefaultLinearSolver>
  using TimeStepperTRBDF2 = TimeStepperTRBDF2_impl<typename Assembler::VectorType, typename Assembler::SparseMatrixType,
                                                   Assembler::dim, LinearSolver>;
} // namespace DiFfRG
