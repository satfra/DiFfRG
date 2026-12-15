#pragma once

// DiFfRG
#include <DiFfRG/common/linear_algebra.hh>
#include <DiFfRG/common/types.hh>
#include <DiFfRG/discretization/common/abstract_adaptor.hh>
#include <DiFfRG/discretization/common/abstract_assembler.hh>
#include <DiFfRG/discretization/common/abstract_data.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/timestepping/abstract_timestepper.hh>
#include <DiFfRG/timestepping/default_linear_solver.hh>

namespace DiFfRG
{
  /**
   * @brief Adaptive ESDIRK methods (singly diagonally implicit Runge-Kutta with an explicit first stage) for the FE
   * part, and an explicit method with its own step size for the variables.
   *
   * **Methods**, chosen by `/timestepping/implicit/esdirk_method`:
   *
   * | Name      | Method                                                         | Order (estimate) | Stages |
   * |-----------|----------------------------------------------------------------|------------------|--------|
   * | `euler`   | implicit Euler                                                 | 1 (2)            | 1      |
   * | `trbdf2`  | TR-BDF2, embedded estimate of Hosea & Shampine (1996)          | 2 (3)            | 2      |
   * | `esdirk4` | ESDIRK4(3)6L[2]SA of Kennedy & Carpenter (2016), the default   | 4 (3)            | 5      |
   * | `esdirk5` | implicit part of ARK5(4)8L[2]SAb, Kennedy & Carpenter (2019)   | 5 (4)            | 7      |
   *
   * All are L-stable and stiffly accurate. For tight tolerances `esdirk4` needs far fewer steps than `trbdf2`, but
   * none of them reaches the order of IDA's BDF methods on stiff flows: their stages are only second-order accurate.
   *
   * **Stages.** With the notation of abstract_timestepper.hh, the implicit stage \f$i = 1, \dots\f$ (as many as in
   * the table) of a step from \f$t_n\f$ to \f$t_n + h\f$ solves the flow at \f$t_n + c_i h\f$,
   * \f[
   *   m(U_i, U'_i) + R(U_i) = 0\,, \qquad U'_i = \frac{U_i - u_n - h\sum_{j<i} a_{ij} U'_j}{\gamma h}\,,
   * \f]
   * with the explicit stage \f$U_0 = u_n\f$, \f$U'_0 = u'_n\f$, and \f$u_{n+1}\f$ the last stage. All stages share the
   * Newton matrix \f$A = M + \gamma h J\f$ with \f$M = \partial m/\partial u'\f$ and \f$J = \partial(m + R)/\partial
   * u\f$. As in IDA,
   * \f$u'\f$ is read off the stage formula, so a Newton iteration costs one residual and nothing else. An
   * under-converged stage leaves \f$u'_n\f$ slightly inconsistent with \f$u_n\f$, though. After a failed attempt
   * (and at the start, after a mesh adaptation, a restart, or when the variables at \f$t_n\f$ changed) the defect
   * \f$r_n = m(u_n, u'_n) + R(u_n)\f$ is therefore evaluated, and the stages are corrected for it as if \f$u'_n\f$ had
   * been replaced by \f$u'_n - M^{-1} r_n\f$.
   *
   * **Newton.** Each stage starts from a polynomial of degree up to three through known solution values (the stages of
   * this and of the last step), extrapolated to the stage time; this keeps the iterates near the solution, which
   * matters where the flux is singular close to it (e.g. a propagator pole). The iteration is a simplified Newton with
   * \f$A\f$ kept across stages and steps; it has converged when the remaining error, estimated from the contraction
   * rate \f$\rho\f$ as \f$\rho/(1-\rho)\,\|\delta u\|\f$, is below \f$\kappa\f$ in the norm of the local error test
   * (\f$\kappa\f$ = 0.1 for `euler` and `trbdf2`, 0.01 for the higher orders). For the first iteration of a stage the
   * rate last measured with the same \f$A\f$ is used (times 2), in at most three stages in a row. \f$A\f$ is
   * reassembled at the next step if Newton contracted slower than \f$\rho = 0.3\f$, and right away (at most once
   * per step attempt) if Newton fails with an \f$A\f$ from an earlier step; it is rescaled and refactorized without
   * reassembly when \f$h\f$ changed by more than 50%. Direct solves skip iterative refinement
   * (/timestepping/implicit/iterative_refinement is ignored).
   *
   * **Step size.** The local error estimate \f$e\f$ is the difference to the embedded method, filtered by the Newton
   * matrix: \f$A e = h M \sum_j (b_j - \hat b_j) U'_j\f$. A step is rejected and retried with a smaller \f$h\f$ if
   * \f$\sqrt{\frac1N\sum_i (e_i / (\text{atol}_i + \text{rtol}\max(|u_{n,i}|, |u_{n+1,i}|)))^2} > 1\f$, with rtol =
   * /timestepping/implicit/rel_tol and atol_i = /timestepping/implicit/abs_tol, or the model's per-dof absolute
   * tolerances if it gives any (def::HasAbsTolerances, re-read before every step). The same norm measures the Newton
   * error. A PI controller (TC_PI, without dead band) chooses the next step. Steps stay in [implicit/minimal_dt,
   * implicit/maximal_dt]; at minimal_dt a step is accepted regardless of the error estimate and of Newton convergence,
   * but after 10 such steps in a row the run fails (unless minimal_dt = maximal_dt fixes the step). Frames are written
   * at \f$t_\text{start} + n\,\f$output_dt and at the final time, interpolated within the step that reaches them (cubic
   * Hermite through
   * \f$u_n, u'_n, u_{n+1}, u'_{n+1}\f$).
   *
   * **Variables.** If the flow has variables, they are integrated by an explicit method with its own step size,
   * `/timestepping/explicit/method` = `abm` (default; 8-step Adams-Bashforth-Moulton, see
   * TimeStepperSUNDIALS_IDA_BoostABM), `rk45` (Cash-Karp) or `rk78` (Fehlberg), with the parameters of the
   * `/timestepping/explicit` section; the section is required then. The explicit side reads the FE solution by cubic
   * Hermite interpolation between stored accepted FE states (at least half an explicit step apart), and serves the
   * variables to the FE stages by cubic Hermite interpolation of its own trajectory, or, beyond its last step, by a
   * quadratic extrapolation of it. The FE stages thus see a fixed function \f$v(t)\f$, independent of the Newton
   * iterate. `/timestepping/explicit/coupling` sets how far the explicit side runs ahead of the accepted FE solution:
   * - `half_step_ahead` (default): an explicit step is taken once the FE solution has reached its midpoint, so it reads
   *   the FE solution extrapolated over at most half a step, and the FE stages mostly read interpolated variables.
   * - `trailing`: an explicit step is taken once the FE solution has reached its end. It never reads extrapolated FE
   *   data, but the FE stages always read extrapolated variables.
   *
   * The variables' flow is evaluated only by the explicit steps. A frame is written once the explicit side has passed
   * its time, with interpolated variables; for a model that requests restarts, and after a failure, frames beyond the
   * last explicit step are written right away with extrapolated ones.
   *
   * **Mesh adaptation and restarts.** The mesh adaptor is asked before every step; the state, its derivative and the
   * other stored FE states are transferred to the new mesh. A model that requests restarts (HasNeedsRestart) is asked
   * after every step; on a restart both sides start over from the current state.
   *
   * **MPI.** Distributed (PETSc) linear algebra is supported; the default linear solver is then PETScDirect (MUMPS)
   * if PETSc has MUMPS, otherwise PETScKrylov. The variables are integrated redundantly on every rank, with rank 0's
   * right-hand side.
   *
   * @tparam LinearSolver solver for the Newton systems; see DefaultLinearSolver.
   */
  template <typename VectorType, typename SparseMatrixType, uint dim, template <typename...> typename LinearSolver>
  class TimeStepperESDIRK_impl : public AbstractTimestepper<VectorType, SparseMatrixType, dim>
  {
    using Base = AbstractTimestepper<VectorType, SparseMatrixType, dim>;

  public:
    using NumberType = typename Base::NumberType;
    using BlockVectorType = typename Base::BlockVectorType;

    using Base::assembler, Base::data_out, Base::config, Base::adaptor;

    /// The public entry point, which handles snapshots and restarts; see AbstractTimestepper::run.
    using Base::run;

    // Not `using Base::Base;`: the base needs to know which /timestepping/ sections to read, and it
    // cannot ask a virtual function for that from inside its own constructor.

    /// Construct without mesh adaptation; see AbstractTimestepper.
    TimeStepperESDIRK_impl(const ConfigTree &config, AbstractAssembler<VectorType, SparseMatrixType, dim> &assembler,
                           OutputSession_impl<dim, VectorType> &data_out)
        : Base(config, assembler, data_out, /*implicit=*/true, config.contains("/timestepping/explicit"))
    {
    }
    /// Construct with a mesh adaptor; see AbstractTimestepper.
    TimeStepperESDIRK_impl(const ConfigTree &config, AbstractAssembler<VectorType, SparseMatrixType, dim> &assembler,
                           OutputSession_impl<dim, VectorType> &data_out, AbstractAdaptor<VectorType> &adaptor)
        : Base(config, assembler, data_out, adaptor, /*implicit=*/true, config.contains("/timestepping/explicit"))
    {
    }
    using Base::output_dt, Base::impl, Base::expl;

    virtual void run_segment(AbstractFlowingVariables<NumberType, VectorType> &initial_condition, const double t_start,
                             const double t_stop) override;

    // The interface TC_PI uses to control the step; valid only during run().

    /// Weighted RMS norm of the local error estimate of the last attempted step (infinite if Newton failed).
    double get_error() const { return error_estimate; }
    /// Accept steps whose Newton iteration did not converge (non-finite residuals still fail the step).
    void set_ignore_nonconv(bool x) { ignore_nonconv = x; }

  private:
    double error_estimate = 0.;
    bool ignore_nonconv = false;
  };

  // ##############################################################################
  // Application-facing spelling
  // ##############################################################################
  //
  // The class above takes the linear algebra spelled out because it is compiled out of line: the
  // set of valid arguments is closed by the explicit instantiations in src/, and keying it on the
  // assembler would explode that set into one instantiation per model. Applications name the
  // assembler instead and let this alias project it onto that fixed parameter list.
  //
  // Note that <Assembler> and <Assembler, UMFPack> are *different types* even in a serial build --
  // see the comment on DefaultLinearSolver -- so both need their own explicit instantiation.

  /// ESDIRK timestepper for an assembler; see TimeStepperESDIRK_impl.
  template <typename Assembler, template <typename...> typename LinearSolver = DefaultLinearSolver>
  using TimeStepperESDIRK = TimeStepperESDIRK_impl<typename Assembler::VectorType, typename Assembler::SparseMatrixType,
                                                   Assembler::dim, LinearSolver>;
} // namespace DiFfRG
