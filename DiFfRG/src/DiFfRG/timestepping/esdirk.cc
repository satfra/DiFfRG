// external libraries
#include <Eigen/Dense>
#include <boost/numeric/odeint.hpp>
#include <boost/numeric/odeint/external/eigen/eigen.hpp>
#include <deal.II/lac/block_vector.h>

// standard library
#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// DiFfRG
#include <DiFfRG/common/eigen.hh>
#include <DiFfRG/common/mpi.hh>
#include <DiFfRG/discretization/common/la_policy.hh>
#include <DiFfRG/discretization/common/solution_view.hh>
#include <DiFfRG/timestepping/abm_error_control.hh>
#include <DiFfRG/timestepping/boost_rk.hh>
#include <DiFfRG/timestepping/esdirk.hh>
#include <DiFfRG/timestepping/linear_solver/GMRES.hh>
#include <DiFfRG/timestepping/linear_solver/PETScDirect.hh>
#include <DiFfRG/timestepping/linear_solver/PETScKrylov.hh>
#include <DiFfRG/timestepping/linear_solver/UMFPack.hh>
#include <DiFfRG/timestepping/local_tolerances.hh>
#include <DiFfRG/timestepping/timestep_control/local_error.hh>
#include <DiFfRG/timestepping/timestep_control/output_grid.hh>
#include <DiFfRG/timestepping/timestep_control/pi.hh>

namespace DiFfRG
{
  namespace
  {
    /**
     * An ESDIRK tableau: rows a[i] = (a_i0, ..., a_ii), with a[0] = {0} (explicit first stage) and a_ii = gamma for
     * i >= 1. The methods are stiffly accurate (b = a[stages - 1]), so u_{n+1} is the last stage.
     */
    struct Tableau {
      unsigned int stages;
      double gamma;
      std::vector<std::vector<double>> a;
      std::vector<double> b_hat, c;
      /// min(order, embedded order): the error estimate scales as h^(estimate_order + 1).
      unsigned int estimate_order;
      /// Newton tolerance, in the norm of the local error test.
      double newton_tolerance;
    };

    Tableau make_tableau(const std::string &method)
    {
      if (method == "euler")
        // Implicit Euler, with the trapezoidal rule as embedded method.
        return {2, 1., {{0.}, {0., 1.}}, {0.5, 0.5}, {0., 1.}, 1, 0.1};
      if (method == "trbdf2") {
        // A trapezoidal stage to t + g h and a BDF2 stage to t + h, with the third-order embedded weights of Hosea &
        // Shampine (1996).
        const double g = 2. - std::sqrt(2.), d = g / 2., w = std::sqrt(2.) / 4.;
        return {3, d, {{0.}, {d, d}, {w, w, d}}, {(1. - w) / 3., (3. * w + 1.) / 3., d / 3.}, {0., g, 1.}, 2, 0.1};
      }
      // The Kennedy & Carpenter coefficients as tabulated in SUNDIALS ARKODE.
      if (method == "esdirk4")
        // ESDIRK4(3)6L[2]SA (ARKODE: ESDIRK436L2SA).
        return {6,
                0.25,
                {{0.},
                 {0.25, 0.25},
                 {-0.051776695296636893, -0.051776695296636893, 0.25},
                 {-0.076554608384557188, -0.076554608384557271, 0.52810921676911449, 0.25},
                 {-0.72740634782613001, -0.7274063478261299, 1.5849950617406794, 0.65981763391158055, 0.25},
                 {-0.01558763503571651, -0.01558763503571651, 0.3876576709132033, 0.50177261957216313,
                  -0.10825502041393352, 0.25}},
                {-0.096513342168180333, -0.096513342168180333, 0.52281995099623424, 0.52056786462218851,
                 -0.08255805440762122, 0.23219692312555915},
                {0., 0.5, 0.14644660940672621, 0.625, 1.04, 1.},
                3,
                0.01};
      if (method == "esdirk5") {
        // The implicit part of ARK5(4)8L[2]SAb (ARKODE: ARK548L2SAb_DIRK_8_4_5).
        const double g = 0.22222222222222221;
        return {8,
                g,
                {{0.},
                 {g, g},
                 {0.26824595137478835, 0.26824595137478835, g},
                 {-0.057945592237231995, -0.057945592237231995, 0.0089383968162837328, g},
                 {-0.043305287723547685, -0.043305287723547685, -0.034013891077568637, 0.25515937270676026, g},
                 {0.13179599023759678, 0.13179599023759678, -0.032376726277862332, 0.12385474427672251,
                  0.14270777930372408, g},
                 {0.30932282100434261, 0.30932282100434261, -0.68291992723367922, -0.058822756149695461,
                  -0.041308613833499437, 0.89718343298596659, g},
                 {0., 0., 0.17366253573581261, 0.25479166260812353, 0.24190176845094791, 0.30740485830222825,
                  -0.19998304731933453, g}},
                {0., 0., 0.062724216952707135, 0.25523315714677963, 0.23902754916001318, 0.39907952207535802,
                 -0.14315725125850667, 0.18709280592364871},
                {0., 0.44444444444444442, 0.75871412497179891, 0.11526943456404197, 0.3567571284043185,
                 0.71999999999999997, 0.95499999999999996, 1.},
                4,
                0.01};
      }
      throw std::invalid_argument("TimeStepperESDIRK: unknown /timestepping/implicit/esdirk_method \"" + method +
                                  "\"; choose euler, trbdf2, esdirk4 or esdirk5.");
    }

    /**
     * How the defect r_n of u'_n propagates: replacing u'_n by u'_n - delta, M delta = r_n, shifts the stage
     * derivative U'_i by w_i delta, which (to first order) adds w_i r_n to the stage equation.
     */
    std::vector<double> slope_defect_weights(const Tableau &tab)
    {
      std::vector<double> w(tab.stages, 0.);
      w[0] = -1.;
      for (unsigned int i = 1; i < tab.stages; ++i) {
        double sum = tab.a[i][0];
        for (unsigned int j = 1; j < i; ++j)
          sum -= tab.a[i][j] * w[j];
        w[i] = sum / tab.gamma;
      }
      // u'_{n+1}, read off the last stage, is then unaffected by the defect.
      if (std::abs(w.back()) > 1e-12)
        throw std::logic_error("TimeStepperESDIRK: the slope defect reaches the last stage of this tableau.");
      return w;
    }

    // Simplified Newton, see the class documentation.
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
    // a matrix for the step h_A contracts Newton by about |h / h_A - 1|.
    constexpr double refactorize_step_change = 0.5;
    // Degree of the stage predictor.
    constexpr unsigned int predictor_degree = 3;

    enum class NewtonResult { converged, failed, invalid_predictor };

    /// dst = matrix src, also for a block matrix acting on plain vectors.
    template <typename SparseMatrixType, typename VectorType>
    void matrix_vmult(const SparseMatrixType &matrix, VectorType &dst, const VectorType &src)
    {
      if constexpr (std::is_same_v<SparseMatrixType, dealii::BlockSparseMatrix<double>>) {
        dealii::BlockVector<double> block_src(matrix.get_column_indices()), block_dst(matrix.get_row_indices());
        block_src = src;
        matrix.vmult(block_dst, block_src);
        dst = block_dst;
      } else {
        dst.reinit(src, true);
        matrix.vmult(dst, src);
      }
    }

    /**
     * The state at t from (ta, ua, fa) and (tb, ub, fb), f = u' or nullptr where unknown: the cubic Hermite
     * polynomial if both derivatives are known, the quadratic through the two values and the known derivative if one
     * is, the line through the values otherwise. Also extrapolates.
     */
    template <typename VectorType>
    void hermite(VectorType &out, const double t, const double ta, const VectorType &ua, const VectorType *fa,
                 const double tb, const VectorType &ub, const VectorType *fb)
    {
      const double h = tb - ta, x = (t - ta) / h, x2 = x * x, x3 = x2 * x;
      out.reinit(ua, true);
      if (fa && fb) {
        out.equ(2. * x3 - 3. * x2 + 1., ua);
        out.add(-2. * x3 + 3. * x2, ub, h * (x3 - 2. * x2 + x), *fa);
        out.add(h * (x3 - x2), *fb);
      } else if (fb) {
        out.equ(1. - 2. * x + x2, ua);
        out.add(2. * x - x2, ub, h * (x2 - x), *fb);
      } else if (fa) {
        out.equ(1. - x2, ua);
        out.add(x2, ub, h * (x - x2), *fa);
      } else {
        out.equ(1. - x, ua);
        out.add(x, ub);
      }
    }

    /**
     * Run @p operation on every rank. If it throws on any, throw on all (the rank's own exception where it has one), so
     * that the ranks take the same branch afterwards; under MPI, the operation's own collective calls must not depend
     * on whether it throws.
     */
    template <typename VectorType, typename Operation> void run_agreed(MPI_Comm comm, Operation &&operation)
    {
      if constexpr (is_distributed_la<VectorType>) {
        std::exception_ptr error;
        try {
          operation();
        } catch (...) {
          error = std::current_exception();
        }
        if (MPI::any_of(comm, error != nullptr)) {
          if (error) std::rethrow_exception(error);
          throw std::runtime_error("TimeStepperESDIRK: the operation failed on another rank.");
        }
      } else {
        (void)comm;
        operation();
      }
    }

    enum class ExplicitMethod { abm, rk45, rk78 };

    ExplicitMethod parse_explicit_method(const std::string &name)
    {
      if (name == "abm") return ExplicitMethod::abm;
      if (name == "rk45") return ExplicitMethod::rk45;
      if (name == "rk78") return ExplicitMethod::rk78;
      throw std::invalid_argument("TimeStepperESDIRK: unknown /timestepping/explicit/method \"" + name +
                                  "\"; choose abm, rk45 or rk78.");
    }

    /// How far the explicit side may run ahead of the accepted FE solution, in units of its step.
    double parse_coupling(const std::string &name)
    {
      if (name == "half_step_ahead") return 0.5;
      if (name == "trailing") return 0.;
      if (name == "lookahead")
        throw std::invalid_argument(
            "TimeStepperESDIRK: /timestepping/explicit/coupling \"lookahead\" is only "
            "supported by TimeStepperSUNDIALS_IDA_BoostABM; choose half_step_ahead or trailing.");
      throw std::invalid_argument("TimeStepperESDIRK: unknown /timestepping/explicit/coupling \"" + name +
                                  "\"; choose half_step_ahead or trailing.");
    }

    /**
     * The explicit integrator of the variables, with its own step size, and the trajectory (t_k, x_k, dx/dt_k) it
     * produced. dx/dt is evaluated at every new point right away; the next step starts from it.
     */
    class ExplicitSide
    {
    public:
      using State = Eigen::VectorXd;
      /// dxdt = dx/dt at (x, t).
      using System = std::function<void(const State &x, State &dxdt, double t)>;

      struct Parameters {
        ExplicitMethod method;
        double dt, minimal_dt, maximal_dt, abs_tol, rel_tol;
        bool error_control;
      };

      ExplicitSide(const Parameters &prm, System rhs) : prm(prm), rhs(std::move(rhs)) {}

      /// Start over at (t, x): the history of the stepper is dropped, and the next step is @p dt_start.
      void restart(const double t, const State &x, const double dt_start)
      {
        dt = dt_start;
        // The slope before the trajectory changes: if the flow fails, the trajectory still ends at a complete point.
        State slope(x.size());
        rhs(x, slope, t);
        times.assign(1, t);
        values.assign(1, x);
        slopes.assign(1, std::move(slope));
        using boost::numeric::odeint::make_controlled;
        switch (prm.method) {
        case ExplicitMethod::abm:
          abm.emplace();
          abm_control.emplace(internal::ABMStepControl::Parameters{.enabled = prm.error_control,
                                                                   .aligned = false,
                                                                   .t0 = t,
                                                                   .base_dt = prm.dt,
                                                                   .minimal_dt = prm.minimal_dt,
                                                                   .abs_tol = prm.abs_tol,
                                                                   .rel_tol = prm.rel_tol});
          break;
        case ExplicitMethod::rk45:
          rk45.emplace(make_controlled<stepperChoice<0>::value>(prm.abs_tol, prm.rel_tol));
          break;
        case ExplicitMethod::rk78:
          rk78.emplace(make_controlled<stepperChoice<1>::value>(prm.abs_tol, prm.rel_tol));
          break;
        }
      }

      /// The time of the last point.
      double front() const { return times.back(); }
      /// The size of the next step.
      double step_size() const { return dt; }

      /// One step from the last point, of at most @p max_step; returns its size.
      double step(const double max_step)
      {
        State x = values.back();
        const double t_start = times.back();
        double t = t_start;
        const double h_try = std::min(dt, max_step);
        double h = h_try;
        const auto system = [this](const State &y, State &dydt, const double s) { evaluate_rhs(y, dydt, s); };
        switch (prm.method) {
        case ExplicitMethod::abm:
          abm_control->step(*abm, system, x, t, h, [](double, double, double) {});
          break;
        case ExplicitMethod::rk45:
          rk_step(*rk45, system, x, t, h);
          break;
        case ExplicitMethod::rk78:
          rk_step(*rk78, system, x, t, h);
          break;
        }
        // h is now the step the controller suggests next. A step shortened to max_step keeps the previous size, unless
        // the controller had to shrink the shortened step itself.
        dt = std::min(h_try < dt && h >= h_try ? dt : h, prm.maximal_dt);
        if (!(t > t_start))
          throw std::runtime_error("TimeStepperESDIRK: the explicit step made no progress at t = " +
                                   std::to_string(t_start));
        State slope(x.size());
        rhs(x, slope, t);
        times.push_back(t);
        values.push_back(std::move(x));
        slopes.push_back(std::move(slope));
        return t - t_start;
      }

      /// x(t): cubic Hermite interpolation of the trajectory, beyond its last point the quadratic Taylor polynomial
      /// there.
      void evaluate(State &out, const double t) const
      {
        const std::size_t n = times.size();
        if (t >= times.back()) {
          const double d = t - times.back();
          out = values.back() + d * slopes.back();
          if (n > 1) out += (0.5 * d * d / (times[n - 1] - times[n - 2])) * (slopes[n - 1] - slopes[n - 2]);
          return;
        }
        if (t <= times.front()) {
          out = values.front();
          return;
        }
        const std::size_t k = std::upper_bound(times.begin(), times.end(), t) - times.begin() - 1;
        const double h = times[k + 1] - times[k], x = (t - times[k]) / h, x2 = x * x, x3 = x2 * x;
        out = (2. * x3 - 3. * x2 + 1.) * values[k] + (h * (x3 - 2. * x2 + x)) * slopes[k] +
              (-2. * x3 + 3. * x2) * values[k + 1] + (h * (x3 - x2)) * slopes[k + 1];
      }

      /// Forget the trajectory before t, keeping the last point at or before t and at least two points.
      void forget_before(const double t)
      {
        while (times.size() > 2 && times[1] <= t) {
          times.pop_front();
          values.pop_front();
          slopes.pop_front();
        }
      }

    private:
      // The stepper starts every step with an evaluation at the last point, which is known already.
      void evaluate_rhs(const State &x, State &dxdt, const double t)
      {
        if (t == times.back() && x == values.back())
          dxdt = slopes.back();
        else
          rhs(x, dxdt, t);
      }

      template <typename Controlled, typename SystemType>
      void rk_step(Controlled &rk, const SystemType &system, State &x, double &t, double &h)
      {
        if (prm.error_control) {
          boost::numeric::odeint::failed_step_checker fail_checker;
          while (rk.try_step(system, x, t, h) == boost::numeric::odeint::fail)
            fail_checker();
        } else {
          rk.stepper().do_step(system, x, t, h);
          t += h;
        }
      }

      const Parameters prm;
      const System rhs;
      double dt = 0.;
      std::deque<double> times;
      std::deque<State> values, slopes;

      std::optional<internal::ABMWithErrorEstimate<8>> abm;
      std::optional<internal::ABMStepControl> abm_control;
      std::optional<decltype(boost::numeric::odeint::make_controlled<stepperChoice<0>::value>(1., 1.))> rk45;
      std::optional<decltype(boost::numeric::odeint::make_controlled<stepperChoice<1>::value>(1., 1.))> rk78;
    };
  } // namespace

  template <typename VectorType, typename SparseMatrixType, uint dim, template <typename...> typename LinearSolver>
  void TimeStepperESDIRK_impl<VectorType, SparseMatrixType, dim, LinearSolver>::run_segment(
      AbstractFlowingVariables<NumberType, VectorType> &initial_condition, double start, double stop)
  {
    const Tableau tab = make_tableau(config.get_string("/timestepping/implicit/esdirk_method", "esdirk4"));
    const unsigned int s = tab.stages;
    const double g = tab.gamma;
    const std::vector<double> defect_weights = slope_defect_weights(tab);
    // The defect's share of the error estimate, sum_j (b_j - b_hat_j) w_j.
    double defect_error_weight = 0.;
    for (unsigned int j = 0; j < s; ++j)
      defect_error_weight += (tab.a[s - 1][j] - tab.b_hat[j]) * defect_weights[j];

    const MPI_Comm comm = assembler.get_communicator();
    const auto agreed = [comm](auto &&operation) { run_agreed<VectorType>(comm, operation); };

    const auto n_variables = initial_condition.data().n_blocks() > 1 ? initial_condition.variable_data().size() : 0;
    const bool hybrid = n_variables > 0;
    if (hybrid && !this->m_is_explicit)
      throw std::invalid_argument("TimeStepperESDIRK: the flow has variables, which are integrated by an explicit "
                                  "method; configure it in /timestepping/explicit.");
    const double lead =
        hybrid ? parse_coupling(config.get_string("/timestepping/explicit/coupling", "half_step_ahead")) : 0.;

    // ------------------------------------------------------------------------------------------------------------
    // FE state
    // ------------------------------------------------------------------------------------------------------------

    // u_n and u'_n (zero where unknown, f_n_valid false), the defect of u'_n, the stages of this step and of the last
    // (for the predictor and, with U_prev[0] = u at the start of the last step and Udot[0] its slope, for frames).
    VectorType u_n = initial_condition.spatial_data();
    VectorType f_n, slope_defect;
    bool f_n_valid = false, last_start_slope_valid = false;
    std::vector<VectorType> U(s), Udot(s), U_prev(s);
    std::vector<double> t_prev(s, 0.);
    bool history_valid = false;
    VectorType stage_base, stage_u_dot, newton_residual, stage_predictor, du, error_combination, error_rhs, error,
        frame_state;
    VectorType coupling_state;
    // (Re)size the vectors that are not transferred on a mesh adaptation.
    auto reinit_work_vectors = [&]() {
      for (VectorType *v : {&slope_defect, &stage_base, &stage_u_dot, &newton_residual, &stage_predictor, &du,
                            &error_combination, &error_rhs, &error, &frame_state, &coupling_state})
        v->reinit(u_n);
      for (auto &v : U)
        v.reinit(u_n);
      for (auto &v : Udot)
        v.reinit(u_n);
    };
    reinit_work_vectors();
    f_n.reinit(u_n);
    for (auto &v : U_prev)
      v.reinit(u_n);

    // The model's per-dof absolute tolerances, if it gives any (def::HasAbsTolerances), else abs_tol. They may depend
    // on the state and on t, and are re-read from u_n before every step.
    LocalAbsTolerances<VectorType, SparseMatrixType, dim> local_tol(assembler, impl.abs_tol, impl.rel_tol, 0.);
    assembler.set_time(start);
    const bool local_tol_active = local_tol.init(u_n);
    if (local_tol_active)
      this->log.info("ESDIRK: per-dof absolute tolerances from the model, {:.3e} .. {:.3e}", local_tol.min(),
                     local_tol.max());
    // The weighted RMS norm of the error e between the states a and b, by which steps and Newton iterations are judged.
    const auto error_norm = [&](const VectorType &e, const VectorType &a, const VectorType &b) {
      return internal::weighted_rms(e, a, b, impl.abs_tol, impl.rel_tol, local_tol_active ? &local_tol.get() : nullptr);
    };

    // slope_corrected: slope_defect holds r_n = m(u_n, u'_n) + R(u_n), and the stages correct for it. defect_stale:
    // measure r_n before the next attempt.
    bool slope_corrected = false, defect_stale = true;

    // Replicas of the states handed to the assembler; see SolutionView.
    SolutionView<VectorType> state_view, state_dot_view;

    // ------------------------------------------------------------------------------------------------------------
    // Variables: the explicit side and its coupling to the FE solution
    // ------------------------------------------------------------------------------------------------------------

    // The variables served to the assembler: replicated on every rank (process-local vectors under MPI).
    VectorType variables, variable_eval, variable_residual;
    Eigen::VectorXd variable_point;
    std::optional<ExplicitSide> explicit_side;

    // Accepted FE states the explicit side reads, by Hermite interpolation. Kept at least half an explicit step apart
    // (plus the latest), so that extrapolating from the last ones stays well-conditioned.
    struct Checkpoint {
      double t;
      VectorType u, f;
      bool has_f;
    };
    std::deque<Checkpoint> checkpoints;
    SolutionView<VectorType> coupling_view;

    // The FE state at t, from the checkpoints.
    auto fe_state_at = [&](VectorType &out, const double t) {
      const std::size_t n = checkpoints.size();
      const Checkpoint &last = checkpoints.back();
      if (n == 1) {
        out = last.u;
        if (last.has_f) out.add(t - last.t, last.f);
        return;
      }
      std::size_t a = 0;
      if (t >= last.t) {
        // Extrapolate from the latest interval at least half an explicit step wide.
        a = n - 2;
        while (a > 0 && last.t - checkpoints[a].t < 0.5 * explicit_side->step_size())
          --a;
      } else
        while (a + 2 < n && checkpoints[a + 1].t <= t)
          ++a;
      const Checkpoint &ca = checkpoints[a], &cb = t >= last.t ? last : checkpoints[a + 1];
      hermite(out, t, ca.t, ca.u, ca.has_f ? &ca.f : nullptr, cb.t, cb.u, cb.has_f ? &cb.f : nullptr);
    };

    // dv/dt at (x, t). Under MPI every rank evaluates this from identical inputs, but the model's reductions may still
    // sum in a rank-dependent order. Rank 0's result is broadcast so the ranks stay bitwise identical: the explicit
    // stepper branches on these values, and ranks taking different steps would enter the next collective out of step.
    auto variable_rhs = [&](const Eigen::VectorXd &x, Eigen::VectorXd &dxdt, const double t) {
      CalcDtTimer calc_timer;
      fe_state_at(coupling_state, t);
      coupling_view.refresh(coupling_state);
      eigen_to_dealii(x, variable_eval);
      agreed([&]() {
        variable_residual = 0;
        assembler.set_time(t);
        assembler.residual_variables(variable_residual, variable_eval, coupling_view.get());
      });
      dealii_to_eigen(variable_residual, dxdt);
      dxdt *= -1;
      if constexpr (is_distributed_la<VectorType>)
        MPI::bcast(comm, dxdt.data(), static_cast<size_t>(dxdt.size()) * sizeof(double), /*root=*/0);
      if (!dxdt.allFinite())
        throw std::runtime_error("TimeStepperESDIRK: the variables' right-hand side is not finite at t = " +
                                 std::to_string(t));
      this->log.progress({.topic = progress_topics::explicit_residual,
                          .time = t,
                          .duration_ms = calc_timer.lap(),
                          .minimum_verbosity = 1});
    };

    auto reinit_views = [&]() {
      assembler.reinit_solution_view(state_view);
      assembler.reinit_solution_view(state_dot_view);
      if (hybrid) assembler.reinit_solution_view(coupling_view);
    };
    reinit_views();
    if (hybrid) {
      SolutionView<VectorType> initial_variables_view;
      internal::reinit_variables_view(initial_variables_view, n_variables, comm);
      initial_variables_view.refresh(initial_condition.variable_data());
      variables = initial_variables_view.get();
      variable_eval = variables;
      variable_residual = variables;
      checkpoints.push_back({start, u_n, VectorType(), false});
      explicit_side.emplace(ExplicitSide::Parameters{.method = parse_explicit_method(
                                                         config.get_string("/timestepping/explicit/method", "abm")),
                                                     .dt = expl.dt,
                                                     .minimal_dt = expl.minimal_dt,
                                                     .maximal_dt = expl.maximal_dt,
                                                     .abs_tol = expl.abs_tol,
                                                     .rel_tol = expl.rel_tol,
                                                     .error_control = expl.error_control},
                            variable_rhs);
      dealii_to_eigen(variables, variable_point);
      explicit_side->restart(start, variable_point, expl.dt);
    }

    // The variables at t, for the assembler.
    auto serve_variables = [&](const double t) {
      if (!hybrid) return;
      explicit_side->evaluate(variable_point, t);
      eigen_to_dealii(variable_point, variables);
    };
    auto log_explicit_step = [&](const double dt) {
      this->log.progress(
          ProgressEvent{.topic = progress_topics::explicit_step, .time = explicit_side->front(), .minimum_verbosity = 2}
              .field("dt", dt));
    };
    // Explicit steps while they end at most `lead` steps past the accepted FE solution at t_acc, and not past stop.
    auto advance_explicit = [&](const double t_acc) {
      const double slack = 1e-12 * std::max(1., std::abs(t_acc));
      while (explicit_side->front() + (1. - lead) * explicit_side->step_size() <= t_acc + slack &&
             stop - explicit_side->front() > 1e-10 * explicit_side->step_size()) {
        log_explicit_step(explicit_side->step(stop - explicit_side->front()));
      }
    };
    // Explicit steps up to t, the last one shortened to end at t.
    auto advance_explicit_to = [&](const double t) {
      while (t - explicit_side->front() > 1e-10 * explicit_side->step_size()) {
        log_explicit_step(explicit_side->step(t - explicit_side->front()));
      }
    };
    // Store the accepted FE state at t; the latest checkpoint is dropped if it is less than half an explicit step
    // after the one before.
    auto push_checkpoint = [&](const double t, const VectorType &u, const VectorType *f) {
      const std::size_t n = checkpoints.size();
      if (n >= 2 && checkpoints[n - 1].t - checkpoints[n - 2].t < 0.5 * explicit_side->step_size())
        checkpoints.pop_back();
      checkpoints.push_back({t, u, f ? *f : VectorType(), f != nullptr});
    };
    // Drop what no later explicit step or frame reads: the checkpoints before the last one at or before the explicit
    // side's last point (but not the three latest, for extrapolation), and the explicit trajectory before t_n.
    auto forget_history = [&](const double t_n) {
      while (checkpoints.size() > 3 && checkpoints[1].t <= explicit_side->front())
        checkpoints.pop_front();
      explicit_side->forget_before(t_n);
    };

    // ------------------------------------------------------------------------------------------------------------
    // Assembly and Newton
    // ------------------------------------------------------------------------------------------------------------

    TC_PI tc(*this, tab.estimate_order, start, stop, impl.dt, impl.minimal_dt, impl.maximal_dt);
    // A dead band would keep the Newton matrix valid for longer, but rescaling it is cheap, and keeping a step the
    // controller wants to shrink only leads to rejected steps.
    tc.set_dead_band(1., 1.);

    // The Newton matrix A = M + g h_A J with M = dm/du' and J = dR/du + dm/du, and M alone, from which A is rescaled to
    // a new step size.
    SparseMatrixType A, M;
    auto reinit_matrices = [&]() {
      assembler.reinit_matrix(A);
      assembler.reinit_matrix(M);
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

    // m(u, u_dot) weight_mass + R(u) weight, added to res.
    auto add_residual = [&](VectorType &res, const VectorType &u, const double weight, const VectorType &u_dot,
                            const double weight_mass) {
      state_view.refresh(u);
      state_dot_view.refresh(u_dot);
      agreed(
          [&]() { assembler.residual(res, state_view.get(), weight, state_dot_view.get(), weight_mass, variables); });
    };

    // Factorize A, which belongs to the step size dt and to stage `stage` at t_stage. Every change of A goes through
    // here: a direct solver may keep its factorization until init().
    auto factorize = [&](const unsigned int stage, const double t_stage, const double dt) {
      matrix_valid = false;
      const auto build_diagnostics = this->jacobian_diagnostics_state.make_build(
          this->next_jacobian_build_id++, ImplicitTimestepperKind::esdirk, stage, dt, 1., g * dt, g * dt);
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
        agreed([&]() {
          linSolver.init(A);
          factorize_with_diagnostics(linSolver, A, factorization_diagnostics, jacobian_diagnostics_enabled);
        });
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
      stage_u_dot.equ(1. / (g * dt), u);
      stage_u_dot.add(-1. / (g * dt), stage_base);
    };
    auto assemble_matrix = [&](const VectorType &u, const unsigned int stage, const double t_stage, const double dt) {
      matrix_valid = false;
      rebuild_matrix = true;
      assembler.set_time(t_stage);
      set_u_dot(u, dt);
      state_view.refresh(u);
      state_dot_view.refresh(stage_u_dot);
      agreed([&]() {
        A = 0;
        assembler.jacobian(A, state_view.get(), g * dt, state_dot_view.get(), 1., g * dt, variables);
      });
      // When the extractors move to another cell, jacobian() rebuilds the sparsity pattern in place and reinitializes
      // A with it; M still has storage for the old one.
      assembler.reinit_matrix(M);
      agreed([&]() { assembler.jacobian_mass(M, state_view.get(), state_dot_view.get(), 1., 0.); });
      this->log.progress(
          ProgressEvent{.topic = progress_topics::jacobian, .time = t_stage, .minimum_verbosity = 2}.field("stage",
                                                                                                           stage));
      factorize(stage, t_stage, dt);
      matrix_current = true;
      rebuild_matrix = false;
    };
    // A = M + g h_A J  ->  M + g h J
    auto rescale_matrix = [&](const double dt) {
      const double ratio = dt / dt_A;
      A *= ratio;
      A.add(1. - ratio, M);
    };

    // Solve g h [m(u, u') + R(u) + w_i r_n] = 0 at t_stage, u' = (u - stage_base) / (g h); u is the predictor on
    // entry, a copy of which is in stage_predictor. stage_defect_weight = g h w_i if the stages correct for the defect
    // r_n, else 0.
    double stage_defect_weight = 0.;
    double max_rate = 0.;
    auto newton = [&](VectorType &u, const double t_stage, const double dt) {
      max_rate = 0.;
      double previous_norm = 0.;
      for (unsigned int it = 0; it < newton_max_iterations; ++it) {
        assembler.set_time(t_stage);
        set_u_dot(u, dt);
        newton_residual = 0;
        if (stage_defect_weight != 0.) newton_residual.add(stage_defect_weight, slope_defect);
        add_residual(newton_residual, u, g * dt, stage_u_dot, g * dt);
        const double residual_norm = newton_residual.l2_norm();
        // Non-finite at the predictor: the step is too long. After an update: Newton diverged.
        if (!std::isfinite(residual_norm)) return it == 0 ? NewtonResult::invalid_predictor : NewtonResult::failed;
        du = 0;
        // An iterative solver needs only a few digits of the update; Newton iterates anyway.
        agreed([&]() { linSolver.solve(newton_residual, du, std::max(impl.abs_tol, 1e-3 * residual_norm)); });
        u.add(-1., du);
        const double norm = error_norm(du, stage_predictor, u);
        if (!std::isfinite(norm)) return NewtonResult::failed;
        if (it == 0) {
          if (norm <= 0.1 * tab.newton_tolerance) return NewtonResult::converged;
          if (carried_rate >= 0. && carried_rate_uses < max_carried_rate_uses) {
            ++carried_rate_uses;
            const double rate = std::min(carried_rate_safety * carried_rate, newton_divergence_rate);
            if (rate / (1. - rate) * norm <= tab.newton_tolerance) return NewtonResult::converged;
          }
        } else {
          const double rate = norm / previous_norm;
          max_rate = std::max(max_rate, rate);
          carried_rate = max_rate;
          carried_rate_uses = 0;
          if (rate >= newton_divergence_rate) break;
          if (rate / (1. - rate) * norm <= tab.newton_tolerance) return NewtonResult::converged;
          // Give up early if the remaining iterations cannot reach the tolerance at this rate.
          if (std::pow(rate, newton_max_iterations - 1 - it) / (1. - rate) * norm > tab.newton_tolerance) break;
        }
        previous_norm = norm;
      }
      return ignore_nonconv ? NewtonResult::converged : NewtonResult::failed;
    };
    auto solve_stage = [&](VectorType &u, const unsigned int stage, const double t_stage, const double dt) {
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
        throw std::runtime_error("TimeStepperESDIRK: Newton failed in stage " + std::to_string(stage) +
                                 (result == NewtonResult::invalid_predictor ? " (non-finite residual)" : ""));
      }
      if (max_rate > rebuild_rate) rebuild_matrix = true;
    };

    // Predictor for stage i: the polynomial through up to predictor_degree + 1 of the known solution values (stages of
    // the last step, u_n, earlier stages of this step), extrapolated to the stage time. Of all subsets of that size,
    // the one is taken that keeps both the amplification of errors in the values (sum of |Lagrange weights|) and the
    // interpolation error factor (product of the distances to the nodes, in units of h) small.
    std::vector<std::pair<double, const VectorType *>> points;
    std::vector<unsigned int> subset, best_subset;
    auto predict = [&](VectorType &out, const unsigned int i, const double t, const double dt) {
      const double tau = t + tab.c[i] * dt;
      points.clear();
      const auto add_point = [&](const double t_point, const VectorType &u) {
        for (const auto &p : points)
          if (std::abs(p.first - t_point) < 1e-8 * dt) return;
        points.emplace_back(t_point, &u);
      };
      if (history_valid)
        // The last stage of the last step is u_n.
        for (unsigned int j = 0; j + 1 < s; ++j)
          add_point(t_prev[j], U_prev[j]);
      add_point(t, u_n);
      for (unsigned int j = 1; j < i; ++j)
        add_point(t + tab.c[j] * dt, U[j]);

      const unsigned int n = points.size(), k = std::min(n, predictor_degree + 1);
      const auto weight = [&](const std::vector<unsigned int> &nodes, const unsigned int a) {
        double l = 1.;
        for (const unsigned int b : nodes)
          if (b != nodes[a]) l *= (tau - points[b].first) / (points[nodes[a]].first - points[b].first);
        return l;
      };
      subset.resize(k);
      for (unsigned int j = 0; j < k; ++j)
        subset[j] = j;
      double best_score = std::numeric_limits<double>::infinity();
      while (true) {
        double amplification = 0., distances = 1.;
        for (unsigned int a = 0; a < k; ++a) {
          amplification += std::abs(weight(subset, a));
          distances *= std::abs(tau - points[subset[a]].first) / dt;
        }
        if (amplification + distances < best_score) {
          best_score = amplification + distances;
          best_subset = subset;
        }
        // The next subset in lexicographic order.
        int p = int(k) - 1;
        while (p >= 0 && subset[p] == n - k + p)
          --p;
        if (p < 0) break;
        ++subset[p];
        for (unsigned int q = p + 1; q < k; ++q)
          subset[q] = subset[q - 1] + 1;
      }
      out = 0;
      for (unsigned int a = 0; a < k; ++a)
        out.add(weight(best_subset, a), *points[best_subset[a]].second);
    };

    // ------------------------------------------------------------------------------------------------------------
    // Steps
    // ------------------------------------------------------------------------------------------------------------

    auto attempt_step = [&](const double t, const double dt) {
      error_estimate = std::numeric_limits<double>::infinity();
      matrix_current = false;
      if (local_tol_active) {
        assembler.set_time(t);
        local_tol.init(u_n);
      }
      if (defect_stale) {
        serve_variables(t);
        assembler.set_time(t);
        slope_defect = 0;
        add_residual(slope_defect, u_n, 1., f_n, 1.);
        slope_corrected = true;
        defect_stale = false;
      }

      U[0] = u_n;
      Udot[0] = f_n;
      for (unsigned int i = 1; i < s; ++i) {
        const double t_stage = t + tab.c[i] * dt;
        stage_base = u_n;
        for (unsigned int j = 0; j < i; ++j)
          if (tab.a[i][j] != 0.) stage_base.add(dt * tab.a[i][j], Udot[j]);
        predict(U[i], i, t, dt);
        stage_defect_weight = slope_corrected ? g * dt * defect_weights[i] : 0.;
        serve_variables(t_stage);
        if (i == 1) {
          if (rebuild_matrix || !matrix_valid)
            assemble_matrix(U[i], i, t_stage, dt);
          else if (std::abs(dt / dt_A - 1.) > refactorize_step_change) {
            rescale_matrix(dt);
            factorize(i, t_stage, dt);
          }
        }
        solve_stage(U[i], i, t_stage, dt);
        set_u_dot(U[i], dt);
        Udot[i] = stage_u_dot;
      }

      // Local error estimate h sum_j (b_j - b_hat_j) U'_j, filtered by the Newton matrix; the defect correction shifts
      // M U'_j by w_j r_n.
      error_combination = 0;
      for (unsigned int j = 0; j < s; ++j)
        if (tab.a[s - 1][j] != tab.b_hat[j]) error_combination.add(dt * (tab.a[s - 1][j] - tab.b_hat[j]), Udot[j]);
      matrix_vmult(M, error_rhs, error_combination);
      if (slope_corrected && defect_error_weight != 0.) error_rhs.add(dt * defect_error_weight, slope_defect);
      error = 0;
      // The estimate needs only a few digits.
      const double error_rhs_norm = error_rhs.l2_norm();
      agreed([&]() { linSolver.solve(error_rhs, error, std::max(impl.abs_tol, 1e-3 * error_rhs_norm)); });
      error_estimate = error_norm(error, u_n, U[s - 1]);
      if (!std::isfinite(error_estimate)) error_estimate = std::numeric_limits<double>::infinity();
      if (error_estimate > 1. && dt > impl.minimal_dt * (1. + 1e-10))
        throw internal::StepRejected("TimeStepperESDIRK: local error estimate " + std::to_string(error_estimate) +
                                     " > 1");

      // Accepted.
      last_start_slope_valid = f_n_valid;
      for (unsigned int j = 0; j < s; ++j) {
        U_prev[j].swap(U[j]);
        t_prev[j] = t + tab.c[j] * dt;
      }
      history_valid = true;
      u_n = U_prev[s - 1];
      f_n = Udot[s - 1];
      f_n_valid = true;
      slope_corrected = false;
    };

    // A frame at t with the variables currently served.
    auto save_frame = [&](const double t, const VectorType &u) {
      assembler.set_time(t);
      state_view.refresh(u);
      data_out.write_frame(t, [&](auto &frame) { assembler.attach_data_output(frame, state_view.get(), variables); });
    };
    internal::OutputGrid output_grid(start, output_dt);
    // Frames beyond the explicit side's last point wait until it has passed them, so that they read interpolated
    // variables without an extra evaluation of the variables' flow (cutting an explicit step short at an output time
    // would cost evaluations and, for ABM, the Adams history).
    struct PendingFrame {
      double t;
      VectorType u;
    };
    std::deque<PendingFrame> pending_frames;
    // Write the pending frames the explicit side has passed; with `all` also the others, with extrapolated variables.
    auto write_pending_frames = [&](const bool all) {
      while (!pending_frames.empty() && (all || pending_frames.front().t <= explicit_side->front())) {
        serve_variables(pending_frames.front().t);
        save_frame(pending_frames.front().t, pending_frames.front().u);
        pending_frames.pop_front();
      }
    };

    // After an accepted step to t_n: the explicit side follows, frames up to t_n are written, and the model may ask
    // for a restart.
    auto after_step = [&](const double t_n) {
      const double front_before = hybrid ? explicit_side->front() : 0.;
      if (hybrid) {
        push_checkpoint(t_n, u_n, &f_n);
        advance_explicit(t_n);
      }
      output_grid.advance_to(t_n, [&](const double t_out) {
        hermite(frame_state, t_out, t_prev[0], U_prev[0], last_start_slope_valid ? &Udot[0] : nullptr, t_n, u_n, &f_n);
        if (hybrid)
          pending_frames.push_back({t_out, frame_state});
        else
          save_frame(t_out, frame_state);
      });
      if (hybrid) {
        write_pending_frames(false);
        // The variables at t_n were extrapolated, and the explicit side moved: they changed, and with them the
        // defect of u'_n.
        if (t_n > front_before && explicit_side->front() != front_before) defect_stale = true;
      }

      if (assembler.requests_restarts()) {
        // needs_restart may switch the model's flow, which the frames up to t_n must not see.
        if (hybrid) write_pending_frames(true);
        serve_variables(t_n);
        state_view.refresh(u_n);
        bool restart = false;
        agreed([&]() { restart = assembler.needs_restart(t_n, state_view.get(), variables); });
        if constexpr (is_distributed_la<VectorType>) restart = MPI::any_of(comm, restart);
        if (restart) {
          this->log.info("Restarting the time integration at t = {:.6f} on the model's request", t_n);
          // The model has switched its flow in needs_restart: u'_n and everything derived from the old flow is
          // dropped.
          f_n = 0;
          f_n_valid = false;
          history_valid = false;
          slope_corrected = false;
          defect_stale = true;
          rebuild_matrix = true;
          if (hybrid) {
            // With error control, the explicit side starts with a small step, so that its first step does not cross
            // the transient that usually follows a restart in one go.
            checkpoints.assign(1, {t_n, u_n, VectorType(), false});
            explicit_side->evaluate(variable_point, t_n);
            explicit_side->restart(t_n, variable_point,
                                   expl.error_control ? std::max(expl.dt / 8., expl.minimal_dt) : expl.dt);
          }
        }
      }
      if (hybrid) forget_history(t_n);
    };

    // A mesh adaptation before the step at t; the FE states that later steps read are transferred.
    auto adapt = [&](const double t) {
      assembler.set_time(t);
      std::vector<VectorType *> also_transfer{&f_n};
      if (history_valid)
        for (auto &v : U_prev)
          also_transfer.push_back(&v);
      for (auto &checkpoint : checkpoints) {
        also_transfer.push_back(&checkpoint.u);
        if (checkpoint.has_f) also_transfer.push_back(&checkpoint.f);
      }
      for (auto &frame : pending_frames)
        also_transfer.push_back(&frame.u);
      if (!adaptor.adapt_at(t, u_n, also_transfer)) return;
      if (!history_valid)
        for (auto &v : U_prev)
          v.reinit(u_n);
      reinit_work_vectors();
      reinit_views();
      reinit_matrices();
      matrix_valid = false;
      rebuild_matrix = true;
      slope_corrected = false;
      defect_stale = true;
    };

    // ------------------------------------------------------------------------------------------------------------
    // The time loop
    // ------------------------------------------------------------------------------------------------------------

    try {
      serve_variables(start);
      save_frame(start, u_n);
      while (!tc.finished()) {
        adapt(tc.get_t());
        this->log.progress({.topic = progress_topics::timestep, .time = tc.get_t(), .minimum_verbosity = 1});
        const double t_before_attempt = tc.get_t();
        const double attempted_h = tc.get_dt();
        tc.advance(attempt_step);
        const bool accepted = tc.get_t() > t_before_attempt;
        this->jacobian_diagnostics_state.finish_attempt(accepted, attempted_h);
        if (accepted)
          after_step(tc.get_t());
        else if (!slope_corrected)
          // u'_n is read off the last stage, so an under-converged stage leaves it inconsistent with u_n, which can
          // fail every retry whatever its step size.
          defect_stale = true;
      }
      if (hybrid) {
        advance_explicit_to(stop);
        write_pending_frames(true);
      }
      serve_variables(stop);
      output_grid.finish(stop, [&](const double t) { save_frame(t, u_n); });
    } catch (const std::exception &e) {
      this->log.error("Timestepping failed: {}", e.what());
      // Without evaluating the variables' flow, which may be what failed.
      this->finalize_output_after_failure([&]() {
        if (hybrid) write_pending_frames(true);
        serve_variables(tc.get_t());
        save_frame(tc.get_t(), u_n);
      });
      throw;
    }

    initial_condition.spatial_data() = u_n;
    initial_condition.data().collect_sizes();
    if (hybrid) internal::assign_owned(initial_condition.variable_data(), variables);
    this->drain_output();
  }

} // namespace DiFfRG

// Serial instantiations; DefaultLinearSolver needs its own, see default_linear_solver.hh.
#define DIFFRG_INSTANTIATE_ESDIRK(MATRIX, SOLVER)                                                                      \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::Vector<double>, MATRIX, 1, SOLVER>;                            \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::Vector<double>, MATRIX, 2, SOLVER>;                            \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::Vector<double>, MATRIX, 3, SOLVER>;

DIFFRG_INSTANTIATE_ESDIRK(dealii::SparseMatrix<double>, DiFfRG::UMFPack)
DIFFRG_INSTANTIATE_ESDIRK(dealii::BlockSparseMatrix<double>, DiFfRG::UMFPack)
DIFFRG_INSTANTIATE_ESDIRK(dealii::SparseMatrix<double>, DiFfRG::GMRES)
DIFFRG_INSTANTIATE_ESDIRK(dealii::BlockSparseMatrix<double>, DiFfRG::GMRES)
DIFFRG_INSTANTIATE_ESDIRK(dealii::SparseMatrix<double>, DiFfRG::DefaultLinearSolver)
DIFFRG_INSTANTIATE_ESDIRK(dealii::BlockSparseMatrix<double>, DiFfRG::DefaultLinearSolver)
#undef DIFFRG_INSTANTIATE_ESDIRK

// Distributed (PETSc) instantiations: an MPI build's default mesh is partitioned and selects these.
#ifdef DEAL_II_WITH_PETSC
#define DIFFRG_INSTANTIATE_ESDIRK_PETSC(SOLVER)                                                                        \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::PETScWrappers::MPI::Vector,                                    \
                                                dealii::PETScWrappers::MPI::SparseMatrix, 1, SOLVER>;                  \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::PETScWrappers::MPI::Vector,                                    \
                                                dealii::PETScWrappers::MPI::SparseMatrix, 2, SOLVER>;                  \
  template class DiFfRG::TimeStepperESDIRK_impl<dealii::PETScWrappers::MPI::Vector,                                    \
                                                dealii::PETScWrappers::MPI::SparseMatrix, 3, SOLVER>;

DIFFRG_INSTANTIATE_ESDIRK_PETSC(DiFfRG::DefaultLinearSolver)
DIFFRG_INSTANTIATE_ESDIRK_PETSC(DiFfRG::PETScKrylov)
#ifdef DEAL_II_PETSC_WITH_MUMPS
DIFFRG_INSTANTIATE_ESDIRK_PETSC(DiFfRG::PETScDirect)
#endif
#undef DIFFRG_INSTANTIATE_ESDIRK_PETSC
#endif
