#pragma once

// standard library
#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// external libraries
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/matrix_tools.h>

// DiFfRG
#include <DiFfRG/common/configuration_helper.hh>
#include <DiFfRG/common/kokkos.hh>
#include <DiFfRG/common/mpi.hh>
#include <DiFfRG/discretization/common/abstract_assembler.hh>
#include <DiFfRG/discretization/common/affine_constraint_metadata.hh>
#include <DiFfRG/discretization/common/eom.hh>
#include <DiFfRG/discretization/common/la_policy.hh>
#include <DiFfRG/discretization/common/phase_times.hh>
#include <DiFfRG/discretization/common/solution_sample.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/model/model.hh>

namespace DiFfRG
{
  namespace internal
  {
    template <typename T> struct MemberClass;
    template <typename R, typename C, typename... A> struct MemberClass<R (C::*)(A...) const> {
      using type = C;
    };
    template <typename T> inline constexpr bool is_abstract_model = false;
    template <typename M, typename C> inline constexpr bool is_abstract_model<def::AbstractModel<M, C>> = true;

    /// Whether @p Model inherits def::AbstractModel's EoM, (u_0, 0, ..., 0), rather than declaring its own.
    template <typename Model, int dim, typename Values>
    concept UsesDefaultEoM = requires { &Model::template EoM<dim, Values>; } &&
                             is_abstract_model<typename MemberClass<decltype(&Model::template EoM<dim, Values>)>::type>;

    /**
     * @brief A solution vector, and optionally its time derivative, with the constraints applied: hanging-node
     * values from their masters, and the model's affine constraints. The timesteppers do not apply them, so the
     * constrained entries of their vectors are stale, and the assemblers read this instead.
     *
     * Applying the constraints is affine, D(x) = C x + g, so the time derivative is D(u + u_dot) - D(u) = C u_dot.
     * Without constraints nothing is copied.
     */
    template <typename VectorType> class ConstrainedSolution
    {
    public:
      template <typename Constraints>
      ConstrainedSolution(const Constraints &constraints, const VectorType &u) : u_ptr(&u)
      {
        if (constraints.n_constraints() == 0) return;
        u_copy.emplace(u);
        constraints.distribute(*u_copy);
        u_ptr = &*u_copy;
      }
      template <typename Constraints>
      ConstrainedSolution(const Constraints &constraints, const VectorType &u, const VectorType &u_dot)
          : ConstrainedSolution(constraints, u)
      {
        u_dot_ptr = &u_dot;
        if (!u_copy) return;
        u_dot_copy.emplace(u);
        *u_dot_copy += u_dot;
        constraints.distribute(*u_dot_copy);
        *u_dot_copy -= *u_copy;
        u_dot_ptr = &*u_dot_copy;
      }
      ConstrainedSolution(const ConstrainedSolution &) = delete;
      ConstrainedSolution &operator=(const ConstrainedSolution &) = delete;

      const VectorType &u() const { return *u_ptr; }
      const VectorType &u_dot() const { return *u_dot_ptr; }

    private:
      std::optional<VectorType> u_copy, u_dot_copy;
      const VectorType *u_ptr = nullptr, *u_dot_ptr = nullptr;
    };

    /**
     * @brief What every assembler (CG, DG, LDG, KT) does the same way: the EoM search, the extractors and their
     * jacobian, the readouts, the variables' residual, the constraints, the mass matrix, the linear-algebra setup
     * and the timings.
     *
     * The assemblers differ in how they evaluate the solution at a single point, which they provide (CRTP):
     *  - `evaluate_at(x, cell, solution)`: the solution and its derivatives at @p x in
     *    @p cell; for extract_with_jacobian(), the returned object also provides
     *    `fe_values` (an FEValues at the point);
     *  - `solution_tie(evaluation, extractors, variables)`: the named tuple the model's extract() and readouts see.
     *
     * They may shadow
     *  - `prepare_point_evaluation(solution)`, called before any evaluate_at() of extract() and readouts() (LDG
     *    builds its levels there);
     *  - `extractor_sample(solution)`, the SolutionSample handed to a model's extractor_point;
     *  - `evaluate_extractors_at(x, cell, solution)`, the evaluation the extractors are computed from (by default
     *    evaluate_at(); KT replaces its cell-wise reconstruction by one that is smooth in @p x);
     *  - `extractors_see_derivatives`: whether extract_with_jacobian() also differentiates by the derivatives and
     *    hessians, i.e. whether the tuple's slots 1 and 2 are those (not for LDG, where they are levels).
     *
     * Derived is the class that provides these, which for CG and DG is FEMAssembler, not the assembler itself.
     */
    template <typename Derived, typename Discretization_, typename Model_>
    class AssemblerCore : public AbstractAssembler<typename Discretization_::VectorType,
                                                   typename Discretization_::SparseMatrixType, Discretization_::dim>
    {
      using AbstractBase = AbstractAssembler<typename Discretization_::VectorType,
                                             typename Discretization_::SparseMatrixType, Discretization_::dim>;

    public:
      using Discretization = Discretization_;
      using Model = Model_;
      using NumberType = typename Discretization::NumberType;
      using VectorType = typename Discretization::VectorType;
      using SparseMatrixType = typename Discretization::SparseMatrixType;
      /// What the model sees the variables as; the public entry points convert to it.
      using VariablesVector = internal::VariablesVector<VectorType>;
      using Components = typename Discretization::Components;
      static constexpr uint dim = Discretization::dim;
      using Extractors = std::array<NumberType, Components::count_extractors()>;
      using CellIterator = typename dealii::DoFHandler<dim>::cell_iterator;
      using PhaseTimes = AssemblyPhaseTimes;

      /// @param component the name of the assembler in its summary().
      AssemblerCore(Discretization &discretization, Model &model, const ConfigTree &config,
                    const std::string_view component)
          : discretization(discretization), model(model), fe(discretization.get_fe()),
            dof_handler(discretization.get_dof_handler()), mapping(discretization.get_mapping()), EoM_cell(no_cell()),
            old_extractor_cell(no_cell()), EoM_config(Config::EoMConfig(config)), component(component)
      {
      }

      const auto &get_discretization() const { return discretization; }
      auto &get_discretization() { return discretization; }
      const Model &get_model() const { return model; }

      virtual void set_time(double t) override
      {
        model.set_time(t);
        time = t;
      }

      virtual MPI_Comm get_communicator() const override { return discretization.get_communicator(); }

      virtual void reinit_vector(VectorType &vec) const override
      {
        reinit_la_vector(vec, discretization.get_locally_owned_dofs(), discretization.get_communicator());
      }

      virtual void reinit_matrix(SparseMatrixType &matrix) const override
      {
        reinit_la_matrix(matrix, sparsity_pattern_jacobian, discretization.get_locally_owned_dofs(),
                         discretization.get_communicator());
      }

      virtual void reinit_solution_view(SolutionView<VectorType> &view) const override
      {
        view.reinit(discretization.get_locally_owned_dofs(), discretization.get_locally_relevant_dofs(),
                    discretization.get_communicator());
      }

      virtual const get_type::SparsityPattern<SparseMatrixType> &get_sparsity_pattern_jacobian() const override
      {
        return sparsity_pattern_jacobian;
      }
      virtual const SparseMatrixType &get_mass_matrix() const override { return mass_matrix; }

      virtual IndexSet get_differential_indices() const override
      {
        ComponentMask component_mask(model.template differential_components<dim>());
        IndexSet differential = DoFTools::extract_dofs(dof_handler, component_mask);
        // A constrained dof (hanging node, model affine constraint) has an empty residual row: its value is fixed by
        // the constraints, not by an equation, see constrained().
        IndexSet constrained_dofs(dof_handler.n_dofs());
        for (const auto &line : discretization.get_constraints().get_lines())
          constrained_dofs.add_index(line.index);
        differential.subtract_set(constrained_dofs);
        // Restricted to owned rows under the distributed policy: deal.II writes every index of this set into a
        // distributed vector and compresses with VectorOperation::insert, so an unrestricted set has every rank
        // inserting into every entry.
        return restrict_to_owned<VectorType>(differential, discretization.get_locally_owned_dofs());
      }

      virtual SnapshotSpatialState capture_snapshot_state(const VectorType &spatial_replica) const override
      {
        return capture_cellwise_state(dof_handler, spatial_replica);
      }

      virtual void restore_snapshot_state(const SnapshotSpatialState &state, VectorType &spatial) override
      {
        forget_time_cache();
        restore_spatial_state(state, discretization, *this, spatial);
      }

      virtual void save_model_state(ModelState &state) const override
      {
        DiFfRG::internal::save_model_state(model, state);
      }

      virtual bool load_model_state(const ModelState &state) override
      {
        forget_time_cache();
        return DiFfRG::internal::load_model_state(model, state);
      }

      /// The model's needs_restart at the EoM of @p solution, if it defines one; see DiFfRG::HasNeedsRestart.
      virtual bool needs_restart([[maybe_unused]] const double t, [[maybe_unused]] const VectorType &solution,
                                 [[maybe_unused]] const VectorType &variables) const override
      {
        if constexpr (HasNeedsRestart<Model, dim, NumberType>) {
          const LocalVariables<VectorType> v(variables);
          auto cell = EoM_cell;
          const auto EoM = locate_EoM(cell, solution, model_EoM(v.get()), [&](const auto &p, const auto &values) {
                             return model.EoM_postprocess(p, values);
                           }).point;
          derived().prepare_point_evaluation(solution);
          const bool restart =
              model.template needs_restart<dim, NumberType>(t, EoM, derived().extractor_sample(solution));
          // The model may have changed its state for the restart at this same time.
          if (restart) forget_time_cache();
          return restart;
        } else
          return false;
      }

      virtual bool requests_restarts() const override { return HasNeedsRestart<Model, dim, NumberType>; }

      using AbstractBase::attach_data_output;
      /// The FE functions, their time derivatives and residuals (when given), and the model's readouts.
      virtual void attach_data_output(OutputFrame<dim, VectorType> &data_out, const VectorType &solution,
                                      const VectorType &variables, const VectorType &dt_solution = VectorType(),
                                      const VectorType &residual = VectorType()) override
      {
        const auto names = Components::FEFunction_Descriptor::get_names_vector();
        std::vector<std::string> names_dot, names_residual;
        for (const auto &name : names) {
          names_dot.push_back(name + "_dot");
          names_residual.push_back(name + "_residual");
        }
        const auto state = dt_solution.size() > 0 ? constrained(solution, dt_solution) : constrained(solution);
        const VectorType &u = state.u();
        auto fe_out = data_out.fields();
        fe_out.attach(dof_handler, u, names);
        if (dt_solution.size() > 0) fe_out.attach(dof_handler, state.u_dot(), names_dot);
        if (residual.size() > 0) fe_out.attach(dof_handler, residual, names_residual);

        readouts(data_out, u, LocalVariables<VectorType>(variables).get());
      }

      /// The model's dt_variables, with the extractors at the EoM.
      virtual void residual_variables(VectorType &residual, const VectorType &variables,
                                      const VectorType &spatial_solution) override
      {
        Timer timer;
        const LocalVariables<VectorType> v(variables);
        Extractors extracted{};
        if constexpr (Components::count_extractors() > 0)
          extract(extracted, constrained(spatial_solution).u(), v.get(), true, false, false);
        compute_variables_into(residual, [&](VariablesVector &r) {
          model.dt_variables(r, v_tie(v.get(), std::as_const(extracted)));
          // Before r is read: map() calls the model left pending write into it.
          Kokkos::fence();
        });
        timings_variable_residual.push_back(timer.wall_time());
      }

      virtual void jacobian_variables(FullMatrix<NumberType> &jacobian, const VectorType &variables,
                                      const VectorType &spatial_solution) override
      {
        Timer timer;
        const LocalVariables<VectorType> v(variables);
        Extractors extracted{};
        if constexpr (Components::count_extractors() > 0)
          extract(extracted, constrained(spatial_solution).u(), v.get(), true, false, false);
        model.template jacobian_variables<0>(jacobian, v_tie(v.get(), std::as_const(extracted)));
        Kokkos::fence();
        timings_variable_jacobian.push_back(timer.wall_time());
      }

      const PhaseTimes &residual_phase_times() const { return residual_times; }
      const PhaseTimes &jacobian_phase_times() const { return jacobian_times; }
      void reset_phase_times() { residual_times = jacobian_times = PhaseTimes{}; }

      SummaryEvent summary() const override
      {
        SummaryEvent result{.component = component};
        result.timing("reinit", average(timings_reinit) * 1000, timings_reinit.size())
            .timing("residual", average(timings_residual) * 1000, timings_residual.size())
            .timing("jac", average(timings_jacobian) * 1000, timings_jacobian.size());
        if (jacobian_times.calls > 0)
          result.timing("jac eval", jacobian_times.evaluate / jacobian_times.calls * 1000, jacobian_times.calls);
        return result;
      }

      double average_time_reinit() const { return average(timings_reinit); }
      uint num_reinits() const { return timings_reinit.size(); }
      double average_time_residual_assembly() const { return average(timings_residual); }
      uint num_residuals() const { return timings_residual.size(); }
      double average_time_jacobian_assembly() const { return average(timings_jacobian); }
      uint num_jacobians() const { return timings_jacobian.size(); }
      double average_time_variable_residual_assembly() const { return average(timings_variable_residual); }
      uint num_variable_residuals() const { return timings_variable_residual.size(); }
      double average_time_variable_jacobian_assembly() const { return average(timings_variable_jacobian); }
      uint num_variable_jacobians() const { return timings_variable_jacobian.size(); }

      /**
       * @brief The model's extractors at its extractor point (the EoM unless it defines extractor_point).
       *
       * @param search_EoM re-locate the EoM instead of reusing the stored one.
       * @param set_EoM store the located EoM.
       * @param postprocess apply the model's EoM_postprocess to the located point.
       */
      void extract(Extractors &data, const VectorType &solution, const VariablesVector &variables, bool search_EoM,
                   bool set_EoM, bool postprocess) const
      {
        if (coupling.values)
          data = *coupling.values;
        else
          compute_extractors(data, solution, variables, search_EoM, set_EoM, postprocess);
      }

      /**
       * @brief Couple the extractors to other assemblers, see MultiMesh::Assembler. From then on, extract() and
       * extract_with_jacobian() return @p values instead of computing the extractors (the model's extract() is not
       * called), and readouts recompute only the @p owned ones at their EoM. The jacobian's dependence on the
       * extractors is not inserted into the matrix, but added to @p dR_dE, one residual-shaped vector per extractor.
       */
      void couple_extractors(const Extractors *values, const std::array<bool, Components::count_extractors()> &owned,
                             std::array<VectorType, Components::count_extractors()> *dR_dE)
      {
        coupling = {values, owned, dR_dE};
      }

      /// extract(), always computing the extractors here, also while coupled.
      void compute_extractors(Extractors &data, const VectorType &solution, const VariablesVector &variables,
                              bool search_EoM, bool set_EoM, bool postprocess) const
      {
        auto EoM = this->EoM;
        auto cell = EoM_cell;
        const auto *cached = search_EoM ? cached_points(postprocess) : nullptr;
        if (cached) {
          EoM = cached->EoM;
          cell = cached->EoM_cell;
        } else if (search_EoM || cell == no_cell()) {
          const auto result = locate_EoM(cell, solution, model_EoM(variables), [&](const auto &p, const auto &values) {
            return postprocess ? model.EoM_postprocess(p, values) : p;
          });
          EoM = result.point;
        }
        if (set_EoM) {
          this->EoM = EoM;
          EoM_cell = cell;
        }
        derived().prepare_point_evaluation(solution);
        const auto [x, x_cell] =
            cached ? std::pair(cached->x, cached->x_cell) : resolve_extractor_point(EoM, cell, solution);
        if (search_EoM && !cached) cache_points(postprocess, EoM, cell, x, x_cell);
        const auto e = derived().evaluate_extractors_at(x, x_cell, solution);
        model.extract(data, x, derived().solution_tie(e, nothing, variables));
      }

      /**
       * @brief The extractors at the EoM, which is located and stored as by extract_with_jacobian(), also while
       * coupled; and in @p jacobian their derivative with respect to the dofs of the returned cell, the one they are
       * evaluated in.
       */
      CellIterator compute_extractors_with_jacobian(Extractors &data, FullMatrix<NumberType> &jacobian,
                                                    const VectorType &solution, const VariablesVector &variables)
      {
        constexpr uint n_extr = Components::count_extractors();
        constexpr uint n_fe = Components::count_fe_functions();
        const auto *cached = cached_points(true);
        if (cached) {
          EoM = cached->EoM;
          EoM_cell = cached->EoM_cell;
        } else
          EoM = locate_EoM(EoM_cell, solution, model_EoM(variables), [&](const auto &p, const auto &values) {
                  return model.EoM_postprocess(p, values);
                }).point;
        derived().prepare_point_evaluation(solution);

        // The extractor jacobian couples to the dofs of the cell the extractors are actually evaluated in, which is
        // the extractor point's cell, not the EoM's.
        const auto [x, cell] =
            cached ? std::pair(cached->x, cached->x_cell) : resolve_extractor_point(EoM, EoM_cell, solution);
        if (!cached) cache_points(true, EoM, EoM_cell, x, cell);

        const auto e = derived().evaluate_extractors_at(x, cell, solution);
        const auto solution_tuple = derived().solution_tie(e, nothing, variables);
        model.extract(data, x, solution_tuple);

        FullMatrix<NumberType> j_u(n_extr, n_fe), j_du, j_ddu;
        model.template jacobian_extractors<0>(j_u, x, solution_tuple);
        if constexpr (Derived::extractors_see_derivatives) {
          j_du.reinit(n_extr, n_fe * dim);
          j_ddu.reinit(n_extr, n_fe * dim * dim);
          model.template jacobian_extractors<1>(j_du, x, solution_tuple);
          model.template jacobian_extractors<2>(j_ddu, x, solution_tuple);
        }

        const auto &fe_v = *e.fe_values;
        const uint n_dofs = fe_v.get_fe().n_dofs_per_cell();
        jacobian.reinit(n_extr, n_dofs);
        for (uint i = 0; i < n_dofs; ++i) {
          const auto c = fe_v.get_fe().system_to_component_index(i).first;
          for (uint k = 0; k < n_extr; ++k) {
            jacobian(k, i) = j_u(k, c) * fe_v.shape_value_component(i, 0, c);
            if constexpr (Derived::extractors_see_derivatives)
              for (uint d1 = 0; d1 < dim; ++d1) {
                jacobian(k, i) += j_du(k, c * dim + d1) * fe_v.shape_grad_component(i, 0, c)[d1];
                for (uint d2 = 0; d2 < dim; ++d2)
                  jacobian(k, i) +=
                      j_ddu(k, c * dim * dim + d1 * dim + d2) * fe_v.shape_hessian_component(i, 0, c)[d1][d2];
              }
          }
        }
        return cell;
      }

    protected:
      /// Placeholder for the "extractors" slot of solution_tie() while the extractors themselves are computed.
      static constexpr int nothing = 0;

      template <typename... T> static constexpr auto v_tie(T &&...t)
      {
        return named_tuple<std::tuple<T &...>, StringSet<"variables", "extractors">>(std::tie(t...));
      }

      /// The solution tuple of the extractors and readouts, from the values, derivatives and hessians at a point.
      template <typename... T> static constexpr auto e_tie(T &&...t)
      {
        return named_tuple<std::tuple<T &...>,
                           StringSet<"fe_functions", "fe_derivatives", "fe_hessians", "extractors", "variables">>(
            std::tie(t...));
      }

      /// What a derived assembler may shadow; see the class documentation.
      void prepare_point_evaluation(const VectorType &) const {}
      const SolutionSample<dim, NumberType> &extractor_sample(const VectorType &solution) const
      {
        if (dof_handler.get_fe().degree > 0 && !centre_shapes.describes(dof_handler, mapping))
          centre_shapes.build(dof_handler, mapping);
        return sample_cache.fill(dof_handler, mapping, dof_handler.get_fe().n_components(),
                                 CellCentreReadout<dim, VectorType>(solution, dof_handler, mapping, &centre_shapes));
      }
      static constexpr bool extractors_see_derivatives = true;
      auto evaluate_extractors_at(const Point<dim> &x, const CellIterator &cell, const VectorType &solution) const
      {
        return derived().evaluate_at(x, cell, solution);
      }

      /**
       * @brief The part of reinit() every assembler shares: the hanging-node and the model's affine constraints of
       * the current mesh, and forgetting the EoM and extractor cells, which may belong to a previous one.
       */
      void reinit_common()
      {
        forget_time_cache();
        EoM_cell = old_extractor_cell = no_cell();
        extractor_dof_indices.clear();
        const auto metadata = build_affine_constraint_metadata<Components, dim>(discretization);
        const AffineConstraintContext<Components, dim> context(metadata);
        auto &constraints = discretization.get_constraints();
        constraints.clear();
        DoFTools::make_hanging_node_constraints(dof_handler, constraints);
        apply_model_affine_constraints(model, constraints, context);
        constraints.close();
      }

      /// The mass matrix and its sparsity.
      void build_mass_matrix(const dealii::Quadrature<dim> &quadrature)
      {
        DynamicSparsityPattern dsp(discretization.get_locally_relevant_dofs());
        DoFTools::make_sparsity_pattern(dof_handler, dsp, discretization.get_constraints(),
                                        /*keep_constrained_dofs = */ true);
        finalize_la_sparsity<SparseMatrixType>(dsp, sparsity_pattern_mass, discretization.get_locally_owned_dofs(),
                                               discretization.get_locally_relevant_dofs(),
                                               discretization.get_communicator());
        reinit_la_matrix(mass_matrix, sparsity_pattern_mass, discretization.get_locally_owned_dofs(),
                         discretization.get_communicator());
        MatrixCreator::create_mass_matrix(dof_handler, quadrature, mass_matrix,
                                          static_cast<Function<dim, NumberType> *>(nullptr),
                                          discretization.get_constraints());
      }

      /// The default budget of one seed-stacked AD evaluation of the FEM assemblers (CG, DG, LDG). They stack whole
      /// seed directions, never part of the points, so unlike for KT a smaller budget does not keep the batch in
      /// cache; fewer, larger evaluations are faster.
      static constexpr size_t fem_stacked_budget = size_t(256) << 20;

      /**
       * @brief /discretization/batched/max_stacked_points, by default as many points as fit into @p budget bytes
       * at @p bytes_per_point.
       */
      static size_t read_max_stacked_points(const ConfigTree &config, const size_t bytes_per_point, const size_t budget)
      {
        return config.get_uint("/discretization/batched/max_stacked_points",
                               std::max<size_t>(1, budget / bytes_per_point));
      }

      /// Model::EoM as a function of (point, values), passing @p variables if the model's EoM reads them.
      auto model_EoM(const VariablesVector &variables) const
      {
        const auto eom = [this, &variables](const auto &p, const auto &values) {
          if constexpr (EoMReadsVariables<Model, std::decay_t<decltype(p)>, std::decay_t<decltype(values)>,
                                          VariablesVector>)
            return model.EoM(p, values, variables);
          else
            return model.EoM(p, values);
        };
        // The search may then skip cells without a zero of u_0; see find_direct_eom_candidates.
        if constexpr (internal::UsesDefaultEoM<Model, dim, dealii::Vector<NumberType>>)
          return internal::FirstComponentEoM<std::decay_t<decltype(eom)>>{eom};
        else
          return eom;
      }

      /**
       * @brief Locate the EoM, starting from @p cell, and move @p cell to the cell holding it.
       *
       * Also refreshes the starting guess of the next search.
       */
      template <typename EoMFun, typename PostprocessFun>
      auto locate_EoM(CellIterator &cell, const VectorType &solution, const EoMFun &EoM_fun,
                      const PostprocessFun &postprocess) const
      {
        const auto physical_bounds = discretization.get_physical_bounds();
        constexpr auto data_kind = [] {
          if constexpr (requires { Discretization::is_fv_discretization; }) {
            if constexpr (Discretization::is_fv_discretization) return EoMDataKind::finite_volume;
          }
          return EoMDataKind::finite_element;
        }();
        auto result = get_EoM_result(cell, solution, dof_handler, mapping, EoM_fun, postprocess, EoM_config,
                                     EoM_minimum_guess, &eom_cache, &physical_bounds, data_kind);
        EoM_minimum_guess = result.search_point;
        return result;
      }

      /**
       * @brief Where the model wants its extractors evaluated, and the cell holding that point.
       *
       * The EoM itself when the model does not define `extractor_point` -- and then this costs nothing, because
       * building the SolutionSample is inside the `if constexpr`.
       */
      std::pair<Point<dim>, CellIterator> resolve_extractor_point(const Point<dim> &EoM_point,
                                                                  const CellIterator &EoM_point_cell,
                                                                  [[maybe_unused]] const VectorType &solution) const
      {
        if constexpr (HasExtractorPoint<Model, dim, NumberType>) {
          const auto point =
              model.template extractor_point<dim, NumberType>(EoM_point, derived().extractor_sample(solution));
          if (point == EoM_point) return {EoM_point, EoM_point_cell};
          // The EoM search's cell boxes give deal.II's answer without its linear-time search, if unambiguous.
          const auto *geometry = eom_cache.source_mesh_geometry.get();
          if (geometry != nullptr && geometry->locates(dof_handler.get_triangulation(), mapping))
            if (const auto index = geometry->unique_cell(point)) return {point, geometry->cell(dof_handler, *index)};
          return {point, GridTools::find_active_cell_around_point(dof_handler, point)};
        } else
          return {EoM_point, EoM_point_cell};
      }

      /// One readout per EoM registered by the model.
      void readouts(OutputFrame<dim, VectorType> &data_out, const VectorType &solution,
                    const VariablesVector &variables) const
      {
        derived().prepare_point_evaluation(solution);
        // GCC 16 fails to find members inside `if constexpr` in this variadic lambda; keep `this->`.
        auto helper = [&](auto &&...args) {
          if constexpr (sizeof...(args) == 3) {
            auto &&[id, EoMfun, outputter] = std::forward_as_tuple(std::forward<decltype(args)>(args)...);
            data_out.register_readout(id);
            auto cell = this->EoM_cell;
            // A readout's EoM function may read the variables, like Model::EoM.
            const auto EoM_fun = [&](const auto &p, const auto &values) {
              if constexpr (std::is_invocable_v<decltype(EoMfun), decltype(p), decltype(values), decltype(variables)>)
                return EoMfun(p, values, variables);
              else
                return EoMfun(p, values);
            };
            auto EoM_result = this->locate_EoM(cell, solution, EoM_fun, [this](const auto &p, const auto &values) {
              return this->model.EoM_postprocess(p, values);
            });
            const auto EoM = EoM_result.point;
            const auto readout_solution = this->derived().evaluate_at(EoM, cell, solution);

            // The readout is always at this readout's EoM. The extractors may not be: a model that defines
            // extractor_point reads them elsewhere, and dt_variables must see the same values here as it does
            // during assembly.
            Extractors extracted = this->coupling.values ? *this->coupling.values : Extractors{};
            if constexpr (Components::count_extractors() > 0) {
              const auto [x, x_cell] = this->resolve_extractor_point(EoM, cell, solution);
              const auto e = this->derived().evaluate_extractors_at(x, x_cell, solution);
              Extractors computed{};
              this->model.extract(computed, x, this->derived().solution_tie(e, this->nothing, variables));
              for (size_t k = 0; k < computed.size(); ++k)
                if (this->coupling.owned[k]) extracted[k] = computed[k];
            }
            outputter(data_out, EoM,
                      this->derived().solution_tie(readout_solution, std::as_const(extracted), variables));
          } else {
            validate_readout_helper_arity<decltype(args)...>();
          }
        };
        model.readouts_multiple(helper, data_out);
      }

      /**
       * @brief extract() at a freshly located (and stored) EoM, plus the derivative of the extractors with respect
       * to the dofs of the cell they are evaluated in, into extractor_jacobian.
       *
       * @return whether that cell changed, in which case extractor_dof_indices is updated and the jacobian sparsity
       * rebuilt, so the caller has to reinit its jacobian. Agreed across ranks, because the rebuild is collective.
       */
      bool extract_with_jacobian(Extractors &data, const VectorType &solution, const VariablesVector &variables)
      {
        if (coupling.values) {
          data = *coupling.values;
          return false;
        }
        const auto cell = compute_extractors_with_jacobian(data, extractor_jacobian, solution, variables);
        // any_of: if any rank needs the collective sparsity rebuild, every rank must enter it.
        const bool new_cell = MPI::any_of(discretization.get_communicator(), old_extractor_cell != cell);
        old_extractor_cell = cell;
        if (new_cell) {
          extractor_dof_indices.resize(extractor_jacobian.n());
          cell->get_dof_indices(extractor_dof_indices);
          derived().rebuild_jacobian_sparsity();
        }
        return new_cell;
      }

      /**
       * @brief Add one cell's \f$\partial R / \partial E\f$ (@p cell_dR_dE: cell dofs x extractors) to the @p jacobian,
       * through the extractors' dependence on the dofs of their cell; or, while coupled, to the coupling's dR/dE
       * vectors (see couple_extractors()). @p buffer is scratch space.
       */
      template <typename Matrix>
      void add_extractor_dependence(const FullMatrix<NumberType> &cell_dR_dE,
                                    const std::vector<types::global_dof_index> &dofs, FullMatrix<NumberType> &buffer,
                                    Matrix &jacobian) const
      {
        const auto &constraints = discretization.get_constraints();
        if (coupling.values) {
          dealii::Vector<NumberType> column(dofs.size());
          for (uint e = 0; e < cell_dR_dE.n(); ++e) {
            for (uint i = 0; i < dofs.size(); ++i)
              column(i) = cell_dR_dE(i, e);
            constraints.distribute_local_to_global(column, dofs, (*coupling.dR_dE)[e]);
          }
          return;
        }
        buffer.reinit(dofs.size(), extractor_dof_indices.size());
        cell_dR_dE.mmult(buffer, extractor_jacobian);
        constraints.distribute_local_to_global(buffer, dofs, extractor_dof_indices, jacobian);
      }

      static double average(const std::vector<double> &t)
      {
        return t.empty() ? 0. : std::accumulate(t.begin(), t.end(), 0.) / t.size();
      }

      /// The solution (and its time derivative) with the constraints applied, see internal::ConstrainedSolution.
      internal::ConstrainedSolution<VectorType> constrained(const VectorType &u) const
      {
        return {discretization.get_constraints(), u};
      }
      internal::ConstrainedSolution<VectorType> constrained(const VectorType &u, const VectorType &u_dot) const
      {
        return {discretization.get_constraints(), u, u_dot};
      }

      Discretization &discretization;
      Model &model;
      const FiniteElement<dim> &fe;
      const DoFHandler<dim> &dof_handler;
      const Mapping<dim> &mapping;

      mutable Point<dim> EoM;
      mutable CellIterator EoM_cell;
      /// The cell the extractors were last differentiated in; see extract_with_jacobian().
      CellIterator old_extractor_cell;
      const Config::EoMConfig EoM_config;
      mutable std::optional<Point<dim>> EoM_minimum_guess;
      /// Mesh-dependent interpolation weights of the direct vector readout.
      mutable EoMStateCache<dim, NumberType> eom_cache;
      /// The mesh part of extractor_sample(), refilled with each solution.
      mutable SolutionSampleCache<dim, NumberType> sample_cache;
      mutable CellCentreShapes<dim> centre_shapes;

      /// The EoM and extractor point of the first search at the current time, for EoM_cache_per_time.
      struct TimeCachedPoints {
        double t;
        Point<dim> EoM;
        CellIterator EoM_cell;
        Point<dim> x;
        CellIterator x_cell;
      };
      /// The time of the last set_time(), if any.
      std::optional<double> time;
      /// Indexed by whether EoM_postprocess was applied.
      mutable std::array<std::optional<TimeCachedPoints>, 2> time_cache;

      /// The cached points for the current time, or nullptr when caching is off or they belong to another search.
      const TimeCachedPoints *cached_points(const bool postprocess) const
      {
        const auto &cached = time_cache[postprocess];
        if (!EoM_config.cache_per_time || !time || !cached || cached->t != *time) return nullptr;
        return &*cached;
      }

      void forget_time_cache() const { time_cache = {}; }

      void cache_points(const bool postprocess, const Point<dim> &EoM_point, const CellIterator &EoM_point_cell,
                        const Point<dim> &x, const CellIterator &x_cell) const
      {
        if (EoM_config.cache_per_time && time)
          time_cache[postprocess] = TimeCachedPoints{*time, EoM_point, EoM_point_cell, x, x_cell};
      }
      /// d(extractors)/d(dofs of extractor_dof_indices), from extract_with_jacobian().
      FullMatrix<NumberType> extractor_jacobian;
      std::vector<types::global_dof_index> extractor_dof_indices;
      /// See couple_extractors().
      struct {
        const Extractors *values = nullptr;
        std::array<bool, Components::count_extractors()> owned = [] {
          std::array<bool, Components::count_extractors()> all;
          all.fill(true);
          return all;
        }();
        std::array<VectorType, Components::count_extractors()> *dR_dE = nullptr;
      } coupling;

      get_type::SparsityPattern<SparseMatrixType> sparsity_pattern_mass;
      get_type::SparsityPattern<SparseMatrixType> sparsity_pattern_jacobian;
      SparseMatrixType mass_matrix;

      std::vector<double> timings_reinit, timings_residual, timings_jacobian;
      std::vector<double> timings_variable_residual, timings_variable_jacobian;
      PhaseTimes residual_times, jacobian_times;

    private:
      const Derived &derived() const { return static_cast<const Derived &>(*this); }
      Derived &derived() { return static_cast<Derived &>(*this); }
      CellIterator no_cell() const { return *(dof_handler.active_cell_iterators().end()); }

      const std::string_view component;
    };
  } // namespace internal
} // namespace DiFfRG
