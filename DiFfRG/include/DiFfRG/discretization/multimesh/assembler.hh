#pragma once

// DiFfRG
#include <DiFfRG/common/run_reporter.hh>
#include <DiFfRG/discretization/common/abstract_assembler.hh>
#include <DiFfRG/discretization/common/assembler_core.hh>
#include <DiFfRG/discretization/common/la_policy.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/discretization/multimesh/dof_map.hh>
#include <DiFfRG/discretization/multimesh/transfer.hh>

// external libraries
#include <deal.II/base/index_set.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

// standard library
#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace DiFfRG
{
  namespace MultiMesh
  {
    /**
     * @brief One grid of a MultiMesh::Assembler: an assembler on its own mesh, a label, and the FE functions and
     * extractors it owns.
     */
    template <typename SubAssembler> struct Grid {
      using Components = typename SubAssembler::Components;

      std::unique_ptr<SubAssembler> assembler;
      /// Names the grid's output series (grid 0 writes the main one instead) and its model state in snapshots.
      std::string label;
      /// The FE functions this grid owns. It reads the others, by name, from the grids that own them.
      std::array<bool, Components::count_fe_functions()> owned_fields{};
      /// The extractors this grid computes, at its EoM. The others come from the grids that own them.
      std::array<bool, Components::count_extractors()> owned_extractors{};
    };

    namespace internal
    {
      /**
       * @brief The components of the entries named @p names of @p Descriptor (an FEFunctionDescriptor or
       * ExtractorDescriptor); throws for a name the descriptor does not have.
       */
      template <typename Descriptor, typename Names>
      std::array<bool, Descriptor::total_size> component_mask(const Names &names)
      {
        std::array<bool, Descriptor::total_size> mask{};
        for (const auto &name : names) {
          bool found = false;
          size_t first = 0;
          for (size_t entry = 0; entry < Descriptor::names.size(); ++entry) {
            if (std::string(Descriptor::names[entry]) == std::string(name)) {
              found = true;
              for (size_t c = 0; c < Descriptor::sizes[entry]; ++c)
                mask[first + c] = true;
            }
            first += Descriptor::sizes[entry];
          }
          if (!found) throw std::invalid_argument("MultiMesh: the model has no entry '" + std::string(name) + "'.");
        }
        return mask;
      }

      /// The sub-assembler provides the derivative of its extractors by its dofs (CG, DG; not KT).
      template <typename Sub>
      concept DifferentiatesExtractors =
          requires(const Sub &sub, const dealii::Point<Sub::dim> &x, const typename Sub::CellIterator &cell,
                   const typename Sub::VectorType &u) { sub.evaluate_at(x, cell, u).fe_values; };
    } // namespace internal

    /**
     * @brief Assembles a system whose FE functions live on several grids, each with its own mesh and assembler (CG,
     * DG or KT, mixed freely), into one system for the timesteppers.
     *
     * Every grid carries all FE functions of its model, but owns only some of them. The global state holds the own
     * dofs of all grids. A field a grid does not own is set on that grid by the transfer (l2_transfer()) of the field
     * from the grid that owns it, matched by name; its equation there is ignored. The grids' residuals and jacobians
     * enter the global ones through the own rows, with the jacobian columns of the foreign dofs folded back to the
     * owner's dofs (see DofMap), which makes the cross-grid blocks exact. Fields are only transferred between grids
     * of the same dimension.
     *
     * The extractors are computed by the grids owning them, each at its own EoM, and every grid sees all of them in
     * its solution tuple. Only the owner calls its model's extract(), so a model must read the extractors from the
     * tuple instead of keeping state set by extract(). Their dependence on the dofs of the cells they are evaluated
     * in enters the jacobian as dense columns, as on a single grid. KT neither differentiates its extractors nor its
     * residual by them, so a KT grid contributes neither. The variables follow the model of grid 0.
     *
     * Grid 0 writes the main output series, with all its fields and its model's readouts; grid k > 0 writes its
     * fields to the series named after its label (OutputFrame::fields(label)), without readouts.
     *
     * Serial only, and the meshes are fixed (no adaptation).
     *
     * @tparam Subs The grids' assemblers.
     */
    template <typename... Subs>
    class Assembler
        : public AbstractAssembler<dealii::Vector<double>, dealii::SparseMatrix<double>,
                                   std::tuple_element_t<0, std::tuple<Subs...>>::dim>
    {
      using Sub0 = std::tuple_element_t<0, std::tuple<Subs...>>;

    public:
      using VectorType = dealii::Vector<double>;
      using SparseMatrixType = dealii::SparseMatrix<double>;
      using NumberType = double;
      static constexpr unsigned int dim = Sub0::dim;
      static constexpr size_t n_grids = sizeof...(Subs);
      static constexpr size_t n_extr = Sub0::Components::count_extractors();
      using Extractors = std::array<double, n_extr>;
      /// Rejected by HAdaptivity: the meshes are fixed.
      static constexpr bool supports_mesh_adaptation = false;
      /// The assembler of grid @p k.
      template <size_t k> using SubAssembler = std::tuple_element_t<k, std::tuple<Subs...>>;

      static_assert(((std::is_same_v<typename Subs::VectorType, VectorType> &&
                      std::is_same_v<typename Subs::SparseMatrixType, SparseMatrixType>) &&
                     ...),
                    "MultiMesh::Assembler: every grid must use dealii::Vector<double> and SparseMatrix<double>, "
                    "i.e. a serial mesh (RectangularMeshSerial), and not LDG.");
      static_assert(((std::is_same_v<typename Subs::Components::Extractor_Descriptor,
                                     typename Sub0::Components::Extractor_Descriptor> &&
                      std::is_same_v<typename Subs::Components::Variable_Descriptor,
                                     typename Sub0::Components::Variable_Descriptor>) &&
                     ...),
                    "MultiMesh::Assembler: all grids must declare the same extractors and variables.");

      /// Every extractor must be owned by exactly one of the @p grids, and their labels must differ.
      Assembler(Grid<Subs>... grids) : all_grids(std::move(grids)...)
      {
        std::array<unsigned int, n_extr> owners{};
        std::set<std::string> labels;
        for_each_grid(*this, [&](auto k, auto &grid) {
          if (!labels.insert(grid.label).second)
            throw std::invalid_argument("MultiMesh::Assembler: two grids are labelled '" + grid.label + "'.");
          for (size_t e = 0; e < n_extr; ++e)
            owners[e] += grid.owned_extractors[e];
          grid.assembler->couple_extractors(&extractors, grid.owned_extractors, &std::get<k>(dR_dE));
          // The equations of the foreign fields are not used.
          if constexpr (requires { grid.assembler->request_components(grid.owned_fields); })
            grid.assembler->request_components(grid.owned_fields);
        });
        const auto names = Sub0::Components::Extractor_Descriptor::get_names_vector();
        for (size_t e = 0; e < n_extr; ++e)
          if (owners[e] != 1)
            throw std::invalid_argument("MultiMesh::Assembler: the extractor '" + names[e] + "' is owned by " +
                                        std::to_string(owners[e]) + " grids, it must be owned by exactly one.");
        reinit();
      }

      // The grids' assemblers point to members of this object.
      Assembler(const Assembler &) = delete;
      Assembler &operator=(const Assembler &) = delete;

      /// Grid @p k.
      template <size_t k> auto &grid() { return std::get<k>(all_grids); }
      template <size_t k> const auto &grid() const { return std::get<k>(all_grids); }
      /// The map of grid @p k's dofs to the global ones.
      const DofMap &dof_map(const size_t k) const { return maps[k]; }
      /// The number of global dofs.
      dealii::types::global_dof_index n_dofs() const { return n_global; }

      /**
       * @brief Rebuild the coupling of the grids from their current state: the global numbering, the transfers and
       * the sparsity. The grids' own assemblers are reinitialized by whoever changes their meshes.
       */
      virtual void reinit() override
      {
        dealii::Timer timer;
        number_dofs();
        for_each_grid(*this, [&](auto k, auto &grid) {
          grid.assembler->reinit_matrix(std::get<k>(sub_jacobians));
          for (auto &v : std::get<k>(dR_dE))
            v.reinit(maps[k].size());
        });
        dE_du = {};
        extractor_columns.clear();
        rebuild_sparsity();
        build_mass_matrix();
        timings_reinit.push_back(timer.wall_time());
      }

      virtual void set_time(double t) override
      {
        for_each_grid(*this, [&](auto, auto &grid) { grid.assembler->set_time(t); });
      }

      virtual MPI_Comm get_communicator() const override { return MPI_COMM_SELF; }
      virtual void reinit_vector(VectorType &vector) const override { vector.reinit(n_global); }
      virtual void reinit_matrix(SparseMatrixType &matrix) const override { matrix.reinit(sparsity); }
      virtual void reinit_solution_view(SolutionView<VectorType> &view) const override
      {
        const auto all = dealii::complete_index_set(n_global);
        view.reinit(all, all, MPI_COMM_SELF);
      }
      virtual const dealii::SparsityPattern &get_sparsity_pattern_jacobian() const override { return sparsity; }
      virtual const SparseMatrixType &get_mass_matrix() const override { return mass_matrix; }

      virtual dealii::IndexSet get_differential_indices() const override
      {
        dealii::IndexSet differential(n_global);
        for_each_grid(*this, [&](auto k, const auto &grid) {
          for (const auto i : grid.assembler->get_differential_indices())
            if (maps[k].global[i] != DofMap::foreign) differential.add_index(maps[k].global[i]);
        });
        return differential;
      }

      virtual bool local_abs_tolerances(VectorType &atol, const VectorType &solution, const double abs_tol,
                                        const double rel_tol) const override
      {
        copy_in(solution, nullptr);
        atol.reinit(n_global);
        atol = abs_tol;
        bool any = false;
        for_each_grid(*this, [&](auto k, const auto &grid) {
          VectorType sub_atol;
          if (!grid.assembler->local_abs_tolerances(sub_atol, sub_u[k], abs_tol, rel_tol)) return;
          any = true;
          for (dealii::types::global_dof_index i = 0; i < maps[k].size(); ++i)
            if (maps[k].global[i] != DofMap::foreign) atol(maps[k].global[i]) = sub_atol(i);
        });
        return any;
      }

      virtual void mass(VectorType &mass, const VectorType &solution, const VectorType &solution_dot,
                        NumberType weight) override
      {
        copy_in(solution, &solution_dot);
        for_each_grid(*this, [&](auto k, auto &grid) {
          VectorType sub_mass(maps[k].size());
          grid.assembler->mass(sub_mass, sub_u[k], sub_u_dot[k], weight);
          maps[k].add_own(sub_mass, mass);
        });
      }

      virtual void residual(VectorType &residual, const VectorType &solution, NumberType weight,
                            const VectorType &solution_dot, NumberType weight_mass,
                            const VectorType &variables = VectorType()) override
      {
        dealii::Timer timer;
        copy_in(solution, &solution_dot);
        update_extractors(variables, false, true);
        for_each_grid(*this, [&](auto k, auto &grid) {
          VectorType sub_residual(maps[k].size());
          grid.assembler->residual(sub_residual, sub_u[k], weight, sub_u_dot[k], weight_mass, variables);
          maps[k].add_own(sub_residual, residual);
        });
        timings_residual.push_back(timer.wall_time());
      }

      virtual void jacobian_mass(SparseMatrixType &jacobian, const VectorType &solution,
                                 const VectorType &solution_dot, NumberType alpha, NumberType beta) override
      {
        copy_in(solution, &solution_dot);
        for_each_grid(*this, [&](auto k, auto &grid) {
          auto &sub_jacobian = std::get<k>(sub_jacobians);
          sub_jacobian = 0.;
          grid.assembler->jacobian_mass(sub_jacobian, sub_u[k], sub_u_dot[k], alpha, beta);
          maps[k].add_matrix(sub_jacobian, jacobian);
        });
      }

      virtual void jacobian(SparseMatrixType &jacobian, const VectorType &solution, NumberType weight,
                            const VectorType &solution_dot, NumberType alpha, NumberType beta,
                            const VectorType &variables = VectorType()) override
      {
        dealii::Timer timer;
        copy_in(solution, &solution_dot);
        if (update_extractors(variables, true, true)) reinit_matrix(jacobian);
        for_each_grid(*this, [&](auto k, auto &grid) {
          auto &sub_jacobian = std::get<k>(sub_jacobians);
          auto &sensitivity = std::get<k>(dR_dE);
          sub_jacobian = 0.;
          for (auto &v : sensitivity)
            v = 0.;
          grid.assembler->jacobian(sub_jacobian, sub_u[k], weight, sub_u_dot[k], alpha, beta, variables);
          maps[k].add_matrix(sub_jacobian, jacobian);
          // The extractor columns: dR/dE (of this grid's rows) times dE/du (of the global dofs).
          for (size_t e = 0; e < n_extr; ++e)
            for (dealii::types::global_dof_index i = 0; i < maps[k].size(); ++i)
              if (maps[k].global[i] != DofMap::foreign && sensitivity[e](i) != 0.)
                for (const auto &[g, w] : dE_du[e])
                  jacobian.add(maps[k].global[i], g, sensitivity[e](i) * w);
        });
        timings_jacobian.push_back(timer.wall_time());
      }

      /// The variables' residual of grid 0's model, with the extractors of all grids.
      virtual void residual_variables(VectorType &residual, const VectorType &variables,
                                      const VectorType &spatial_solution) override
      {
        copy_in(spatial_solution, nullptr);
        // As AssemblerCore::residual_variables: the extractors without the model's EoM_postprocess.
        update_extractors(variables, false, false);
        grid<0>().assembler->residual_variables(residual, variables, sub_u[0]);
      }

      virtual void jacobian_variables(dealii::FullMatrix<NumberType> &jacobian, const VectorType &variables,
                                      const VectorType &spatial_solution) override
      {
        copy_in(spatial_solution, nullptr);
        update_extractors(variables, false, false);
        grid<0>().assembler->jacobian_variables(jacobian, variables, sub_u[0]);
      }

      using AbstractAssembler<VectorType, SparseMatrixType, dim>::attach_data_output;
      virtual void attach_data_output(OutputFrame<dim, VectorType> &data_out, const VectorType &solution,
                                      const VectorType &variables, const VectorType &dt_solution = VectorType(),
                                      const VectorType &residual = VectorType()) override
      {
        const bool with_dot = dt_solution.size() > 0, with_residual = residual.size() > 0;
        copy_in(solution, with_dot ? &dt_solution : nullptr);
        update_extractors(variables, false, true);
        for_each_grid(*this, [&](auto k, auto &grid) {
          VectorType sub_residual;
          if (with_residual) {
            sub_residual.reinit(maps[k].size());
            for (dealii::types::global_dof_index i = 0; i < maps[k].size(); ++i)
              if (maps[k].global[i] != DofMap::foreign) sub_residual(i) = residual(maps[k].global[i]);
          }
          if constexpr (k == 0) {
            grid.assembler->attach_data_output(data_out, sub_u[k], variables,
                                               with_dot ? sub_u_dot[k] : VectorType(), sub_residual);
          } else {
            using Components = typename std::remove_reference_t<decltype(grid)>::Components;
            const auto &discretization = grid.assembler->get_discretization();
            const auto &dof_handler = discretization.get_dof_handler();
            const auto names = Components::FEFunction_Descriptor::get_names_vector();
            const auto suffixed = [&](const std::string &suffix) {
              auto result = names;
              for (auto &name : result)
                name += suffix;
              return result;
            };
            auto fields = data_out.template fields<std::remove_cvref_t<decltype(*grid.assembler)>::dim>(grid.label);
            fields.attach(dof_handler, sub_u[k], names);
            if (with_dot) {
              const DiFfRG::internal::ConstrainedSolution<VectorType> state(discretization.get_constraints(),
                                                                            sub_u[k], sub_u_dot[k]);
              fields.attach(dof_handler, state.u_dot(), suffixed("_dot"));
            }
            if (with_residual) fields.attach(dof_handler, sub_residual, suffixed("_residual"));
          }
        });
      }

      /// Grid 0's state, with those of the other grids as its parts.
      virtual SnapshotSpatialState capture_snapshot_state(const VectorType &spatial_replica) const override
      {
        copy_in(spatial_replica, nullptr);
        SnapshotSpatialState state;
        for_each_grid(*this, [&](auto k, const auto &grid) {
          auto sub_state = grid.assembler->capture_snapshot_state(sub_u[k]);
          if constexpr (k == 0)
            state = std::move(sub_state);
          else
            state.parts.push_back(std::move(sub_state));
        });
        return state;
      }

      virtual void restore_snapshot_state(const SnapshotSpatialState &state, VectorType &spatial) override
      {
        if (state.parts.size() + 1 != n_grids)
          throw std::runtime_error("Snapshot restore: the snapshot holds " + std::to_string(state.parts.size() + 1) +
                                   " grids, but this flow has " + std::to_string(n_grids) + ".");
        for_each_grid(*this, [&](auto k, auto &grid) {
          if constexpr (k == 0) {
            auto own = state;
            own.parts.clear();
            grid.assembler->restore_snapshot_state(own, sub_u[k]);
          } else
            grid.assembler->restore_snapshot_state(state.parts[k - 1], sub_u[k]);
        });
        reinit();
        reinit_vector(spatial);
        for_each_grid(*this, [&](auto k, auto &) {
          for (dealii::types::global_dof_index i = 0; i < maps[k].size(); ++i)
            if (maps[k].global[i] != DofMap::foreign) spatial(maps[k].global[i]) = sub_u[k](i);
        });
      }

      /// The states of the distinct models; prefixed by the grid label when there are several.
      virtual void save_model_state(ModelState &state) const override
      {
        const bool several = n_distinct_models() > 1;
        for_each_distinct_model(*this, [&](auto, const auto &grid) {
          if (!several) return grid.assembler->save_model_state(state);
          ModelState own;
          grid.assembler->save_model_state(own);
          for (const auto &[name, values] : own.data())
            state.set(grid.label + "." + name, values);
        });
      }

      /// @return whether some model implements load_state.
      virtual bool load_model_state(const ModelState &state) override
      {
        const bool several = n_distinct_models() > 1;
        bool loaded = false;
        for_each_distinct_model(*this, [&](auto, auto &grid) {
          if (!several) {
            loaded |= grid.assembler->load_model_state(state);
            return;
          }
          ModelState own;
          const std::string prefix = grid.label + ".";
          for (const auto &[name, values] : state.data())
            if (name.starts_with(prefix)) own.set(name.substr(prefix.size()), values);
          loaded |= grid.assembler->load_model_state(own);
        });
        return loaded;
      }

      /// Whether any model asks for a restart, each asked once at the EoM of the first grid it lives on.
      virtual bool needs_restart(const double t, const VectorType &solution,
                                 const VectorType &variables) const override
      {
        copy_in(solution, nullptr);
        bool restart = false;
        for_each_distinct_model(*this, [&](auto k, const auto &grid) {
          restart |= grid.assembler->needs_restart(t, sub_u[k], variables);
        });
        return restart;
      }

      virtual bool requests_restarts() const override
      {
        bool any = false;
        for_each_grid(*this, [&](auto, const auto &grid) { any |= grid.assembler->requests_restarts(); });
        return any;
      }

      virtual SummaryEvent summary() const override
      {
        const auto average = [](const std::vector<double> &t) {
          return t.empty() ? 0. : std::accumulate(t.begin(), t.end(), 0.) / t.size();
        };
        SummaryEvent result{.component = "MultiMesh"};
        result.timing("reinit", average(timings_reinit) * 1000, timings_reinit.size())
            .timing("residual", average(timings_residual) * 1000, timings_residual.size())
            .timing("jac", average(timings_jacobian) * 1000, timings_jacobian.size());
        return result;
      }

    private:
      /// f(k, grid) for every grid of @p self.
      template <typename Self, typename F> static void for_each_grid(Self &self, const F &f)
      {
        [&]<size_t... k>(std::index_sequence<k...>) {
          (f(std::integral_constant<size_t, k>{}, std::get<k>(self.all_grids)), ...);
        }(std::make_index_sequence<n_grids>{});
      }

      /// f(k, grid) for the first grid of every model of @p self.
      template <typename Self, typename F> static void for_each_distinct_model(Self &self, const F &f)
      {
        std::vector<const void *> seen;
        for_each_grid(self, [&](auto k, auto &grid) {
          const void *model = &grid.assembler->get_model();
          if (std::find(seen.begin(), seen.end(), model) != seen.end()) return;
          seen.push_back(model);
          f(k, grid);
        });
      }

      size_t n_distinct_models() const
      {
        size_t n = 0;
        for_each_distinct_model(*this, [&](auto, const auto &) { ++n; });
        return n;
      }

      /// The global numbering (the own dofs of grid 0, then of grid 1, ...) and the transfers of the foreign dofs.
      void number_dofs()
      {
        n_global = 0;
        for_each_grid(*this, [&](auto k, const auto &grid) {
          const auto &dof_handler = grid.assembler->get_discretization().get_dof_handler();
          const std::vector<bool> owned(grid.owned_fields.begin(), grid.owned_fields.end());
          const auto own_dofs = dealii::DoFTools::extract_dofs(dof_handler, dealii::ComponentMask(owned));
          auto &map = maps[k];
          map.global.assign(dof_handler.n_dofs(), DofMap::foreign);
          map.rows.assign(dof_handler.n_dofs(), {});
          map.constants.assign(dof_handler.n_dofs(), 0.);
          for (const auto i : own_dofs) {
            map.global[i] = n_global++;
            map.rows[i] = {{map.global[i], 1.}};
          }
        });
        for_each_grid(*this, [&](auto k, const auto &grid) {
          const auto names =
              std::remove_reference_t<decltype(grid)>::Components::FEFunction_Descriptor::get_names_vector();
          for (unsigned int c = 0; c < names.size(); ++c)
            if (!grid.owned_fields[c]) transfer_field(k, grid, c, names[c]);
        });
      }

      /// The rows of the foreign field @p name (component @p c of grid @p k) from the grid that owns it.
      template <typename K, typename G>
      void transfer_field(const K k, const G &target, const unsigned int c, const std::string &name)
      {
        unsigned int owners = 0;
        for_each_grid(*this, [&](auto g, const auto &source) {
          using Source = std::remove_cvref_t<decltype(*source.assembler)>;
          using Target = std::remove_cvref_t<decltype(*target.assembler)>;
          // Fields are transferred between grids of the same field space only.
          if constexpr (Source::dim == Target::dim) {
            const auto names = Source::Components::FEFunction_Descriptor::get_names_vector();
            for (unsigned int c_g = 0; c_g < names.size(); ++c_g) {
              if (names[c_g] != name || !source.owned_fields[c_g]) continue;
              ++owners;
              const auto &constraints = source.assembler->get_discretization().get_constraints();
              const auto transfer = l2_transfer(target.assembler->get_discretization().get_dof_handler(), c,
                                                source.assembler->get_discretization().get_dof_handler(), c_g);
              for (dealii::types::global_dof_index i = 0; i < transfer.size(); ++i) {
                if (transfer[i].empty()) continue;
                std::map<dealii::types::global_dof_index, double> row;
                double constant = 0.;
                for (const auto &[j, w] : transfer[i])
                  constant += w * add_condensed(row, j, w, g, constraints);
                maps[k].rows[i].assign(row.begin(), row.end());
                maps[k].constants[i] = constant;
              }
            }
          }
        });
        if (owners != 1)
          throw std::invalid_argument("MultiMesh::Assembler: the field '" + name + "' of grid '" + target.label +
                                      "' is owned by " + std::to_string(owners) +
                                      " grids of its dimension, it must be owned by exactly one.");
      }

      /**
       * @brief Add @p w times dof @p j of grid @p g, with g's constraints applied, to the global combination @p row.
       * @return the inhomogeneity of dof j (zero if it is unconstrained).
       */
      double add_condensed(std::map<dealii::types::global_dof_index, double> &row,
                           const dealii::types::global_dof_index j, const double w, const size_t g,
                           const dealii::AffineConstraints<double> &constraints) const
      {
        const auto add = [&](const dealii::types::global_dof_index dof, const double weight) {
          if (maps[g].rows[dof].empty())
            throw std::logic_error("MultiMesh::Assembler: a constraint couples a dof to a foreign field of its grid.");
          for (const auto &[global, w_global] : maps[g].rows[dof])
            row[global] += weight * w_global;
        };
        if (!constraints.is_constrained(j)) {
          add(j, w);
          return 0.;
        }
        for (const auto &[master, w_master] : *constraints.get_constraint_entries(j))
          add(master, w * w_master);
        return constraints.get_inhomogeneity(j);
      }

      /// The grids' vectors from the global ones; the solution with each grid's constraints applied.
      void copy_in(const VectorType &solution, const VectorType *solution_dot) const
      {
        for_each_grid(*this, [&](auto k, const auto &grid) {
          maps[k].copy_in(solution, sub_u[k], true);
          grid.assembler->get_discretization().get_constraints().distribute(sub_u[k]);
          if (solution_dot) maps[k].copy_in(*solution_dot, sub_u_dot[k], false);
        });
      }

      /**
       * @brief The extractors from the grids that own them, at the solution of the last copy_in(), located with the
       * model's EoM_postprocess if @p postprocess; with @p jacobian also their derivatives by the global dofs (dE_du).
       * @return whether the dofs these derivatives involve changed, and with them the sparsity.
       */
      bool update_extractors(const VectorType &variables, const bool jacobian, const bool postprocess)
      {
        if constexpr (n_extr == 0)
          return false;
        else {
          const DiFfRG::internal::LocalVariables<VectorType> local_variables(variables);
          std::array<std::map<dealii::types::global_dof_index, double>, n_extr> rows;
          for_each_grid(*this, [&](auto k, auto &grid) {
            const auto &owned = grid.owned_extractors;
            if (std::none_of(owned.begin(), owned.end(), [](bool b) { return b; })) return;
            Extractors computed{};
            bool differentiated = false;
            if constexpr (internal::DifferentiatesExtractors<std::remove_reference_t<decltype(*grid.assembler)>>)
              if (jacobian) {
                dealii::FullMatrix<double> dE;
                const auto cell = grid.assembler->compute_extractors_with_jacobian(computed, dE, sub_u[k],
                                                                                   local_variables.get());
                std::vector<dealii::types::global_dof_index> dofs(dE.n());
                cell->get_dof_indices(dofs);
                const auto &constraints = grid.assembler->get_discretization().get_constraints();
                // Every dof of the cell, also where the derivative happens to vanish: the sparsity follows the cell.
                for (size_t e = 0; e < n_extr; ++e)
                  if (owned[e])
                    for (unsigned int i = 0; i < dofs.size(); ++i)
                      add_condensed(rows[e], dofs[i], dE(e, i), k, constraints);
                differentiated = true;
              }
            if (!differentiated)
              grid.assembler->compute_extractors(computed, sub_u[k], local_variables.get(), true, false, postprocess);
            for (size_t e = 0; e < n_extr; ++e)
              if (owned[e]) extractors[e] = computed[e];
          });
          if (!jacobian) return false;

          std::set<dealii::types::global_dof_index> columns;
          for (size_t e = 0; e < n_extr; ++e) {
            dE_du[e].assign(rows[e].begin(), rows[e].end());
            for (const auto &term : rows[e])
              columns.insert(term.first);
          }
          if (columns == extractor_columns) return false;
          extractor_columns = std::move(columns);
          rebuild_sparsity();
          return true;
        }
      }

      void rebuild_sparsity()
      {
        dealii::DynamicSparsityPattern dsp(n_global);
        for_each_grid(*this, [&](auto k, const auto &grid) {
          maps[k].add_pattern(grid.assembler->get_sparsity_pattern_jacobian(), dsp);
        });
        for (dealii::types::global_dof_index row = 0; row < n_global; ++row)
          for (const auto column : extractor_columns)
            dsp.add(row, column);
        sparsity.copy_from(dsp);
      }

      void build_mass_matrix()
      {
        dealii::DynamicSparsityPattern dsp(n_global);
        for_each_grid(*this, [&](auto k, const auto &grid) {
          maps[k].add_pattern(grid.assembler->get_mass_matrix().get_sparsity_pattern(), dsp);
        });
        mass_sparsity.copy_from(dsp);
        mass_matrix.reinit(mass_sparsity);
        for_each_grid(*this,
                      [&](auto k, const auto &grid) { maps[k].add_matrix(grid.assembler->get_mass_matrix(), mass_matrix); });
      }

      std::tuple<Grid<Subs>...> all_grids;
      std::array<DofMap, n_grids> maps;
      dealii::types::global_dof_index n_global = 0;

      /// The vectors of every grid at the state of the last copy_in().
      mutable std::array<VectorType, n_grids> sub_u, sub_u_dot;
      std::tuple<typename Subs::SparseMatrixType...> sub_jacobians;
      /// Per grid and extractor: the derivative of the grid's residual by the extractor, see couple_extractors().
      std::tuple<std::array<typename Subs::VectorType, n_extr>...> dR_dE;

      /// The extractors all grids see, their derivatives by the global dofs, and the dofs these involve.
      Extractors extractors{};
      std::array<SparseRow, n_extr> dE_du;
      std::set<dealii::types::global_dof_index> extractor_columns;

      dealii::SparsityPattern sparsity, mass_sparsity;
      SparseMatrixType mass_matrix;

      std::vector<double> timings_reinit, timings_residual, timings_jacobian;
    };
  } // namespace MultiMesh
} // namespace DiFfRG
