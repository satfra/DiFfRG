#pragma once

// external libraries
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/vector.h>

// DiFfRG
#include <DiFfRG/discretization/common/cell_geometry.hh>

// standard library
#include <boost/signals2/connection.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace DiFfRG
{
  /// @brief The centre of the reference cell.
  template <int dim> dealii::Point<dim> unit_cell_centre()
  {
    dealii::Point<dim> centre;
    for (uint d = 0; d < dim; ++d)
      centre[d] = 0.5;
    return centre;
  }

  /// @brief One cell's worth of a SolutionSample.
  template <int dim, typename NumberType> struct SolutionSampleEntry {
    /// Cell centre.
    dealii::Point<dim> point;
    /// Smallest face-normal width of the cell, i.e. the local grid spacing.
    double cell_width;
    /// Solution values at `point`, one per component.
    std::vector<NumberType> values;
    /// Solution gradients at `point`, one per component.
    std::vector<dealii::Tensor<1, dim, NumberType>> gradients;
  };

  /**
   * @brief The solution sampled at the centre of every active cell; handed to a model's `extractor_point`.
   *
   * Lets a model locate features defined by comparing neighbouring cells (a shock, a kink, the edge of a plateau),
   * which the pointwise EoM field cannot express; see HasExtractorPoint.
   *
   * Entries are sorted lexicographically by their centre (first coordinate first). In one dimension they run left to
   * right and neighbouring entries are neighbouring cells; in higher dimensions neighbouring entries need not be
   * adjacent. The sample is identical on every MPI rank.
   */
  template <int dim, typename NumberType> class SolutionSample
  {
  public:
    using Entry = SolutionSampleEntry<dim, NumberType>;

    /// An empty sample.
    SolutionSample() = default;
    /// Take @p entries (each with @p n_components values and gradients) and sort them by centre.
    SolutionSample(std::vector<Entry> entries, const uint n_components)
        : entries(std::move(entries)), m_n_components(n_components)
    {
      std::sort(this->entries.begin(), this->entries.end(), [](const Entry &a, const Entry &b) {
        for (uint d = 0; d < dim; ++d)
          if (a.point[d] != b.point[d]) return a.point[d] < b.point[d];
        return false;
      });
    }

    /// Number of entries, i.e. of active cells.
    size_t size() const { return entries.size(); }
    /// Whether there are no entries.
    bool empty() const { return entries.empty(); }
    /// Number of solution components per entry (the length of Entry::values and Entry::gradients).
    uint n_components() const { return m_n_components; }

    /// The @p i-th entry in sorted order.
    const Entry &operator[](const size_t i) const { return entries[i]; }
    /// Iterate over the entries in sorted order.
    auto begin() const { return entries.begin(); }
    /// End of the entries.
    auto end() const { return entries.end(); }

    /**
     * @brief Replace the gradients by differences of neighbouring entries: central inside, one-sided at the ends.
     *
     * One dimension only (a no-op otherwise). Used for FV solutions, whose cell-wise constant shape functions have
     * no gradient. Unrelated to the limited slopes of the FV scheme.
     */
    void compute_central_difference_gradients()
    {
      if constexpr (dim != 1) return;
      if (entries.size() < 2) return;
      for (size_t i = 0; i < entries.size(); ++i) {
        const size_t lo = (i == 0) ? 0 : i - 1;
        const size_t hi = std::min(i + 1, entries.size() - 1);
        const double dx = entries[hi].point[0] - entries[lo].point[0];
        for (uint c = 0; c < m_n_components; ++c)
          entries[i].gradients[c][0] = dx != 0. ? (entries[hi].values[c] - entries[lo].values[c]) / dx : NumberType(0.);
      }
    }

  private:
    template <int, typename> friend class SolutionSampleCache;
    std::vector<Entry> entries;
    uint m_n_components = 0;
  };

  /**
   * @brief Whether @p Model chooses the point at which its extractors are evaluated.
   *
   * By default, Model::extract is evaluated at the EoM point (get_EoM_result). A model that wants
   * another point implements
   *
   * ```cpp
   * template <int dim, typename NT>
   * Point<dim> extractor_point(const Point<dim> &EoM, const SolutionSample<dim, NT> &sample) const;
   * ```
   *
   * and returns it; returning @p EoM gives the default. Only extract() is affected; the readouts stay at their EoM.
   * def::AbstractModel has no default implementation, so the sample is built only for models that declare one.
   */
  template <typename Model, int dim, typename NumberType>
  concept HasExtractorPoint =
      requires(const Model &model, const dealii::Point<dim> &EoM, const SolutionSample<dim, NumberType> &sample) {
        { model.template extractor_point<dim, NumberType>(EoM, sample) } -> std::convertible_to<dealii::Point<dim>>;
      };

  /**
   * @brief Whether @p Model's EoM takes the variables as a third argument, `EoM(x, u, variables)`; see
   * def::AbstractModel::EoM.
   */
  template <typename Model, typename Point, typename Values, typename Variables>
  concept EoMReadsVariables = requires(const Model &model, const Point &x, const Values &u,
                                       const Variables &variables) { model.EoM(x, u, variables); };

  /**
   * @brief Whether @p Model can ask the timestepper for a restart.
   *
   * A model whose flow has a discontinuity in time (e.g. its extractors switching between two minima at a
   * first-order transition) implements
   *
   * ```cpp
   * template <int dim, typename NT>
   * bool needs_restart(double t, const Point<dim> &EoM, const SolutionSample<dim, NT> &sample) const;
   * ```
   *
   * The implicit timesteppers call it once per accepted step, with the accepted state, and on true restart the
   * integration at @p t without its step history (see AbstractAssembler::needs_restart). Since it only ever sees
   * accepted states, it is the place to make the decision that causes the discontinuity: the model may change its
   * state there, and every evaluation after the restart sees the new state.
   */
  template <typename Model, int dim, typename NumberType>
  concept HasNeedsRestart = requires(const Model &model, const double t, const dealii::Point<dim> &EoM,
                                     const SolutionSample<dim, NumberType> &sample) {
    { model.template needs_restart<dim, NumberType>(t, EoM, sample) } -> std::convertible_to<bool>;
  };

  /**
   * @brief Build a SolutionSample over the active cells of @p dof_handler, with values and gradients from @p fill.
   *
   * @param dof_handler Its active cells are the cells of the sample.
   * @param mapping Maps the reference cell to the cells, for the sample points.
   * @param n_components Number of components sampled per point.
   * @param fill `void(cell, point, std::vector<NumberType> &values, std::vector<Tensor<1,dim,NumberType>> &gradients)`,
   *             with both output vectors pre-sized to @p n_components.
   */
  template <int dim, typename NumberType, typename FillFUN>
  SolutionSample<dim, NumberType> make_solution_sample(const dealii::DoFHandler<dim> &dof_handler,
                                                       const dealii::Mapping<dim> &mapping, const uint n_components,
                                                       const FillFUN &fill)
  {
    std::vector<SolutionSampleEntry<dim, NumberType>> entries;
    entries.reserve(dof_handler.get_triangulation().n_active_cells());

    for (const auto &cell : dof_handler.active_cell_iterators()) {
      SolutionSampleEntry<dim, NumberType> entry;
      entry.point = mapping.transform_unit_to_real_cell(cell, unit_cell_centre<dim>());
      entry.cell_width = internal::cell_width(cell);
      entry.values.resize(n_components);
      entry.gradients.resize(n_components);
      fill(cell, entry.point, entry.values, entry.gradients);
      entries.push_back(std::move(entry));
    }

    return SolutionSample<dim, NumberType>(std::move(entries), n_components);
  }

  namespace internal
  {
    /// Whether a triangulation changed since watch(); copies share the flag.
    class TriangulationWatch
    {
    public:
      template <int dim> void watch(const dealii::Triangulation<dim> &triangulation)
      {
        auto state = std::make_shared<State>();
        state->connection = triangulation.signals.any_change.connect([flag = &state->changed]() { *flag = true; });
        this->state = std::move(state);
      }
      bool unchanged() const { return state && !state->changed && state->connection.connected(); }

    private:
      struct State {
        bool changed = false;
        boost::signals2::scoped_connection connection;
      };
      std::shared_ptr<State> state;
    };
  } // namespace internal

  /**
   * @brief A SolutionSample kept across calls. Its cells, centres, widths and order depend on the mesh only, so a
   * refill costs one pass over the cells; the same `fill` then gives the same sample as make_solution_sample().
   * Rebuilt after any change of the triangulation.
   */
  template <int dim, typename NumberType> class SolutionSampleCache
  {
  public:
    /// The sample of make_solution_sample(@p dof_handler, @p mapping, @p n_components, @p fill).
    template <typename FillFUN>
    SolutionSample<dim, NumberType> &fill(const dealii::DoFHandler<dim> &dof_handler,
                                          const dealii::Mapping<dim> &mapping, const uint n_components,
                                          const FillFUN &fill_cell)
    {
      if (!describes(dof_handler, mapping, n_components)) {
        build(dof_handler, mapping, n_components, fill_cell);
        return sample;
      }
      for (uint i = 0; i < cells.size(); ++i) {
        auto &entry = sample.entries[i];
        std::fill(entry.values.begin(), entry.values.end(), NumberType());
        std::fill(entry.gradients.begin(), entry.gradients.end(), dealii::Tensor<1, dim, NumberType>());
        fill_cell(cells[i], entry.point, entry.values, entry.gradients);
      }
      return sample;
    }

  private:
    bool describes(const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping,
                   const uint n_components) const
    {
      return reusable && watch.unchanged() && dof_handler_address == &dof_handler && mapping_address == &mapping &&
             sample.n_components() == n_components && cells.size() == dof_handler.get_triangulation().n_active_cells();
    }

    template <typename FillFUN>
    void build(const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping, const uint n_components,
               const FillFUN &fill_cell)
    {
      sample = make_solution_sample<dim, NumberType>(dof_handler, mapping, n_components, fill_cell);
      // The cells in the sample's order. The order is unique if the centres are distinct; otherwise rebuild always.
      std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator> unsorted;
      std::vector<dealii::Point<dim>> centres;
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        unsorted.push_back(cell);
        centres.push_back(mapping.transform_unit_to_real_cell(cell, unit_cell_centre<dim>()));
      }
      std::vector<uint> order(unsorted.size());
      std::iota(order.begin(), order.end(), 0u);
      std::sort(order.begin(), order.end(), [&](const uint a, const uint b) {
        for (uint d = 0; d < dim; ++d)
          if (centres[a][d] != centres[b][d]) return centres[a][d] < centres[b][d];
        return false;
      });
      cells.clear();
      reusable = order.size() == sample.size();
      for (uint i = 0; i < order.size() && reusable; ++i) {
        reusable = sample[i].point == centres[order[i]] && (i == 0 || centres[order[i]] != centres[order[i - 1]]);
        cells.push_back(unsorted[order[i]]);
      }
      dof_handler_address = &dof_handler;
      mapping_address = &mapping;
      watch.watch(dof_handler.get_triangulation());
    }

    SolutionSample<dim, NumberType> sample;
    std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator> cells;
    const void *dof_handler_address = nullptr;
    const void *mapping_address = nullptr;
    bool reusable = false;
    internal::TriangulationWatch watch;
  };

  /**
   * @brief The shape function values and gradients at every cell centre, as FEValues computes them there; for
   * CellCentreReadout. Rebuilt after any change of the triangulation.
   */
  template <int dim> class CellCentreShapes
  {
  public:
    /// Whether the tables hold @p dof_handler's element on its current mesh, mapped by @p mapping.
    bool describes(const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping) const
    {
      return watch.unchanged() && dof_handler_address == &dof_handler && mapping_address == &mapping &&
             fe_name == dof_handler.get_fe().get_name() && n_cells == dof_handler.get_triangulation().n_active_cells();
    }

    /// Fill the tables, unless they would exceed @p max_entries doubles; returns whether they are filled.
    bool build(const dealii::DoFHandler<dim> &dof_handler, const dealii::Mapping<dim> &mapping,
               const size_t max_entries = size_t(1) << 23)
    {
      const auto &fe = dof_handler.get_fe();
      n_dofs = fe.n_dofs_per_cell();
      n_cells = dof_handler.get_triangulation().n_active_cells();
      values.clear();
      gradients.clear();
      if (!fe.is_primitive() || n_cells * n_dofs * (1 + dim) > max_entries) return false;
      values.resize(n_cells * n_dofs);
      gradients.resize(n_cells * n_dofs);
      const dealii::QMidpoint<dim> midpoint;
      dealii::FEValues<dim> fe_values(mapping, fe, midpoint, dealii::update_values | dealii::update_gradients);
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        fe_values.reinit(cell);
        const size_t offset = cell->active_cell_index() * n_dofs;
        for (uint i = 0; i < n_dofs; ++i) {
          values[offset + i] = fe_values.shape_value(i, 0);
          gradients[offset + i] = fe_values.shape_grad(i, 0);
        }
      }
      dof_handler_address = &dof_handler;
      mapping_address = &mapping;
      fe_name = fe.get_name();
      watch.watch(dof_handler.get_triangulation());
      return true;
    }

    const double *cell_values(const size_t cell) const { return &values[cell * n_dofs]; }
    const dealii::Tensor<1, dim> *cell_gradients(const size_t cell) const { return &gradients[cell * n_dofs]; }

  private:
    std::vector<double> values;
    std::vector<dealii::Tensor<1, dim>> gradients;
    size_t n_dofs = 0, n_cells = 0;
    const void *dof_handler_address = nullptr;
    const void *mapping_address = nullptr;
    std::string fe_name;
    internal::TriangulationWatch watch;
  };

  /**
   * @brief The values and gradients of the FE solution at a cell centre, as the `fill` of make_solution_sample().
   * For DG0 they are read from the dofs directly, as FEValues computes them there: the value itself (zero dofs
   * skipped) and a zero gradient, NaN for a nonfinite value. With @p shapes (built for this element and mesh) the
   * other elements sum the tabulated shape functions as FEValues::get_function_values/gradients do; the results
   * agree with FEValues up to the compiler's contraction of multiply-adds.
   */
  template <int dim, typename VectorType> class CellCentreReadout
  {
  public:
    using NumberType = typename VectorType::value_type;

    CellCentreReadout(const VectorType &solution, const dealii::DoFHandler<dim> &dof_handler,
                      const dealii::Mapping<dim> &mapping, const CellCentreShapes<dim> *shapes = nullptr)
        : solution(solution), fe(dof_handler.get_fe()), dg0(is_dg0(fe)),
          shapes(shapes != nullptr && shapes->describes(dof_handler, mapping) ? shapes : nullptr),
          indices(fe.n_dofs_per_cell())
    {
      if (dg0 || this->shapes) return;
      fe_values.emplace(mapping, fe, midpoint, dealii::update_values | dealii::update_gradients);
      cell_values.assign(1, dealii::Vector<NumberType>(fe.n_components()));
      cell_gradients.assign(1, std::vector<dealii::Tensor<1, dim, NumberType>>(fe.n_components()));
    }

    template <typename Cell>
    void operator()(const Cell &cell, const dealii::Point<dim> &, std::vector<NumberType> &values,
                    std::vector<dealii::Tensor<1, dim, NumberType>> &gradients) const
    {
      if (dg0) {
        cell->get_dof_indices(indices);
        for (uint i = 0; i < indices.size(); ++i) {
          const NumberType value = solution[indices[i]];
          if (value == NumberType(0)) continue;
          const uint c = fe.system_to_component_index(i).first;
          values[c] = value;
          if (!std::isfinite(value))
            for (uint d = 0; d < dim; ++d)
              gradients[c][d] = std::numeric_limits<double>::quiet_NaN();
        }
        return;
      }
      if (shapes) {
        cell->get_dof_indices(indices);
        const double *shape_values = shapes->cell_values(cell->active_cell_index());
        const auto *shape_gradients = shapes->cell_gradients(cell->active_cell_index());
        for (uint i = 0; i < indices.size(); ++i) {
          const NumberType value = solution[indices[i]];
          if (value == NumberType(0)) continue;
          const uint c = fe.system_to_component_index(i).first;
          values[c] += value * shape_values[i];
          gradients[c] += value * shape_gradients[i];
        }
        return;
      }
      fe_values->reinit(cell);
      fe_values->get_function_values(solution, cell_values);
      fe_values->get_function_gradients(solution, cell_gradients);
      for (uint c = 0; c < values.size(); ++c) {
        values[c] = cell_values[0][c];
        gradients[c] = cell_gradients[0][c];
      }
    }

  private:
    static bool is_dg0(const dealii::FiniteElement<dim> &fe)
    {
      if (!fe.is_primitive() || fe.n_dofs_per_cell() != fe.n_components()) return false;
      for (uint b = 0; b < fe.n_base_elements(); ++b)
        if (fe.base_element(b).degree != 0 || dynamic_cast<const dealii::FE_DGQ<dim> *>(&fe.base_element(b)) == nullptr)
          return false;
      return true;
    }

    const VectorType &solution;
    const dealii::FiniteElement<dim> &fe;
    const bool dg0;
    const CellCentreShapes<dim> *shapes;
    // Scratch of operator().
    mutable std::vector<dealii::types::global_dof_index> indices;
    const dealii::QMidpoint<dim> midpoint;
    mutable std::optional<dealii::FEValues<dim>> fe_values;
    mutable std::vector<dealii::Vector<NumberType>> cell_values;
    mutable std::vector<std::vector<dealii::Tensor<1, dim, NumberType>>> cell_gradients;
  };

  /**
   * @brief Build a SolutionSample by evaluating the FE solution at each cell centre. For a cell-wise constant (DG0/FV)
   * solution the gradients are zero.
   */
  template <int dim, typename VectorType>
  SolutionSample<dim, typename VectorType::value_type> make_solution_sample(const VectorType &solution,
                                                                            const dealii::DoFHandler<dim> &dof_handler,
                                                                            const dealii::Mapping<dim> &mapping)
  {
    CellCentreReadout<dim, VectorType> readout(solution, dof_handler, mapping);
    return make_solution_sample<dim, typename VectorType::value_type>(dof_handler, mapping,
                                                                      dof_handler.get_fe().n_components(), readout);
  }
} // namespace DiFfRG
