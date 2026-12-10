#pragma once

#include <DiFfRG/discretization/FV/reconstruction.hh>
#include <DiFfRG/discretization/common/eom.hh>

namespace DiFfRG::FV
{
  /** Continuous Q1 EoM readout from unlimited affine fits to cell-average face stencils.
   *
   * Both the real-cell fits and the virtual cells contributing to exterior vertices use the model's
   * boundary extension. In particular, completing only the real stencil would leave a one-sided vertex
   * average, which can break reflection symmetry again. FE/DG reconstruction does not use this class.
   * Geometry and least-squares maps are cached; model-filled values are refreshed on every application.
   */
  template <int dim, typename NumberType, size_t n_components> class EoMReconstruction
  {
    static_assert(dim == 1 || dim == 2);
    using Stencil = CellStencilData<dim, NumberType, n_components>;
    using Iterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
    static constexpr unsigned int vertices = dealii::GeometryInfo<dim>::vertices_per_cell;
    static constexpr unsigned int samples = 1 + 2 * dim;

    struct Fit {
      std::array<dealii::Point<dim>, samples> positions;
      Eigen::MatrixXd map;
      double scale = 1.;
      bool initialized = false, full_rank = false;

      void refresh(const Stencil &stencil)
      {
        std::array<dealii::Point<dim>, samples> next;
        next[0] = stencil.cell.x;
        for (unsigned int f = 0; f < 2 * dim; ++f)
          next[f + 1] = stencil.neighbor_x[f];
        if (initialized && next == positions) return;
        positions = next;
        initialized = true;
        scale = 0.;
        for (const auto &p : positions)
          scale = std::max(scale, p.distance(positions[0]));
        scale = std::max(scale, std::numeric_limits<double>::epsilon());
        Eigen::MatrixXd design(samples, dim + 1);
        for (unsigned int i = 0; i < samples; ++i) {
          design(i, 0) = 1.;
          for (unsigned int d = 0; d < dim; ++d)
            design(i, d + 1) = (positions[i][d] - positions[0][d]) / scale;
        }
        const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
        full_rank = qr.rank() == dim + 1;
        if (full_rank) map = qr.solve(Eigen::MatrixXd::Identity(samples, samples));
      }

      std::array<NumberType, n_components> value(const Stencil &stencil, const dealii::Point<dim> &point) const
      {
        if (!full_rank) return stencil.cell.u;
        std::array<NumberType, n_components> result{};
        for (unsigned int i = 0; i < samples; ++i) {
          double weight = map(0, i);
          for (unsigned int d = 0; d < dim; ++d)
            weight += (point[d] - positions[0][d]) / scale * map(d + 1, i);
          const auto &u = i == 0 ? stencil.cell.u : stencil.neighbor_u[i - 1];
          for (unsigned int c = 0; c < n_components; ++c)
            result[c] += weight * u[c];
        }
        return result;
      }
    };
    struct CellGeometry {
      Iterator cell;
      std::array<dealii::Point<dim>, vertices> points;
      std::vector<dealii::types::global_dof_index> dofs;
      std::array<Fit, 1 + 2 * dim + vertices> fits;
    };

  public:
    EoMReconstruction(const dealii::DoFHandler<dim> &source, const dealii::Mapping<dim> &mapping)
        : source(&source), mapping(&mapping)
    {
      const dealii::FE_Q<dim> scalar(1);
      finite_element = std::make_shared<dealii::FESystem<dim>>(scalar, n_components);
      dof_handler =
          std::make_shared<dealii::DoFHandler<dim>>(DiFfRG::internal::serial_mirror(source.get_triangulation()));
      dof_handler->distribute_dofs(*finite_element);
      cells.resize(source.get_triangulation().n_active_cells());
      for (const auto &cell : source.active_cell_iterators()) {
        auto &geometry = cells[cell->active_cell_index()];
        geometry.cell = cell;
        geometry.dofs.resize(finite_element->n_dofs_per_cell());
        DiFfRG::internal::matching_dof_cell(*dof_handler, cell)->get_dof_indices(geometry.dofs);
        for (unsigned int v = 0; v < vertices; ++v)
          geometry.points[v] = mapping.transform_unit_to_real_cell(cell, scalar.get_unit_support_points()[v]);
      }
      dealii::DoFTools::make_hanging_node_constraints(*dof_handler, constraints);
      constraints.close();
      connection = source.get_triangulation().signals.any_change.connect([this] { stale = true; });
    }

    bool describes(const dealii::DoFHandler<dim> &other, const dealii::Mapping<dim> &other_mapping) const
    {
      return !stale && connection.connected() && source == &other && mapping == &other_mapping;
    }

    template <typename VectorType, typename Model>
    DiFfRG::internal::ContinuousEoMState<dim, NumberType>
    apply(const VectorType &solution, const MeshReconstruction<dim, NumberType, n_components> &reconstruction,
          const Model &model)
    {
      using namespace KurganovTadmor::internal;
      DiFfRG::internal::ContinuousEoMState<dim, NumberType> result{finite_element, dof_handler};
      result.values.reinit(dof_handler->n_dofs());
      std::vector<unsigned int> contributions(result.values.size(), 0);
      for (auto &geometry : cells) {
        const auto &cell = geometry.cell;
        Stencil physical;
        reconstruction.fill_cell_stencil(cell->active_cell_index(), solution, model, physical);
        const auto add = [&](const Stencil &stencil, const unsigned int fit_index, const auto &include_vertex) {
          auto &fit = geometry.fits[fit_index];
          fit.refresh(stencil);
          result.full_rank = result.full_rank && fit.full_rank;
          for (unsigned int v = 0; v < vertices; ++v) {
            if (!include_vertex(v)) continue;
            const auto value = fit.value(stencil, geometry.points[v]);
            for (unsigned int c = 0; c < n_components; ++c) {
              const auto dof = geometry.dofs[finite_element->component_to_system_index(c, v)];
              result.values[dof] += value[c];
              ++contributions[dof];
            }
          }
        };
        add(physical, 0, [](unsigned int) { return true; });
        const auto on_face = [&](unsigned int v, unsigned int f) {
          for (const auto fv : cell->face(f)->vertex_indices())
            if (cell->face(f)->vertex_index(fv) == cell->vertex_index(v)) return true;
          return false;
        };
        for (unsigned int f = 0; f < 2 * dim; ++f) {
          if (!cell->at_boundary(f)) continue;
          auto boundary = reconstruction.template boundary_reconstruction_stencil<NumberType>(cell->active_cell_index(),
                                                                                              f, solution);
          const auto sides =
              make_model_boundary_reconstruction_side_stencils(boundary, physical, cell->face(f)->center(), model);
          add(sides.second, 1 + f, [&](unsigned int v) { return on_face(v, f); });
        }
        if constexpr (dim == 2) {
          // Four surrounding fits at a corner: real, two face ghosts, and the composed diagonal ghost.
          for (unsigned int v = 0; v < vertices; ++v) {
            std::vector<unsigned int> faces;
            for (unsigned int f = 0; f < 2 * dim; ++f)
              if (cell->at_boundary(f) && on_face(v, f)) faces.push_back(f);
            if (faces.size() != 2) continue;
            Stencil corner{};
            for (unsigned int i = 0; i < 2; ++i) {
              auto boundary = reconstruction.template boundary_reconstruction_stencil<NumberType>(
                  cell->active_cell_index(), faces[i], solution);
              apply_boundary_reconstruction_stencil(boundary.primary, physical, model);
              const auto line = make_composed_corner_boundary_stencil(boundary, faces[1 - i], physical, model);
              if (i == 0) {
                corner.cell.x = line.x[line.ghost_center];
                corner.cell.u = line.u[line.ghost_center];
              } else {
                const double tolerance = 128. * std::numeric_limits<double>::epsilon();
                AssertThrow(corner.cell.x.distance(line.x[line.ghost_center]) <=
                                tolerance * std::max(1., corner.cell.x.norm()),
                            dealii::ExcMessage("FV EoM corner boundary extensions have inconsistent coordinates."));
                for (unsigned int c = 0; c < n_components; ++c)
                  AssertThrow(std::abs(corner.cell.u[c] - line.u[line.ghost_center][c]) <=
                                  tolerance * std::max({1., std::abs(corner.cell.u[c]),
                                                        std::abs(line.u[line.ghost_center][c])}),
                              dealii::ExcMessage("FV EoM boundary policies must give consistent corner values."));
              }
              const unsigned int axis = faces[i] / 2;
              corner.neighbor_x[2 * axis] = line.x[line.ghost_left];
              corner.neighbor_u[2 * axis] = line.u[line.ghost_left];
              corner.neighbor_x[2 * axis + 1] = line.x[line.ghost_right];
              corner.neighbor_u[2 * axis + 1] = line.u[line.ghost_right];
            }
            add(corner, 1 + 2 * dim + v, [v](unsigned int other) { return other == v; });
          }
        }
      }
      for (unsigned int i = 0; i < result.values.size(); ++i)
        result.values[i] /= contributions[i];
      constraints.distribute(result.values);
      return result;
    }

  private:
    const dealii::DoFHandler<dim> *source;
    const dealii::Mapping<dim> *mapping;
    std::shared_ptr<dealii::FiniteElement<dim>> finite_element;
    std::shared_ptr<dealii::DoFHandler<dim>> dof_handler;
    dealii::AffineConstraints<NumberType> constraints;
    std::vector<CellGeometry> cells;
    bool stale = false;
    boost::signals2::scoped_connection connection;
  };
} // namespace DiFfRG::FV
