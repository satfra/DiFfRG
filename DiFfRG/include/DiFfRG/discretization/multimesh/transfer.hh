#pragma once

// external libraries
#include <deal.II/base/bounding_box.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/rtree.h>

// standard library
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace DiFfRG
{
  namespace MultiMesh
  {
    /// A sparse linear combination of dofs: (dof, weight) pairs.
    using SparseRow = std::vector<std::pair<dealii::types::global_dof_index, double>>;

    namespace internal
    {
      /**
       * @brief The piecewise constant @p component of @p source as a FE_DGQ(1) field on @p linear, a DoFHandler on
       * the same triangulation: row m holds the weights of dof m of @p linear in the dofs of @p source.
       *
       * On each cell L the field is \f$u_L + g \cdot (x - x_L)\f$, with \f$x_L\f$ the centre and per direction d
       * the slope \f$g_d = (u_+ - u_-) / (x_{+,d} - x_{-,d})\f$ between the two face neighbours in direction d, or
       * between L and its one neighbour at the boundary. Unlimited, and exact for linear fields.
       */
      template <int dim>
      std::vector<SparseRow> linear_reconstruction(const dealii::DoFHandler<dim> &linear,
                                                   const dealii::DoFHandler<dim> &source, const unsigned int component)
      {
        using namespace dealii;
        const auto &fe = source.get_fe();
        unsigned int local = 0;
        while (fe.system_to_component_index(local).first != component)
          if (++local == fe.n_dofs_per_cell())
            throw std::invalid_argument("l2_transfer: the finite element has no such component.");
        std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell()), dofs_linear(linear.get_fe().n_dofs_per_cell());
        const auto dof_of = [&](const auto &cell) {
          cell->get_dof_indices(dofs);
          return dofs[local];
        };
        const auto &support = linear.get_fe().get_unit_support_points();

        std::vector<SparseRow> rows(linear.n_dofs());
        for (const auto &L : source.active_cell_iterators()) {
          const auto u_L = dof_of(L);
          const auto x_L = L->center();
          // The cells between which the slope of each direction is taken.
          std::array<std::pair<types::global_dof_index, Point<dim>>, 2 * dim> ends;
          for (unsigned int f = 0; f < 2 * dim; ++f) {
            ends[f] = {u_L, x_L};
            if (L->at_boundary(f)) continue;
            const auto N = L->neighbor(f);
            if (N->has_children())
              throw std::invalid_argument("l2_transfer: cannot reconstruct a piecewise constant field at hanging nodes.");
            ends[f] = {dof_of(N), N->center()};
          }
          const auto box = L->bounding_box();
          const typename DoFHandler<dim>::active_cell_iterator L_linear(&linear.get_triangulation(), L->level(),
                                                                        L->index(), &linear);
          L_linear->get_dof_indices(dofs_linear);
          for (unsigned int m = 0; m < dofs_linear.size(); ++m) {
            std::map<types::global_dof_index, double> row{{u_L, 1.}};
            for (int d = 0; d < dim; ++d) {
              const auto &[lo, x_lo] = ends[2 * d];
              const auto &[hi, x_hi] = ends[2 * d + 1];
              if (lo == hi) continue; // a single cell in direction d
              const double x = box.lower_bound(d) + box.side_length(d) * support[m][d];
              const double w = (x - x_L[d]) / (x_hi[d] - x_lo[d]);
              row[hi] += w;
              row[lo] -= w;
            }
            rows[dofs_linear[m]].assign(row.begin(), row.end());
          }
        }
        return rows;
      }
    } // namespace internal

    /**
     * @brief The L2 transfer of one FE component from a @p source DoFHandler to a @p target DoFHandler on another
     * mesh: row i, for each target dof i of @p target_component, holds the weights \f$w_j\f$ of
     * \f$u_{\rm target}(i) = \sum_j w_j\, u_{\rm source}(j)\f$; the other rows are empty.
     *
     * On every target cell \f$K\f$ the source field is L2-projected onto the target's shape functions \f$\phi_i\f$ of
     * the component, \f$P_K = M_K^{-1} B_K\f$ with \f$M_K = \int \phi_i \phi_{i'}\f$ and \f$B_K = \int \phi_i
     * \psi_j\f$ (\f$\psi_j\f$ the source shape functions), and a dof shared by several cells takes the mean of their
     * projections, weighted with the cell volumes. The integrals run over the overlaps of \f$K\f$ with the source
     * cells and are exact. So a source field that lies in the target space is transferred exactly (on identical
     * meshes P = 1), and a source field finer than the target is averaged over the target cells. Only the part of
     * \f$K\f$ covered by the source mesh counts; a target cell without overlap throws.
     *
     * A piecewise constant source component (cell averages, as of FV) is projected as its linear reconstruction
     * (internal::linear_reconstruction), the second-order field the averages stand for: the steps between the cells
     * would otherwise be resolved by a finer target.
     *
     * Both meshes must consist of axis-parallel boxes, as RectangularMesh does.
     */
    template <int dim>
    std::vector<SparseRow> l2_transfer(const dealii::DoFHandler<dim> &target, const unsigned int target_component,
                                       const dealii::DoFHandler<dim> &source, const unsigned int source_component)
    {
      using namespace dealii;
      using Cell = typename DoFHandler<dim>::active_cell_iterator;
      const auto &fe_t = target.get_fe(), &fe_s = source.get_fe();
      if (fe_s.base_element(fe_s.component_to_base_index(source_component).first).degree == 0) {
        DoFHandler<dim> linear(source.get_triangulation());
        linear.distribute_dofs(FE_DGQ<dim>(1));
        const auto reconstruction = internal::linear_reconstruction(linear, source, source_component);
        auto transfer = l2_transfer(target, target_component, linear, 0);
        for (auto &row : transfer) {
          std::map<types::global_dof_index, double> composed;
          for (const auto &[m, w] : row)
            for (const auto &[j, w_j] : reconstruction[m])
              composed[j] += w * w_j;
          row.clear();
          for (const auto &[j, w] : composed)
            if (std::abs(w) > 1e-13) row.emplace_back(j, w); // round-off, as of slopes cancelling on matching cells
        }
        return transfer;
      }
      const auto component_dofs = [](const FiniteElement<dim> &fe, const unsigned int c) {
        std::vector<unsigned int> local;
        for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
          if (fe.system_to_component_index(i).first == c) local.push_back(i);
        if (local.empty()) throw std::invalid_argument("l2_transfer: the finite element has no such component.");
        return local;
      };
      const auto local_t = component_dofs(fe_t, target_component), local_s = component_dofs(fe_s, source_component);
      const unsigned int n_t = local_t.size(), n_s = local_s.size();
      // Exact for the products in M (degree 2 p_t) and B (degree p_t + p_s) along every axis.
      const QGauss<dim> quadrature(std::max(fe_t.degree, fe_s.degree) + 1);
      const MappingQ1<dim> mapping;

      const auto box_of = [](const Cell &cell) {
        const auto box = cell->bounding_box();
        if (std::abs(box.volume() - cell->measure()) > 1e-10 * box.volume())
          throw std::invalid_argument("l2_transfer: the meshes must consist of axis-parallel boxes.");
        return box;
      };
      std::vector<std::pair<BoundingBox<dim>, Cell>> source_boxes;
      for (const auto &cell : source.active_cell_iterators())
        source_boxes.emplace_back(box_of(cell), cell);
      const auto tree = pack_rtree(source_boxes);

      std::vector<std::map<types::global_dof_index, double>> rows(target.n_dofs());
      std::vector<double> weight(target.n_dofs(), 0.);
      std::vector<types::global_dof_index> dofs_t(fe_t.n_dofs_per_cell()), dofs_s(fe_s.n_dofs_per_cell());
      std::vector<std::pair<BoundingBox<dim>, Cell>> overlapping;
      std::vector<Point<dim>> points(quadrature.size());

      for (const auto &K : target.active_cell_iterators()) {
        const auto box_K = box_of(K);
        overlapping.clear();
        tree.query(boost::geometry::index::intersects(box_K), std::back_inserter(overlapping));

        FullMatrix<double> M(n_t, n_t);
        std::vector<std::pair<Cell, FullMatrix<double>>> B;
        double covered = 0.;
        for (const auto &[box_L, L] : overlapping) {
          Point<dim> lo, hi;
          double volume = 1.;
          for (int d = 0; d < dim; ++d) {
            lo[d] = std::max(box_K.lower_bound(d), box_L.lower_bound(d));
            hi[d] = std::min(box_K.upper_bound(d), box_L.upper_bound(d));
            volume *= std::max(0., hi[d] - lo[d]);
          }
          if (volume <= 1e-12 * box_K.volume()) continue; // touching only
          covered += volume;

          for (unsigned int q = 0; q < quadrature.size(); ++q)
            for (int d = 0; d < dim; ++d)
              points[q][d] = lo[d] + (hi[d] - lo[d]) * quadrature.point(q)[d];
          std::vector<Point<dim>> unit_K(points.size()), unit_L(points.size());
          mapping.transform_points_real_to_unit_cell(K, points, unit_K);
          mapping.transform_points_real_to_unit_cell(L, points, unit_L);

          FullMatrix<double> B_L(n_t, n_s);
          std::vector<double> phi(n_t), psi(n_s);
          for (unsigned int q = 0; q < quadrature.size(); ++q) {
            const double w = quadrature.weight(q) * volume;
            for (unsigned int i = 0; i < n_t; ++i)
              phi[i] = fe_t.shape_value_component(local_t[i], unit_K[q], target_component);
            for (unsigned int j = 0; j < n_s; ++j)
              psi[j] = fe_s.shape_value_component(local_s[j], unit_L[q], source_component);
            for (unsigned int i = 0; i < n_t; ++i) {
              for (unsigned int i2 = 0; i2 < n_t; ++i2)
                M(i, i2) += w * phi[i] * phi[i2];
              for (unsigned int j = 0; j < n_s; ++j)
                B_L(i, j) += w * phi[i] * psi[j];
            }
          }
          B.emplace_back(L, std::move(B_L));
        }
        if (covered == 0.)
          throw std::runtime_error("l2_transfer: a cell of the target mesh does not overlap the source mesh.");

        M.gauss_jordan();
        K->get_dof_indices(dofs_t);
        FullMatrix<double> P(n_t, n_s);
        for (const auto &[L, B_L] : B) {
          L->get_dof_indices(dofs_s);
          M.mmult(P, B_L);
          for (unsigned int i = 0; i < n_t; ++i)
            for (unsigned int j = 0; j < n_s; ++j)
              rows[dofs_t[local_t[i]]][dofs_s[local_s[j]]] += covered * P(i, j);
        }
        for (unsigned int i = 0; i < n_t; ++i)
          weight[dofs_t[local_t[i]]] += covered;
      }

      std::vector<SparseRow> transfer(target.n_dofs());
      for (types::global_dof_index i = 0; i < target.n_dofs(); ++i)
        for (const auto &[j, w] : rows[i])
          // Round-off of the projection; the nodal weights themselves are O(1).
          if (std::abs(w) > 1e-13 * weight[i]) transfer[i].emplace_back(j, w / weight[i]);
      return transfer;
    }
  } // namespace MultiMesh
} // namespace DiFfRG
