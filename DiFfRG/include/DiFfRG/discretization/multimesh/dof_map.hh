#pragma once

// DiFfRG
#include <DiFfRG/discretization/multimesh/transfer.hh>

// external libraries
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

// standard library
#include <vector>

namespace DiFfRG
{
  namespace MultiMesh
  {
    /**
     * @brief How the dofs of one grid of a multi-mesh system relate to the global state vector.
     *
     * An own dof (of a field the grid owns) is one global dof. A foreign dof (of a field owned by another grid) is a
     * fixed linear combination of global dofs plus a constant: the transfer from the owning grid, with the owner's
     * constraints already applied. Writing the grid's vector as \f$u = A\,u_{\rm global} + b\f$, its residual enters
     * the global one through its own rows only, and its jacobian \f$J\f$ as \f$S J A\f$ (S: the own rows), which is
     * the exact derivative of the global residual.
     */
    struct DofMap {
      static constexpr auto foreign = dealii::numbers::invalid_dof_index;

      /// Global index of every own dof of the grid; DofMap::foreign for a foreign dof.
      std::vector<dealii::types::global_dof_index> global;
      /// Every dof of the grid as a combination of global dofs (an own dof: itself with weight 1) ...
      std::vector<SparseRow> rows;
      /// ... plus a constant.
      std::vector<double> constants;

      dealii::types::global_dof_index size() const { return global.size(); }

      /// @p sub = A @p global_vector (+ b if @p with_constants).
      void copy_in(const dealii::Vector<double> &global_vector, dealii::Vector<double> &sub,
                   const bool with_constants) const
      {
        sub.reinit(size());
        for (dealii::types::global_dof_index i = 0; i < size(); ++i) {
          double value = with_constants ? constants[i] : 0.;
          for (const auto &[g, w] : rows[i])
            value += w * global_vector(g);
          sub(i) = value;
        }
      }

      /// @p global_vector += the own rows of @p sub.
      void add_own(const dealii::Vector<double> &sub, dealii::Vector<double> &global_vector) const
      {
        for (dealii::types::global_dof_index i = 0; i < size(); ++i)
          if (global[i] != foreign) global_vector(global[i]) += sub(i);
      }

      /// @p global_matrix += S @p sub A.
      void add_matrix(const dealii::SparseMatrix<double> &sub, dealii::SparseMatrix<double> &global_matrix) const
      {
        for (dealii::types::global_dof_index i = 0; i < size(); ++i) {
          if (global[i] == foreign) continue;
          for (auto entry = sub.begin(i); entry != sub.end(i); ++entry)
            if (entry->value() != 0.)
              for (const auto &[g, w] : rows[entry->column()])
                global_matrix.add(global[i], g, w * entry->value());
        }
      }

      /// The pattern of add_matrix() for a matrix of pattern @p sub.
      void add_pattern(const dealii::SparsityPattern &sub, dealii::DynamicSparsityPattern &global_pattern) const
      {
        for (dealii::types::global_dof_index i = 0; i < size(); ++i) {
          if (global[i] == foreign) continue;
          for (auto entry = sub.begin(i); entry != sub.end(i); ++entry)
            for (const auto &term : rows[entry->column()])
              global_pattern.add(global[i], term.first);
        }
      }
    };
  } // namespace MultiMesh
} // namespace DiFfRG
