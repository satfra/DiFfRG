#pragma once

// DiFfRG
#include <DiFfRG/discretization/FV/discretization.hh>
#include <DiFfRG/discretization/common/abstract_data.hh>
#include <DiFfRG/discretization/data/data.hh>
#include <DiFfRG/discretization/multimesh/assembler.hh>

// standard library
#include <type_traits>

namespace DiFfRG
{
  namespace MultiMesh
  {
    namespace internal
    {
      template <typename Discretization> struct FlowingVariablesOf {
        using type = FE::FlowingVariables<Discretization>;
      };
      template <typename... T> struct FlowingVariablesOf<FV::Discretization<T...>> {
        using type = FV::FlowingVariables<FV::Discretization<T...>>;
      };
    } // namespace internal

    /**
     * @brief State of a flow on a MultiMesh::Assembler: the own dofs of all grids (block 0) and the variables (block
     * 1, present only if the models have variables).
     *
     * Usage: `MultiMesh::FlowingVariables initial_condition(assembler); initial_condition.interpolate();`.
     */
    template <typename MultiMeshAssembler>
    class FlowingVariables : public AbstractFlowingVariables<double, dealii::Vector<double>>
    {
    public:
      /// Bind to @p assembler (kept by reference); call interpolate() to fill.
      FlowingVariables(const MultiMeshAssembler &assembler) : assembler(assembler) {}

      /**
       * @brief Size the state and set the initial condition: on every grid, its model's initial condition as for a
       * single grid (FE::FlowingVariables, or FV::FlowingVariables on a finite-volume grid), of which the grid's own
       * dofs are kept. The variables are those of grid 0's model.
       */
      void interpolate()
      {
        [&]<size_t... k>(std::index_sequence<k...>) { (interpolate_grid<k>(), ...); }(
            std::make_index_sequence<MultiMeshAssembler::n_grids>{});
      }

      virtual BlockVector<double> &data() override { return m_data; }
      virtual const BlockVector<double> &data() const override { return m_data; }
      virtual Vector<double> &spatial_data() override { return m_data.block(0); }
      virtual const Vector<double> &spatial_data() const override { return m_data.block(0); }
      virtual Vector<double> &variable_data() override
      {
        return m_data.block(DiFfRG::internal::variables_block(m_data));
      }
      virtual const Vector<double> &variable_data() const override
      {
        return m_data.block(DiFfRG::internal::variables_block(m_data));
      }

    private:
      template <size_t k> void interpolate_grid()
      {
        const auto &sub = *assembler.template grid<k>().assembler;
        using Discretization = std::remove_cvref_t<decltype(sub.get_discretization())>;
        typename internal::FlowingVariablesOf<Discretization>::type state(sub.get_discretization());
        state.interpolate(sub.get_model());
        if constexpr (k == 0) {
          const auto n_variables = state.data().n_blocks() > 1 ? state.data().block(1).size() : 0;
          std::vector<dealii::types::global_dof_index> blocks{assembler.n_dofs()};
          if (n_variables > 0) blocks.push_back(n_variables);
          m_data.reinit(blocks);
          if (n_variables > 0) m_data.block(1) = state.data().block(1);
        }
        const auto &map = assembler.dof_map(k);
        for (dealii::types::global_dof_index i = 0; i < map.size(); ++i)
          if (map.global[i] != DofMap::foreign) m_data.block(0)(map.global[i]) = state.spatial_data()(i);
      }

      const MultiMeshAssembler &assembler;
      BlockVector<double> m_data;
    };
  } // namespace MultiMesh
} // namespace DiFfRG
