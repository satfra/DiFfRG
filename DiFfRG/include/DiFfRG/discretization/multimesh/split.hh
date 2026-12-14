#pragma once

// DiFfRG
#include <DiFfRG/common/fixed_string.hh>
#include <DiFfRG/discretization/multimesh/assembler.hh>
#include <DiFfRG/discretization/multimesh/assembler_of.hh>
#include <DiFfRG/discretization/multimesh/config_overlay.hh>
#include <DiFfRG/discretization/multimesh/flowing_variables.hh>

// standard library
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace DiFfRG
{
  namespace Split
  {
    /**
     * @brief A grid of a Split::Discretization: the scheme on it (e.g. CG::Discretization), its mesh type, and the FE
     * functions it owns, by their names in the model's FEFunctionDescriptor.
     *
     * The grid's label, which names its output series and its parameter overlay `/discretization/grids/<label>`
     * (see MultiMesh::grid_config), is the names of its fields joined by "_".
     */
    template <template <typename...> class Scheme, typename Mesh_, FixedString... fields> struct Grid {
      static_assert(sizeof...(fields) > 0, "A grid must own at least one FE function.");
      using Mesh = Mesh_;
      template <typename Model> using Discretization = Scheme<Model, Mesh>;
      template <typename Model> using Assembler = typename MultiMesh::AssemblerOf<Discretization<Model>>::type;

      static std::vector<std::string> owned() { return {std::string(static_cast<const char *>(fields))...}; }
      static std::string label()
      {
        std::string result;
        for (const auto &name : owned())
          result += (result.empty() ? "" : "_") + name;
        return result;
      }
    };

    /**
     * @brief The FE functions of one model on several grids of the same field space, e.g. u on a fine mesh and h on
     * a coarse one:
     * @code
     * using Discretization = Split::Discretization<Model,
     *     Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "u">,
     *     Split::Grid<CG::Discretization, RectangularMeshSerial<1>, "h">>;
     * RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "u"))};
     * RectangularMeshSerial<1> mesh_h{Config::ConfigurationMesh<1>(MultiMesh::grid_config(config, "h"))};
     * Discretization discretization(mesh_u, mesh_h, config);
     * Split::Assembler<Discretization> assembler(discretization, model, config);
     * MultiMesh::FlowingVariables initial_condition(assembler);
     * initial_condition.interpolate();
     * @endcode
     * The model is written as for a single grid. Each equation is assembled on the grid owning its field, the other
     * fields being transferred there (see MultiMesh::Assembler); the grids may use different schemes. Every FE
     * function must be owned by exactly one grid. Grid 0 locates the EoM and computes the extractors, and writes
     * the main output series.
     */
    template <typename Model_, typename... Grids> class Discretization
    {
    public:
      using Model = Model_;
      static constexpr size_t n_grids = sizeof...(Grids);
      /// The multi-mesh assembler of Split::Assembler.
      using MultiMeshAssembler = MultiMesh::Assembler<typename Grids::template Assembler<Model>...>;

      /// One mesh per grid, which must outlive this object; each grid sees its MultiMesh::grid_config.
      Discretization(typename Grids::Mesh &...meshes, const ConfigTree &config)
          : discretizations(std::make_unique<typename Grids::template Discretization<Model>>(
                meshes, MultiMesh::grid_config(config, Grids::label()))...)
      {
        std::array<unsigned int, Model::Components::count_fe_functions()> owners{};
        [&]<size_t... k>(std::index_sequence<k...>) {
          (
              [&](const auto &owned) {
                for (size_t c = 0; c < owners.size(); ++c)
                  owners[c] += owned[c];
              }(owned_components<k>()),
              ...);
        }(std::make_index_sequence<n_grids>{});
        const auto names = Model::Components::FEFunction_Descriptor::get_names_vector();
        for (size_t c = 0; c < owners.size(); ++c)
          if (owners[c] != 1)
            throw std::invalid_argument("Split::Discretization: the FE function '" + names[c] + "' is owned by " +
                                        std::to_string(owners[c]) + " grids, it must be owned by exactly one.");
      }

      /// The discretization of grid @p k.
      template <size_t k> auto &grid() { return *std::get<k>(discretizations); }
      template <size_t k> const auto &grid() const { return *std::get<k>(discretizations); }
      /// The label of grid @p k.
      template <size_t k> static std::string label() { return std::tuple_element_t<k, std::tuple<Grids...>>::label(); }
      /// Which FE function components grid @p k owns.
      template <size_t k> static auto owned_components()
      {
        return MultiMesh::internal::component_mask<typename Model::Components::FEFunction_Descriptor>(
            std::tuple_element_t<k, std::tuple<Grids...>>::owned());
      }

    private:
      std::tuple<std::unique_ptr<typename Grids::template Discretization<Model>>...> discretizations;
    };

    /// The MultiMesh::Assembler of a Split::Discretization; see there.
    template <typename SplitDiscretization> class Assembler : public SplitDiscretization::MultiMeshAssembler
    {
      using Base = typename SplitDiscretization::MultiMeshAssembler;
      using Model = typename SplitDiscretization::Model;

    public:
      /// @p discretization and @p model must outlive the assembler.
      Assembler(SplitDiscretization &discretization, Model &model, const ConfigTree &config)
          : Assembler(discretization, model, config, std::make_index_sequence<SplitDiscretization::n_grids>{})
      {
      }

    private:
      template <size_t... k>
      Assembler(SplitDiscretization &discretization, Model &model, const ConfigTree &config,
                std::index_sequence<k...>)
          : Base(make_grid<k>(discretization, model, config)...)
      {
      }

      template <size_t k>
      static auto make_grid(SplitDiscretization &discretization, Model &model, const ConfigTree &config)
      {
        using Sub = typename Base::template SubAssembler<k>;
        const auto label = SplitDiscretization::template label<k>();
        MultiMesh::Grid<Sub> grid;
        grid.assembler =
            std::make_unique<Sub>(discretization.template grid<k>(), model, MultiMesh::grid_config(config, label));
        grid.label = label;
        grid.owned_fields = SplitDiscretization::template owned_components<k>();
        grid.owned_extractors.fill(k == 0);
        return grid;
      }
    };
  } // namespace Split
} // namespace DiFfRG
