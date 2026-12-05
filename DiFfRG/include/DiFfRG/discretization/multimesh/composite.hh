#pragma once

// DiFfRG
#include <DiFfRG/discretization/multimesh/assembler.hh>
#include <DiFfRG/discretization/multimesh/assembler_of.hh>
#include <DiFfRG/discretization/multimesh/config_overlay.hh>
#include <DiFfRG/discretization/multimesh/flowing_variables.hh>

// standard library
#include <array>
#include <memory>
#include <string>

namespace DiFfRG
{
  namespace Composite
  {
    /// A grid of a Composite::Assembler: a discretization with its model, and the grid's label.
    template <typename Discretization_, typename Model_> struct Part {
      using Discretization = Discretization_;
      using Model = Model_;
      using Assembler = typename MultiMesh::AssemblerOf<Discretization>::type;

      Discretization &discretization;
      Model &model;
      std::string label;
    };

    /// A grid of a Composite::Assembler; @p discretization and @p model must outlive the assembler.
    template <typename Discretization, typename Model>
    Part<Discretization, Model> part(Discretization &discretization, Model &model, std::string label)
    {
      return {discretization, model, std::move(label)};
    }

    /**
     * @brief Several models on their own grids, coupled only through the extractors and the variables:
     * @code
     * const auto config_u = MultiMesh::grid_config(config, "mesons");
     * const auto config_v = MultiMesh::grid_config(config, "diquarks");
     * RectangularMeshSerial<1> mesh_u{Config::ConfigurationMesh<1>(config_u)};
     * RectangularMeshSerial<2> mesh_v{Config::ConfigurationMesh<2>(config_v)};
     * CG::Discretization<Mesons, RectangularMeshSerial<1>> discretization_u(mesh_u, config_u);
     * FV::Discretization<Diquarks, RectangularMeshSerial<2>> discretization_v(mesh_v, config_v);
     * Composite::Assembler assembler(config, Composite::part(discretization_u, mesons, "mesons"),
     *                                Composite::part(discretization_v, diquarks, "diquarks"));
     * MultiMesh::FlowingVariables initial_condition(assembler);
     * initial_condition.interpolate();
     * @endcode
     * The grids may use different schemes and dimensions. All models declare the same ExtractorDescriptor and
     * VariableDescriptor; each extractor is computed by the one model that lists it in `static constexpr std::array
     * owned_extractors` (by name), at that model's EoM, and every model sees all of them. The variables and the
     * readouts are those of the first model; the dt_variables of the others are not used. Each grid is assembled
     * with MultiMesh::grid_config(config, label). See MultiMesh::Assembler.
     */
    template <typename... Parts> class Assembler : public MultiMesh::Assembler<typename Parts::Assembler...>
    {
      using Base = MultiMesh::Assembler<typename Parts::Assembler...>;

    public:
      Assembler(const ConfigTree &config, const Parts &...parts) : Base(make_grid(config, parts)...) {}

    private:
      template <typename P> static auto make_grid(const ConfigTree &config, const P &part)
      {
        using Model = typename P::Model;
        MultiMesh::Grid<typename P::Assembler> grid;
        grid.assembler = std::make_unique<typename P::Assembler>(part.discretization, part.model,
                                                                 MultiMesh::grid_config(config, part.label));
        grid.label = part.label;
        grid.owned_fields.fill(true);
        if constexpr (requires { Model::owned_extractors; })
          grid.owned_extractors =
              MultiMesh::internal::component_mask<typename Model::Components::Extractor_Descriptor>(
                  Model::owned_extractors);
        return grid;
      }
    };
  } // namespace Composite
} // namespace DiFfRG
