#pragma once

// DiFfRG
#include <DiFfRG/common/config_tree.hh>

// standard library
#include <string>

namespace DiFfRG
{
  namespace MultiMesh
  {
    namespace internal
    {
      /// Merge the object @p overlay into @p base, recursively: overlay's leaves replace base's.
      inline void deep_merge(json::value &base, const json::value &overlay)
      {
        if (!base.is_object() || !overlay.is_object()) {
          base = overlay;
          return;
        }
        auto &object = base.as_object();
        for (const auto &[key, value] : overlay.as_object())
          if (auto *existing = object.if_contains(key))
            deep_merge(*existing, value);
          else
            object[key] = value;
      }
    } // namespace internal

    /**
     * @brief The parameters of the grid @p label: @p config with `/discretization/grids/<label>` merged over
     * `/discretization`. E.g. `/discretization/grids/h/grid/x_grid` sets the mesh of grid "h", and
     * `/discretization/grids/h/fe_order` its order; anything not given there is taken from `/discretization`.
     */
    inline ConfigTree grid_config(const ConfigTree &config, const std::string &label)
    {
      json::value tree = config;
      auto *discretization = tree.is_object() ? tree.as_object().if_contains("discretization") : nullptr;
      if (!discretization || !discretization->is_object()) return tree;
      auto &object = discretization->as_object();
      const auto *grids = object.if_contains("grids");
      if (grids && grids->is_object())
        if (const auto *overlay = grids->as_object().if_contains(label)) {
          // A copy: the merge modifies the tree the overlay lives in.
          const json::value overlay_copy = *overlay;
          internal::deep_merge(*discretization, overlay_copy);
        }
      object.erase("grids");
      return tree;
    }
  } // namespace MultiMesh
} // namespace DiFfRG
