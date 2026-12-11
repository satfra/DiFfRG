#pragma once

/**
 * @file per_instance.hh
 * @brief PerInstance, a member that copies of its owner do not share.
 */

namespace DiFfRG
{
  /**
   * @brief A member that copies of its owner do not share.
   *
   * A copy of the owner gets a default-constructed T, and assigning to the owner leaves its T alone. Meant for a mutex
   * that guards one instance, and for scratch buffers the owner creates on first use, which copies would otherwise
   * share: a Kokkos::View copies shallowly.
   *
   * The copy is constexpr, i.e. callable in device code, where integrators are captured by value.
   */
  template <typename T> struct PerInstance {
    T value{};

    PerInstance() = default;
    constexpr PerInstance(const PerInstance &) {}
    constexpr PerInstance &operator=(const PerInstance &) { return *this; }
  };
} // namespace DiFfRG
