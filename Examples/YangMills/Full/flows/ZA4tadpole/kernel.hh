#pragma once

#include "DiFfRG/physics/interpolation.hh"
#include "DiFfRG/physics/physics.hh"

namespace DiFfRG
{
  template <typename _Regulator> class ZA4tadpole_kernel
  {
  public:
    using Regulator = _Regulator;

    // clang-format off
    static KOKKOS_INLINE_FUNCTION double kernel(const double& l1, const double& cos1, const double& cos2, const double& S0, const double& S1, const double& SPhi, const double& k, const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double>& ZA3, const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double>& ZAcbc, const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double>& ZA4SP, const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double>& ZA4tadpole, const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double>& dtZc, const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double>& Zc, const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double>& dtZA, const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double>& ZA);
    // clang-format on

    static KOKKOS_INLINE_FUNCTION auto constant(
        const double &S0, const double &S1, const double &SPhi, const double &k,
        const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double> &ZA3,
        const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double> &ZAcbc,
        const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZA4SP,
        const DiFfRG::kernel_handle_t<LinearInterpolatorND<double, FocusedLogLinLinPeriodicCoordinates>, double>
            &ZA4tadpole,
        const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &dtZc,
        const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &Zc,
        const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &dtZA,
        const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, FocusedLogCoordinates1D<double>>, double> &ZA)
    {
      using namespace DiFfRG;
      using namespace DiFfRG::compute;
      return 0.;
    }

  private:
    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return Regulator::RB(k2, p2); }

    static KOKKOS_INLINE_FUNCTION auto RF(const auto &k2, const auto &p2) { return Regulator::RF(k2, p2); }

    static KOKKOS_INLINE_FUNCTION auto RBdot(const auto &k2, const auto &p2) { return Regulator::RBdot(k2, p2); }

    static KOKKOS_INLINE_FUNCTION auto RFdot(const auto &k2, const auto &p2) { return Regulator::RFdot(k2, p2); }

    static KOKKOS_INLINE_FUNCTION auto dq2RB(const auto &k2, const auto &p2) { return Regulator::dq2RB(k2, p2); }

    static KOKKOS_INLINE_FUNCTION auto dq2RF(const auto &k2, const auto &p2) { return Regulator::dq2RF(k2, p2); }
  };
} // namespace DiFfRG
using DiFfRG::ZA4tadpole_kernel;