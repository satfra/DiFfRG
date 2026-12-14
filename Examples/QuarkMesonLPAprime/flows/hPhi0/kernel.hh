#pragma once

#include "DiFfRG/physics/interpolation.hh"
#include "DiFfRG/physics/physics.hh"

namespace DiFfRG
{
  template <typename _Regulator> class hPhi0_kernel
  {
  public:
    using Regulator = _Regulator;

    static KOKKOS_INLINE_FUNCTION auto kernel(const double &l1, const double &cos1, const double &l0, const double &k,
                                              const double &p, const double &p0f, const double &Nf, const double &Nc,
                                              const double &T, const double &muq, const auto &etaQ, const auto &etaPhi,
                                              const auto &hPhi, const auto &d1V, const auto &d2V, const auto &d3V,
                                              const double &rhoPhi);

    static KOKKOS_INLINE_FUNCTION auto constant(const double &k, const double &p, const double &p0f, const double &Nf,
                                                const double &Nc, const double &T, const double &muq, const auto &etaQ,
                                                const auto &etaPhi, const auto &hPhi, const auto &d1V, const auto &d2V,
                                                const auto &d3V, const double &rhoPhi)
    {
      using namespace DiFfRG;
      using namespace DiFfRG::compute;
      return 0.5 * fma(etaPhi, hPhi, fma(2., etaQ * hPhi, 0.));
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
using DiFfRG::hPhi0_kernel;