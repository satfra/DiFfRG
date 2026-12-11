#pragma once

#include "kernel.hh"

namespace DiFfRG
{
  template <typename _Regulator>
  KOKKOS_INLINE_FUNCTION auto V_kernel<_Regulator>::kernel(const double &l1, const auto &k, const auto &N,
                                                           const auto &T, const auto &m2Pi, const auto &m2Sigma)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    const auto _interp1 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp2 = CothFiniteT(sqrt(_interp1 + powr<2>(l1) + m2Pi), T);
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = CothFiniteT(sqrt(_interp1 + powr<2>(l1) + m2Sigma), T);
    return 0.25 * fma(-1., _interp2 * _interp3 * powr<-1>(sqrt(_interp1 + powr<2>(l1) + m2Pi)),
                      fma(_interp3, _interp4 * powr<-1>(sqrt(_interp1 + powr<2>(l1) + m2Sigma)),
                          fma(_interp2, _interp3 * powr<-1>(sqrt(_interp1 + powr<2>(l1) + m2Pi)) * N, 0.)));
  }
} // namespace DiFfRG
