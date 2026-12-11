#pragma once

#include "kernel.hh"

namespace DiFfRG
{
  template <typename _Regulator>
  KOKKOS_INLINE_FUNCTION auto V_GPU_kernel<_Regulator>::kernel(const double &l1, const double &l10, const auto &k,
                                                               const auto &N, const auto &T, const auto &m2Pi,
                                                               const auto &m2Sigma)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    const auto _interp1 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _den1 = powr<-1>(_interp1 + powr<2>(l1) + powr<2>(l10) + m2Pi);
    const auto _den2 = powr<-1>(_interp1 + powr<2>(l1) + powr<2>(l10) + m2Sigma);
    return 0.5 * fma(-1., _den1 * _interp2, fma(_den2, _interp2, fma(_den1, _interp2 * N, 0.)));
  }
} // namespace DiFfRG
