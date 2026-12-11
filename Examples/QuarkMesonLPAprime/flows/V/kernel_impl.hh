#pragma once

#include "kernel.hh"

namespace DiFfRG
{
  template <typename _Regulator>
  KOKKOS_INLINE_FUNCTION auto V_kernel<_Regulator>::kernel(const double &l1, const double &k, const double &p,
                                                           const double &p0f, const double &Nf, const double &Nc,
                                                           const double &T, const double &muq, const auto &etaQ,
                                                           const auto &etaPhi, const auto &hPhi, const auto &d1V,
                                                           const auto &d2V, const auto &d3V, const double &rhoPhi)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    const auto _interp1 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp2 = CothFiniteT(sqrt(_interp1 + d1V + powr<2>(l1)), T);
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = CothFiniteT(sqrt(_interp1 + d1V + powr<2>(l1) + 2. * d2V * rhoPhi), T);
    const auto _interp5 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp6 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _interp7 = TanhFiniteT(muq - sqrt(powr<2>(_interp5 + l1) + powr<2>(hPhi) * powr<-1>(Nf) * rhoPhi), T);
    const auto _interp8 = TanhFiniteT(muq + sqrt(powr<2>(_interp5 + l1) + powr<2>(hPhi) * powr<-1>(Nf) * rhoPhi), T);
    // clang-format off
  return 0.25 * fma(-1., _interp2 * _interp3 * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1))), fma(_interp1, _interp2 * etaPhi * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1))), fma(_interp2, _interp3 * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1))) * powr<2>(Nf), fma(-1., _interp1 * _interp2 * etaPhi * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1))) * powr<2>(Nf), fma(_interp3, _interp4 * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1) + 2. * d2V * rhoPhi)), fma(-1., _interp1 * _interp4 * etaPhi * powr<-1>(sqrt(_interp1 + d1V + powr<2>(l1) + 2. * d2V * rhoPhi)), fma(4., _interp5 * _interp6 * _interp7 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(-4., _interp5 * _interp6 * _interp8 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(-4., powr<2>(_interp5) * _interp7 * etaQ * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(4., powr<2>(_interp5) * _interp8 * etaQ * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(4., _interp6 * _interp7 * l1 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(-4., _interp6 * _interp8 * l1 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(-4., _interp5 * _interp7 * etaQ * l1 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), fma(4., _interp5 * _interp8 * etaQ * l1 * Nc * Nf * powr<-1>(sqrt(powr<-1>(Nf) * (powr<2>(_interp5) * Nf + 2. * _interp5 * l1 * Nf + powr<2>(l1) * Nf + powr<2>(hPhi) * rhoPhi))), 0.))))))))))))));
    // clang-format on
  }
} // namespace DiFfRG
