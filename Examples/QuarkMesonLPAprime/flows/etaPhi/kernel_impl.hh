#pragma once

#include "kernel.hh"

namespace DiFfRG
{
  template <typename _Regulator> struct etaPhi_kernel<_Regulator>::_kg_kernel {
    template <typename _kgA0, typename _kgA1, typename _kgA2, typename _kgA3, typename _kgA4, typename _kgA5,
              typename _kgA6, typename _kgA7, typename _kgA8, typename _kgA9, typename _kgA10, typename _kgA11>
    static __attribute__((noinline)) KOKKOS_FUNCTION auto
    _kg1(const _kgA0 l1, const _kgA1 cos1, const _kgA2 l0, const _kgA3 p, _kgA4 &etaPhi, _kgA5 &d1V, _kgA6 &d2V,
         const _kgA7 rhoPhi, const _kgA8 _interp1, const _kgA9 _interp2, const _kgA10 _interp3, _kgA11 _acc)
    {
      using namespace DiFfRG;
      using namespace DiFfRG::compute;
      { // subkernel 1
        const auto _den1 = powr<-2>(_interp1 + d1V + powr<2>(l0) + powr<2>(l1));
        const auto _den2 = powr<-1>(_interp1 + d1V + powr<2>(l0) + powr<2>(l1));
        const auto _den3 = powr<-2>(_interp1 + d1V + powr<2>(l0) + powr<2>(l1) + 2. * d2V * rhoPhi);
        const auto _den4 = powr<-1>(_interp1 + d1V + powr<2>(l0) + powr<2>(l1) + 2. * d2V * rhoPhi);
        const auto _den5 = powr<-1>(_interp2 + d1V + powr<2>(l0) + powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p));
        const auto _den6 =
            powr<-1>(_interp2 + d1V + powr<2>(l0) + powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p) + 2. * d2V * rhoPhi);
        const auto _cse1_k1 = powr<-2>(p);
        const auto _cse2_k1 = -_interp3;
        const auto _cse3_k1 = _interp1 * etaPhi;
        const auto _cse4_k1 = _cse2_k1 + _cse3_k1;
        const auto _cse5_k1 = -2. * cos1 * l1;
        const auto _cse6_k1 = _cse5_k1 + p;
        const auto _cse7_k1 = _cse6_k1 * p;
        const auto _cse8_k1 = -_interp1;
        const auto _cse9_k1 = _cse7_k1 + _cse8_k1 + _interp2;
        _acc += -2. * (real(_cse1_k1 * _cse4_k1 * _cse9_k1 * _den2 * _den3 * _den5 * powr<2>(d2V) * rhoPhi) +
                       real(_cse1_k1 * _cse4_k1 * _cse9_k1 * _den1 * _den4 * _den6 * powr<2>(d2V) * rhoPhi));
      }
      return _acc;
    }

    template <typename _kgA0, typename _kgA1, typename _kgA2, typename _kgA3, typename _kgA4, typename _kgA5,
              typename _kgA6, typename _kgA7, typename _kgA8, typename _kgA9, typename _kgA10, typename _kgA11,
              typename _kgA12, typename _kgA13, typename _kgA14, typename _kgA15, typename _kgA16, typename _kgA17,
              typename _kgA18, typename _kgA19, typename _kgA20, typename _kgA21, typename _kgA22, typename _kgA23,
              typename _kgA24, typename _kgA25, typename _kgA26, typename _kgA27>
    static __attribute__((noinline)) KOKKOS_FUNCTION auto
    _kg2(const _kgA0 l1, const _kgA1 cos1, const _kgA2 p, const _kgA3 Nf, const _kgA4 Nc, const _kgA5 muq, _kgA6 &etaQ,
         _kgA7 &hPhi, const _kgA8 rhoPhi, const _kgA9 _interp4, const _kgA10 _interp5, const _kgA11 _interp6,
         const _kgA12 _den7, const _kgA13 _den8, const _kgA14 _den9, const _kgA15 _den10, const _kgA16 _den11,
         const _kgA17 _den12, const _kgA18 _cse2_k2, const _kgA19 _cse16_k2, const _kgA20 _cse4_k2,
         const _kgA21 _cse7_k2, const _kgA22 _cse10_k2, const _kgA23 _cse19_k2, const _kgA24 _cse20_k2,
         const _kgA25 _cse22_k2, const _kgA26 _cse23_k2, _kgA27 _acc)
    {
      using namespace DiFfRG;
      using namespace DiFfRG::compute;
      { // subkernel 2
        const auto _cse5_k2 = powr<-1>(Nf);
        const auto _cse6_k2 = -_cse5_k2 * powr<2>(hPhi) * rhoPhi;
        const auto _cse8_k2 = -powr<2>(_cse2_k2);
        const auto _cse9_k2 = cos1 * l1 * p;
        const auto _cse11_k2 = _cse10_k2 + muq;
        const auto _cse12_k2 = 2. * _interp4 * l1;
        const auto _cse13_k2 =
            _cse12_k2 + _cse6_k2 + _cse7_k2 + _cse8_k2 + powr<2>(_interp4) + powr<2>(l1) + powr<2>(muq);
        const auto _cse14_k2 = powr<2>(hPhi) * rhoPhi;
        const auto _cse15_k2 = powr<-1>(l1);
        const auto _cse17_k2 = -_interp4 * etaQ;
        const auto _cse18_k2 = _cse17_k2 + _interp6;
        const auto _cse21_k2 = -powr<2>(l1);
        // clang-format off
      _acc += -2. * (real(_cse15_k2 * _cse16_k2 * _cse18_k2 * _den8 * powr<2>(hPhi) * Nc * (-_cse19_k2 * _den10 * l1 * (_cse13_k2 * _interp4 * l1 + _cse20_k2 * _cse5_k2 * (powr<2>(_interp4) * l1 * Nf + powr<3>(l1) * Nf + l1 * (_cse14_k2 - powr<2>(_cse11_k2) * Nf) + 2. * _interp4 * (_cse14_k2 + powr<2>(_cse2_k2) * Nf + powr<2>(l1) * Nf + complex<double>(0.,2.) * _cse2_k2 * muq * Nf - powr<2>(muq) * Nf))) + _cse23_k2 * _den12 * (_cse13_k2 * _interp5 * l1 * (l1 - cos1 * p) - sqrt(_cse4_k2) * l1 * ((powr<2>(_cse11_k2) + _cse6_k2 + _cse9_k2) * l1 - powr<3>(l1) + 2. * _interp4 * (_cse21_k2 + _cse6_k2 + _cse7_k2 + _cse8_k2 + _cse9_k2 + powr<2>(muq)) + (powr<2>(_cse11_k2) + _cse6_k2) * cos1 * p + powr<2>(_interp4) * (-l1 + cos1 * p))))) + real(_cse15_k2 * _cse16_k2 * _cse18_k2 * _den7 * powr<2>(hPhi) * Nc * (_cse23_k2 * _den11 * (_interp5 * l1 * (_cse12_k2 + _cse22_k2 + _cse6_k2 + _cse8_k2 + powr<2>(_interp4) + powr<2>(l1) + powr<2>(muq)) * (l1 - cos1 * p) - sqrt(_cse4_k2) * l1 * (-powr<3>(l1) + 2. * _interp4 * (_cse21_k2 + _cse22_k2 + _cse6_k2 + _cse8_k2 + _cse9_k2 + powr<2>(muq)) + l1 * (_cse6_k2 + _cse9_k2 + powr<2>(complex<double>(0.,1.) * _cse2_k2 + muq)) + cos1 * (_cse6_k2 + powr<2>(complex<double>(0.,1.) * _cse2_k2 + muq)) * p + powr<2>(_interp4) * (-l1 + cos1 * p))) - _cse19_k2 * _den9 * l1 * (_interp4 * l1 * (_cse12_k2 + _cse22_k2 + _cse6_k2 + _cse8_k2 + powr<2>(_interp4) + powr<2>(l1) + powr<2>(muq)) + _cse20_k2 * (powr<2>(_interp4) * l1 + powr<3>(l1) - l1 * powr<2>(complex<double>(0.,1.) * _cse2_k2 + muq) - 2. * _interp4 * (_cse21_k2 + _cse22_k2 + _cse6_k2 + _cse8_k2 + powr<2>(muq)) + _cse5_k2 * powr<2>(hPhi) * l1 * rhoPhi)))));
        // clang-format on
      }
      return _acc;
    }
  };

  template <typename _Regulator>
  KOKKOS_INLINE_FUNCTION auto etaPhi_kernel<_Regulator>::kernel(const double &l1, const double &cos1, const double &l0,
                                                                const double &k, const double &p, const double &p0f,
                                                                const double &Nf, const double &Nc, const double &T,
                                                                const double &muq, const auto &etaQ, const auto &etaPhi,
                                                                const auto &hPhi, const auto &d1V, const auto &d2V,
                                                                const auto &d3V, const double &rhoPhi)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    const auto _interp1 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RB(powr<2>(k), powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p));
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp5 = RF(powr<2>(k), powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p));
    const auto _interp6 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _den7 =
        powr<-2>(powr<2>(_interp4 + l1) +
                 powr<-1>(Nf) * (powr<2>(hPhi) * rhoPhi +
                                 Nf * powr<2>(l0 + complex<double>(0., -1.) * muq + 3.141592653589793 * T)));
    const auto _den8 =
        powr<-2>(powr<2>(_interp4 + l1) +
                 powr<-1>(Nf) * (powr<2>(hPhi) * rhoPhi +
                                 Nf * powr<2>(l0 + complex<double>(0., 1.) * muq + 3.141592653589793 * T)));
    const auto _den9 = powr<-1>(powr<2>(_interp4) + powr<2>(l1) + 2. * _interp4 * sqrt(powr<2>(l1)) +
                                powr<2>(hPhi) * powr<-1>(Nf) * rhoPhi +
                                powr<2>(l0 + complex<double>(0., -1.) * muq + 3.141592653589793 * T));
    const auto _den10 = powr<-1>(powr<2>(_interp4) + powr<2>(l1) + 2. * _interp4 * sqrt(powr<2>(l1)) +
                                 powr<2>(hPhi) * powr<-1>(Nf) * rhoPhi +
                                 powr<2>(l0 + complex<double>(0., 1.) * muq + 3.141592653589793 * T));
    const auto _den11 = Nf * powr<-1>(powr<2>(hPhi) * rhoPhi +
                                      Nf * (powr<2>(_interp5) + powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p) +
                                            2. * _interp5 * sqrt(powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)) +
                                            powr<2>(l0 + complex<double>(0., -1.) * muq + 3.141592653589793 * T)));
    const auto _den12 = Nf * powr<-1>(powr<2>(hPhi) * rhoPhi +
                                      Nf * (powr<2>(_interp5) + powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p) +
                                            2. * _interp5 * sqrt(powr<2>(l1) - 2. * cos1 * l1 * p + powr<2>(p)) +
                                            powr<2>(l0 + complex<double>(0., 1.) * muq + 3.141592653589793 * T)));
    const auto _cse1_k2 = 3.141592653589793 * T;
    const auto _cse2_k2 = _cse1_k2 + l0;
    const auto _cse3_k2 = -2. * cos1 * l1 * p;
    const auto _cse16_k2 = powr<-2>(p);
    const auto _cse4_k2 = powr<-1>(_cse16_k2) + _cse3_k2 + powr<2>(l1);
    const auto _cse7_k2 = complex<double>(0., -2.) * _cse2_k2 * muq;
    const auto _cse10_k2 = complex<double>(0., -1.) * _cse2_k2;
    const auto _cse19_k2 = powr<-1>(sqrt(powr<2>(l1)));
    const auto _cse20_k2 = sqrt(powr<2>(l1));
    const auto _cse22_k2 = complex<double>(0., 2.) * _cse2_k2 * muq;
    const auto _cse23_k2 = powr<-1>(sqrt(_cse4_k2));
    // clang-format off
  using _T = decltype(real(_cse10_k2 + _cse16_k2 + _cse19_k2 + _cse20_k2 + _cse22_k2 + _cse23_k2 + _cse2_k2 + _cse4_k2 + _cse7_k2 + _den10 + _den11 + _den12 + _den7 + _den8 + _den9 + _interp1 + _interp2 + _interp3 + _interp4 + _interp5 + _interp6 + cos1 + d1V + d2V + etaPhi + etaQ + hPhi + l0 + l1 + muq + Nc + Nf + p + rhoPhi));
    // clang-format on
    _T _acc{};
    _acc = _kg_kernel::_kg1(l1, cos1, l0, p, etaPhi, d1V, d2V, rhoPhi, _interp1, _interp2, _interp3, _acc);
    _acc = _kg_kernel::_kg2(l1, cos1, p, Nf, Nc, muq, etaQ, hPhi, rhoPhi, _interp4, _interp5, _interp6, _den7, _den8,
                            _den9, _den10, _den11, _den12, _cse2_k2, _cse16_k2, _cse4_k2, _cse7_k2, _cse10_k2,
                            _cse19_k2, _cse20_k2, _cse22_k2, _cse23_k2, _acc);
    return _acc;
  }
} // namespace DiFfRG
