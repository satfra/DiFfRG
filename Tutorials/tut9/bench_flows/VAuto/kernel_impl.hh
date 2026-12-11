#pragma once

#include "kernel.hh"

namespace DiFfRG
{
#if NT_VAUTO_VERDICT == 2 // Pure: the Complex -> Re projection is exact

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::kernel(const double &l1, const double &f0, const double &k,
                                                        const double &T, const double &hPhi, const double &etaPi0,
                                                        const double &rhoPhi, const T8 &d1V, const T9 &d2V,
                                                        const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _interp1 = ntRe(DiFfRG::vauto::tr1(fenv));
    const auto _interp2 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = ZPi(-f0, l1);
    const auto _interp5 = ntRe(DiFfRG::vauto::tr2(fenv));
    const auto _interp6 = ZSig(-f0, l1);
    const auto _den1 = powr<-1>(_interp2 + d1V + _interp4 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp2 + d1V + _interp6 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    const auto _cse1 = -_interp2 * etaPi0;
    const auto _cse2 = _cse1 + _interp3;
    return 0.5 * fma(_cse2, _den1 * _interp1, fma(_cse2, _den2 * _interp5, 0.));
  }

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::pre(const double &l1, const double &f0, const double &k,
                                                     const double &T, const double &hPhi, const double &etaPi0,
                                                     const double &rhoPhi, const T8 &d1V, const T9 &d2V, const T10 &d3V,
                                                     const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = ZPi(-f0, l1);
    const auto _interp6 = ZSig(-f0, l1);
    const auto _cse1 = -_interp2 * etaPi0;
    const auto _cse2 = _cse1 + _interp3;
    return DiFfRG::device::make_tuple(dr_0, dr_1, dr_2, dr_3, dr_4, _interp2, _interp4, _interp6, _cse2);
  }

  template <typename REG>
  template <typename TP_, typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::post(const TP_ &P_, const double &l1, const double &f0,
                                                      const double &k, const double &T, const double &hPhi,
                                                      const double &etaPi0, const double &rhoPhi, const T8 &d1V,
                                                      const T9 &d2V, const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    [[maybe_unused]] const auto &dr_0 = DiFfRG::device::get<0>(P_);
    [[maybe_unused]] const auto &dr_1 = DiFfRG::device::get<1>(P_);
    [[maybe_unused]] const auto &dr_2 = DiFfRG::device::get<2>(P_);
    [[maybe_unused]] const auto &dr_3 = DiFfRG::device::get<3>(P_);
    [[maybe_unused]] const auto &dr_4 = DiFfRG::device::get<4>(P_);
    [[maybe_unused]] const auto &_interp2 = DiFfRG::device::get<5>(P_);
    [[maybe_unused]] const auto &_interp4 = DiFfRG::device::get<6>(P_);
    [[maybe_unused]] const auto &_interp6 = DiFfRG::device::get<7>(P_);
    [[maybe_unused]] const auto &_cse2 = DiFfRG::device::get<8>(P_);
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _interp1 = ntRe(DiFfRG::vauto::tr1(fenv));
    const auto _interp5 = ntRe(DiFfRG::vauto::tr2(fenv));
    const auto _den1 = powr<-1>(_interp2 + d1V + _interp4 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp2 + d1V + _interp6 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    return 0.5 * fma(_cse2, _den1 * _interp1, fma(_cse2, _den2 * _interp5, 0.));
  }

#elif NT_VAUTO_VERDICT == 1 // RePart: real value via complex trace(s), re/im split

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::kernel(const double &l1, const double &f0, const double &k,
                                                        const double &T, const double &hPhi, const double &etaPi0,
                                                        const double &rhoPhi, const T8 &d1V, const T9 &d2V,
                                                        const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _interp1 = ntIm(DiFfRG::vauto::tr0(fenv));
    const auto _interp2 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _interp4 = ntRe(DiFfRG::vauto::tr1(fenv));
    const auto _interp5 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp6 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp7 = ZPi(-f0, l1);
    const auto _interp8 = ntRe(DiFfRG::vauto::tr2(fenv));
    const auto _interp9 = ZSig(-f0, l1);
    const auto _den1 = powr<-1>(_interp5 + d1V + _interp7 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp5 + d1V + _interp9 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    const auto _den3 =
        powr<-1>(powr<2>(_interp2 + l1) + 0.5 * powr<2>(hPhi) * rhoPhi + powr<2>(f0 + 3.141592653589793 * T));
    const auto _cse1 = -_interp5 * etaPi0;
    const auto _cse2 = _cse1 + _interp6;
    return 0.5 * fma(_cse2, _den1 * _interp4,
                     fma(_cse2, _den2 * _interp8, fma(-4., _den3 * _interp1 * _interp3 * powr<-1>(l1), 0.)));
  }

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::pre(const double &l1, const double &f0, const double &k,
                                                     const double &T, const double &hPhi, const double &etaPi0,
                                                     const double &rhoPhi, const T8 &d1V, const T9 &d2V, const T10 &d3V,
                                                     const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _interp5 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp6 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp7 = ZPi(-f0, l1);
    const auto _interp9 = ZSig(-f0, l1);
    const auto _den3 =
        powr<-1>(powr<2>(_interp2 + l1) + 0.5 * powr<2>(hPhi) * rhoPhi + powr<2>(f0 + 3.141592653589793 * T));
    const auto _cse1 = -_interp5 * etaPi0;
    const auto _cse2 = _cse1 + _interp6;
    return DiFfRG::device::make_tuple(dr_0, dr_1, dr_2, dr_3, dr_4, _interp3, _interp5, _interp7, _interp9, _den3,
                                      _cse2);
  }

  template <typename REG>
  template <typename TP_, typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::post(const TP_ &P_, const double &l1, const double &f0,
                                                      const double &k, const double &T, const double &hPhi,
                                                      const double &etaPi0, const double &rhoPhi, const T8 &d1V,
                                                      const T9 &d2V, const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    [[maybe_unused]] const auto &dr_0 = DiFfRG::device::get<0>(P_);
    [[maybe_unused]] const auto &dr_1 = DiFfRG::device::get<1>(P_);
    [[maybe_unused]] const auto &dr_2 = DiFfRG::device::get<2>(P_);
    [[maybe_unused]] const auto &dr_3 = DiFfRG::device::get<3>(P_);
    [[maybe_unused]] const auto &dr_4 = DiFfRG::device::get<4>(P_);
    [[maybe_unused]] const auto &_interp3 = DiFfRG::device::get<5>(P_);
    [[maybe_unused]] const auto &_interp5 = DiFfRG::device::get<6>(P_);
    [[maybe_unused]] const auto &_interp7 = DiFfRG::device::get<7>(P_);
    [[maybe_unused]] const auto &_interp9 = DiFfRG::device::get<8>(P_);
    [[maybe_unused]] const auto &_den3 = DiFfRG::device::get<9>(P_);
    [[maybe_unused]] const auto &_cse2 = DiFfRG::device::get<10>(P_);
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _interp1 = ntIm(DiFfRG::vauto::tr0(fenv));
    const auto _interp4 = ntRe(DiFfRG::vauto::tr1(fenv));
    const auto _interp8 = ntRe(DiFfRG::vauto::tr2(fenv));
    const auto _den1 = powr<-1>(_interp5 + d1V + _interp7 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp5 + d1V + _interp9 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    return 0.5 * fma(_cse2, _den1 * _interp4,
                     fma(_cse2, _den2 * _interp8, fma(-4., _den3 * _interp1 * _interp3 * powr<-1>(l1), 0.)));
  }

#else // the imaginary part survives: genuinely complex

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::kernel(const double &l1, const double &f0, const double &k,
                                                        const double &T, const double &hPhi, const double &etaPi0,
                                                        const double &rhoPhi, const T8 &d1V, const T9 &d2V,
                                                        const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _interp1 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp4 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp5 = ZPi(-f0, l1);
    const auto _interp6 = ZSig(-f0, l1);
    const auto _den1 = powr<-1>(_interp3 + d1V + _interp5 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp3 + d1V + _interp6 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    const auto _den3 =
        powr<-1>(powr<2>(_interp1 + l1) + 0.5 * powr<2>(hPhi) * rhoPhi + powr<2>(f0 + 3.141592653589793 * T));
    const auto _cse1 = -_interp3 * etaPi0;
    const auto _cse2 = _cse1 + _interp4;
    return 0.5 * fma(_cse2, _den1 * DiFfRG::vauto::tr1(fenv),
                     fma(_cse2, _den2 * DiFfRG::vauto::tr2(fenv),
                         fma(complex<double>(0., 4.), _den3 * DiFfRG::vauto::tr0(fenv) * _interp2 * powr<-1>(l1), 0.)));
  }

  template <typename REG>
  template <typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::pre(const double &l1, const double &f0, const double &k,
                                                     const double &T, const double &hPhi, const double &etaPi0,
                                                     const double &rhoPhi, const T8 &d1V, const T9 &d2V, const T10 &d3V,
                                                     const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    const double dr_0 = 0.7071067811865475;
    const double dr_1 = hPhi;
    const double dr_2 = sqrt(rhoPhi);
    const double dr_3 = f0 + 3.141592653589793 * T;
    const double dr_4 = 1. + powr<-1>(l1) * RF(powr<2>(k), powr<2>(l1));
    const auto _interp1 = RF(powr<2>(k), powr<2>(l1));
    const auto _interp2 = RFdot(powr<2>(k), powr<2>(l1));
    const auto _interp3 = RB(powr<2>(k), powr<2>(l1));
    const auto _interp4 = RBdot(powr<2>(k), powr<2>(l1));
    const auto _interp5 = ZPi(-f0, l1);
    const auto _interp6 = ZSig(-f0, l1);
    const auto _den3 =
        powr<-1>(powr<2>(_interp1 + l1) + 0.5 * powr<2>(hPhi) * rhoPhi + powr<2>(f0 + 3.141592653589793 * T));
    const auto _cse1 = -_interp3 * etaPi0;
    const auto _cse2 = _cse1 + _interp4;
    return DiFfRG::device::make_tuple(dr_0, dr_1, dr_2, dr_3, dr_4, _interp2, _interp3, _interp5, _interp6, _den3,
                                      _cse2);
  }

  template <typename REG>
  template <typename TP_, typename T8, typename T9, typename T10, typename T11, typename T12>
  KOKKOS_INLINE_FUNCTION auto VAuto_kernel<REG>::post(const TP_ &P_, const double &l1, const double &f0,
                                                      const double &k, const double &T, const double &hPhi,
                                                      const double &etaPi0, const double &rhoPhi, const T8 &d1V,
                                                      const T9 &d2V, const T10 &d3V, const T11 &ZPi, const T12 &ZSig)
  {
    using namespace DiFfRG;
    using namespace DiFfRG::compute;
    using namespace numtracer;
    [[maybe_unused]] const auto &dr_0 = DiFfRG::device::get<0>(P_);
    [[maybe_unused]] const auto &dr_1 = DiFfRG::device::get<1>(P_);
    [[maybe_unused]] const auto &dr_2 = DiFfRG::device::get<2>(P_);
    [[maybe_unused]] const auto &dr_3 = DiFfRG::device::get<3>(P_);
    [[maybe_unused]] const auto &dr_4 = DiFfRG::device::get<4>(P_);
    [[maybe_unused]] const auto &_interp2 = DiFfRG::device::get<5>(P_);
    [[maybe_unused]] const auto &_interp3 = DiFfRG::device::get<6>(P_);
    [[maybe_unused]] const auto &_interp5 = DiFfRG::device::get<7>(P_);
    [[maybe_unused]] const auto &_interp6 = DiFfRG::device::get<8>(P_);
    [[maybe_unused]] const auto &_den3 = DiFfRG::device::get<9>(P_);
    [[maybe_unused]] const auto &_cse2 = DiFfRG::device::get<10>(P_);
    double fenv[(DiFfRG::vauto::nenv) > 0 ? (DiFfRG::vauto::nenv) : 1];
    DiFfRG::vauto::fill(fenv, l1, f0, T, dr_0, dr_1, dr_2, dr_3, dr_4);
    const auto _den1 = powr<-1>(_interp3 + d1V + _interp5 * (powr<2>(f0) + powr<2>(l1)));
    const auto _den2 = powr<-1>(_interp3 + d1V + _interp6 * (powr<2>(f0) + powr<2>(l1)) + 2. * d2V * rhoPhi);
    return 0.5 * fma(_cse2, _den1 * DiFfRG::vauto::tr1(fenv),
                     fma(_cse2, _den2 * DiFfRG::vauto::tr2(fenv),
                         fma(complex<double>(0., 4.), _den3 * DiFfRG::vauto::tr0(fenv) * _interp2 * powr<-1>(l1), 0.)));
  }

#endif
} // namespace DiFfRG
