#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/common/multi_value.hh>
#include <DiFfRG/physics/integration/lattice/integrator_lat.hh>
#include <DiFfRG/physics/regulators.hh>

#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <random>
#include <vector>

using namespace DiFfRG;

/**
 * The kernel traits of IntegratorLat (lattice_even, lattice_antiperiodic, lattice_permutation_blocks,
 * lattice_regulated) against site-by-site sums, and map_points() against get().
 */
namespace
{
  template <int d, typename T, size_t n> constexpr std::array<T, d> first(const std::array<T, n> &a)
  {
    std::array<T, d> r{};
    for (int i = 0; i < d; ++i)
      r[i] = a[i];
    return r;
  }

  template <typename NT> KOKKOS_FORCEINLINE_FUNCTION NT hat2(const NT q, const double a)
  {
    const NT s = 2. / a * Kokkos::sin(0.5 * a * q);
    return s * s;
  }

  // Trait sets for SymKernel: evenness, boundary conditions and permutation blocks of the four axes.
  constexpr std::array<bool, 4> none{{false, false, false, false}}, all{{true, true, true, true}},
      spatial_axes{{false, true, true, true}}, time_axis{{true, false, false, false}};
  constexpr std::array<int, 4> separate{{0, 1, 2, 3}}, isotropic{{0, 0, 0, 0}}, spatial_block{{0, 1, 1, 1}},
      external_p{{0, 1, 2, 2}};

  struct Halved {
    static constexpr auto even = all, anti = none;
    static constexpr auto blocks = separate;
  };
  struct FullZone {
    static constexpr auto even = none, anti = none;
    static constexpr auto blocks = separate;
  };
  struct FermionIsotropic {
    static constexpr auto even = all, anti = all;
    static constexpr auto blocks = isotropic;
  };
  struct MixedBC {
    static constexpr auto even = spatial_axes, anti = time_axis;
    static constexpr auto blocks = spatial_block;
  };
  struct ExternalMomentum {
    static constexpr auto even = all, anti = none;
    static constexpr auto blocks = external_p;
  };
  struct FullZoneFermionIsotropic {
    static constexpr auto even = none, anti = all;
    static constexpr auto blocks = isotropic;
  };
  struct FullTimeFermion {
    static constexpr auto even = spatial_axes, anti = all;
    static constexpr auto blocks = spatial_block;
  };

  /**
   * f(q) = (1 + c sum_{i not even} q_i^3) exp(-0.05 q^2) / (m2 + sum_i (2/a_i sin(a_i q_i / 2))^2), with a_0 = a_t and
   * a_i = a_s otherwise: even in the axes declared even, symmetric under permutations of axes of equal spacing, but
   * neither separable nor lattice-periodic.
   *
   * kernel(q_0, ..., q_{d-1}, c, m2, a_t, a_s), constant(c, m2, a_t, a_s) = 0.
   */
  template <int d, typename Traits> struct SymKernel {
    static constexpr std::array<bool, d> lattice_even = first<d>(Traits::even);
    static constexpr std::array<bool, d> lattice_antiperiodic = first<d>(Traits::anti);
    static constexpr std::array<int, d> lattice_permutation_blocks = first<d>(Traits::blocks);

    // A bit mask rather than the array: device code may not index a static member array.
    static constexpr unsigned odd_axes = [] {
      unsigned mask = 0;
      for (int i = 0; i < d; ++i)
        if (!Traits::even[i]) mask |= 1u << i;
      return mask;
    }();

    template <typename... A> static KOKKOS_FORCEINLINE_FUNCTION double kernel(const A &...args)
    {
      static_assert(sizeof...(A) == d + 4);
      const double v[] = {double(args)...};
      const double c = v[d], m2 = v[d + 1], a_t = v[d + 2], a_s = v[d + 3];
      double odd = 0., q2 = 0., hat = 0.;
      for (int i = 0; i < d; ++i) {
        if ((odd_axes >> i) & 1u) odd += v[i] * v[i] * v[i];
        q2 += v[i] * v[i];
        hat += hat2(v[i], i == 0 ? a_t : a_s);
      }
      return (1. + c * odd) * Kokkos::exp(-0.05 * q2) / (m2 + hat);
    }
    static KOKKOS_FORCEINLINE_FUNCTION double constant(const double, const double, const double, const double)
    {
      return 0.;
    }
  };

  /// The sum of K over the whole Brillouin zone, site by site.
  template <int d, typename K, typename... A>
  double brute_force(const unsigned N_t, const unsigned N_s, const double a_t, const double a_s, const A &...args)
  {
    std::array<int, d> n{}, N{};
    std::array<double, d> a{};
    double measure = 1.;
    for (int i = 0; i < d; ++i) {
      N[i] = i == 0 ? N_t : N_s;
      a[i] = i == 0 ? a_t : a_s;
      n[i] = -N[i] / 2;
      measure /= N[i] * a[i];
    }
    double sum = 0.;
    while (true) {
      std::array<double, d> q;
      for (int i = 0; i < d; ++i)
        q[i] = 2. * M_PI * (n[i] + (K::lattice_antiperiodic[i] ? 0.5 : 0.)) / (N[i] * a[i]);
      sum += std::apply([&](const auto... qs) { return K::kernel(qs..., args...); }, q);
      int i = d - 1;
      for (; i >= 0 && n[i] == N[i] / 2 - 1; --i)
        n[i] = -N[i] / 2;
      if (i < 0) break;
      ++n[i];
    }
    return sum * measure;
  }

  template <int d, typename T> auto extents(const T t, const T s)
  {
    if constexpr (d == 1)
      return std::array<T, 1>{{t}};
    else
      return std::array<T, 2>{{t, s}};
  }

  template <int d, typename ExecutionSpace, typename Traits> void check_against_brute_force()
  {
    using K = SymKernel<d, Traits>;
    struct Lattice {
      unsigned N_t, N_s;
      double a_t, a_s;
    };
    // Isotropic lattices merge the permutation blocks of time and space, the others split them.
    for (const Lattice l : {Lattice{2, 2, 0.6, 0.6}, Lattice{6, 6, 0.5, 0.5}, Lattice{4, 6, 0.5, 0.5},
                            Lattice{6, 6, 0.7, 0.4}, Lattice{10, 4, 0.7, 0.4}}) {
      IntegratorLat<d, double, K, ExecutionSpace> integrator(extents<d>(l.N_t, l.N_s), extents<d>(l.a_t, l.a_s));
      const double c = 0.3, m2 = 0.8;
      double result = 0.;
      integrator.get(result, c, m2, l.a_t, l.a_s);
      const double reference = brute_force<d, K>(l.N_t, l.N_s, l.a_t, l.a_s, c, m2, l.a_t, l.a_s);

      INFO("d = " << d << ", N = " << l.N_t << "x" << l.N_s << ", a = " << l.a_t << "x" << l.a_s);
      INFO("result = " << result << ", reference = " << reference);
      CHECK(std::abs(result - reference) <= 1e-13 * std::abs(reference));
    }
  }

  template <typename ExecutionSpace, typename Traits> void check_all_dims()
  {
    check_against_brute_force<1, ExecutionSpace, Traits>();
    check_against_brute_force<2, ExecutionSpace, Traits>();
    check_against_brute_force<3, ExecutionSpace, Traits>();
    check_against_brute_force<4, ExecutionSpace, Traits>();
  }

  template <typename ExecutionSpace> void check_all_traits()
  {
    check_all_dims<ExecutionSpace, Halved>();
    check_all_dims<ExecutionSpace, FullZone>();
    check_all_dims<ExecutionSpace, FermionIsotropic>();
    check_all_dims<ExecutionSpace, MixedBC>();
    check_all_dims<ExecutionSpace, ExternalMomentum>();
    check_all_dims<ExecutionSpace, FullZoneFermionIsotropic>();
    check_all_dims<ExecutionSpace, FullTimeFermion>();
  }

  /// An LPA-type bosonic loop on a lattice of unit spacing: kernel(q0, ..., q3, k, m2), isotropic.
  struct LoopKernel {
    using Regulator = ExponentialRegulator<>;
    static constexpr std::array<bool, 4> lattice_even{{true, true, true, true}};
    static constexpr std::array<int, 4> lattice_permutation_blocks{{0, 0, 0, 0}};

    template <typename NT>
    static KOKKOS_FORCEINLINE_FUNCTION NT kernel(const double q0, const double q1, const double q2, const double q3,
                                                 const double k, const NT &m2)
    {
      const double p2 = hat2(q0, 1.) + hat2(q1, 1.) + hat2(q2, 1.) + hat2(q3, 1.);
      return Regulator::RBdot(k * k, p2) / (p2 + Regulator::RB(k * k, p2) + m2);
    }
    template <typename NT> static KOKKOS_FORCEINLINE_FUNCTION NT constant(const double, const NT &) { return NT(0); }
  };
  struct WindowedLoopKernel : LoopKernel {
    static constexpr std::array<bool, 4> lattice_regulated{{true, true, true, true}};
  };

  template <typename ExecutionSpace> void check_window()
  {
    const std::array<uint, 2> N{{16, 16}};
    const std::array<double, 2> a{{1., 1.}};
    IntegratorLat<4, double, LoopKernel, ExecutionSpace> full(N, a);
    IntegratorLat<4, double, WindowedLoopKernel, ExecutionSpace> windowed(N, a);
    const double m2 = 0.3;
    const double tolerance = 1e-8;

    // k = infinity until set_k(): the whole lattice.
    CHECK(windowed.quadrature_volume() == full.quadrature_volume());

    std::vector<double> first_pass;
    size_t previous_volume = full.quadrature_volume();
    for (const double k : {4., 2., 1., 0.5, 0.25}) {
      windowed.set_k(k);
      double w = 0., f = 0.;
      windowed.get(w, k, m2);
      full.get(f, k, m2);
      first_pass.push_back(w);
      INFO("k = " << k << ", windowed = " << w << ", full = " << f << ", sites " << windowed.quadrature_volume());
      CHECK(std::abs(w - f) <= tolerance * std::abs(f));
      CHECK(windowed.quadrature_volume() <= previous_volume);
      previous_volume = windowed.quadrature_volume();
    }
    CHECK(previous_volume < full.quadrature_volume() / 50);

    // Growing k rebuilds the table; the sites of a given k are the same as before.
    IntegratorLat<4, double, WindowedLoopKernel, ExecutionSpace> growing(N, a);
    size_t i = first_pass.size();
    for (const double k : {0.25, 0.5, 1., 2., 4.}) {
      growing.set_k(k);
      double w = 0.;
      growing.get(w, k, m2);
      --i;
      INFO("k = " << k);
      CHECK(std::abs(w - first_pass[i]) <= 1e-14 * std::abs(w));
    }

    // set_a() rebuilds the table.
    growing.set_a({{0.5, 0.5}});
    IntegratorLat<4, double, WindowedLoopKernel, ExecutionSpace> fresh(N, {{0.5, 0.5}});
    fresh.set_k(4.);
    double x = 0., y = 0.;
    growing.get(x, 4., m2);
    fresh.get(y, 4., m2);
    CHECK(growing.quadrature_volume() == fresh.quadrature_volume());
    CHECK(std::abs(x - y) <= 1e-14 * std::abs(y));

    // map_points() sums the same sites as get().
    windowed.set_k(0.5);
    std::vector<double> m2s{0.1, 0.3, 1., 2.}, mapped(m2s.size());
    windowed.map_points(PointSpan<double>(mapped), 0.5, m2s);
    for (size_t j = 0; j < m2s.size(); ++j) {
      double expected = 0.;
      windowed.get(expected, 0.5, m2s[j]);
      CHECK(std::abs(mapped[j] - expected) <= 1e-13 * std::abs(expected));
    }
  }

  /// Every argument enters differently; odd in q0, so q0 runs over the whole (antiperiodic) zone.
  template <typename NT> struct PointKernel {
    static constexpr std::array<bool, 3> lattice_even{{false, true, true}};
    static constexpr std::array<bool, 3> lattice_antiperiodic{{true, false, false}};
    static constexpr std::array<int, 3> lattice_permutation_blocks{{0, 1, 1}};

    static KOKKOS_FORCEINLINE_FUNCTION NT kernel(const double q0, const double q1, const double q2, const NT &a,
                                                 const NT &b)
    {
      return a / (b + hat2(q0, 1.) + hat2(q1, 1.) + hat2(q2, 1.)) + 0.1 * a * q0 * q0 * q0;
    }
    static KOKKOS_FORCEINLINE_FUNCTION NT constant(const NT &a, const NT &b) { return a * b; }
  };

  template <typename NT> struct MultiPointKernel {
    static constexpr std::array<bool, 3> lattice_even{{false, true, true}};
    static constexpr std::array<bool, 3> lattice_antiperiodic{{true, false, false}};
    static constexpr std::array<int, 3> lattice_permutation_blocks{{0, 1, 1}};

    using MV = MultiValue<NT, 2>;
    static KOKKOS_FORCEINLINE_FUNCTION MV kernel(const double q0, const double q1, const double q2, const NT &a,
                                                 const NT &b)
    {
      const NT f = PointKernel<NT>::kernel(q0, q1, q2, a, b);
      return MV(f, f * b * q1 * q1);
    }
    static KOKKOS_FORCEINLINE_FUNCTION MV constant(const NT &a, const NT &b) { return MV(a * b, a); }
  };

  template <typename T> double value_of(const T &v)
  {
    if constexpr (get_type::is_autodiff<T>)
      return double(v[0]);
    else
      return double(v);
  }
  template <typename T> double grad_of(const T &v)
  {
    if constexpr (get_type::is_autodiff<T>)
      return double(v[1]);
    else
      return 0.;
  }
  template <typename NT> std::vector<NT> make_values(const size_t n, const double lo, const double hi, const int seed)
  {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<NT> v(n);
    for (auto &x : v) {
      x = dist(rng);
      if constexpr (get_type::is_autodiff<NT>) x[1] = dist(rng);
    }
    return v;
  }
  bool close(const double x, const double y, const double tolerance, const bool exact)
  {
    return exact ? std::memcmp(&x, &y, sizeof(double)) == 0 : std::abs(x - y) <= tolerance * (1. + std::abs(y));
  }

  template <typename NT, typename ExecutionSpace> void check_map_points()
  {
    constexpr bool exact = std::is_same_v<ExecutionSpace, TBB_exec>;
    const std::array<uint, 2> N{{8, 6}};
    const std::array<double, 2> a{{1., 1.}};
    IntegratorLat<3, NT, PointKernel<NT>, ExecutionSpace> integrator(N, a);

    for (const size_t n : {size_t(1), size_t(37), size_t(500)}) {
      const auto as = make_values<NT>(n, -1., 1., int(n));
      const NT b = make_values<NT>(1, 0.2, 2., 7)[0];

      std::vector<NT> mapped(n);
      integrator.map_points(PointSpan<NT>(mapped), as, b);
      for (size_t i = 0; i < n; ++i) {
        NT expected{};
        integrator.get(expected, as[i], b);
        INFO("n = " << n << ", point " << i << ", autodiff " << get_type::is_autodiff<NT>);
        INFO(std::setprecision(17) << "mapped " << value_of(mapped[i]) << ", get " << value_of(expected));
        CHECK(close(value_of(mapped[i]), value_of(expected), 1e-13, exact));
        CHECK(close(grad_of(mapped[i]), grad_of(expected), 1e-13, exact));
      }

      // MultiValue (no autodiff types): component j of every sum in its own destination.
      if constexpr (!get_type::is_autodiff<NT>) {
        IntegratorLat<3, MultiValue<NT, 2>, MultiPointKernel<NT>, ExecutionSpace> multi(N, a);
        std::vector<NT> first(n), second(n);
        multi.map_points(std::array<PointSpan<NT>, 2>{{PointSpan<NT>(first), PointSpan<NT>(second)}}, as, b);
        for (size_t i = 0; i < n; ++i) {
          MultiValue<NT, 2> expected{};
          multi.get(expected, as[i], b);
          INFO("n = " << n << ", point " << i);
          CHECK(close(first[i], expected[0], 1e-13, exact));
          CHECK(close(second[i], expected[1], 1e-13, exact));
          // The first component is PointKernel itself.
          NT single{};
          integrator.get(single, as[i], b);
          CHECK(close(expected[0], single, 1e-13, false));
        }
      }
    }
  }
} // namespace

TEST_CASE("Lattice symmetries match the site-by-site sum", "[lattice][integration]")
{
  DiFfRG::Init();
  SECTION("TBB") { check_all_traits<TBB_exec>(); }
  SECTION("GPU") { check_all_traits<GPU_exec>(); }
}

TEST_CASE("The regulator window drops only negligible sites", "[lattice][integration]")
{
  DiFfRG::Init();
  SECTION("TBB") { check_window<TBB_exec>(); }
  SECTION("Kokkos host") { check_window<KokkosHost_exec>(); }
  SECTION("GPU") { check_window<GPU_exec>(); }
}

TEST_CASE("Lattice map_points() matches get()", "[lattice][integration][map_points]")
{
  DiFfRG::Init();
  SECTION("TBB")
  {
    check_map_points<double, TBB_exec>();
    check_map_points<autodiff::real, TBB_exec>();
  }
  SECTION("Kokkos host")
  {
    check_map_points<double, KokkosHost_exec>();
    check_map_points<autodiff::real, KokkosHost_exec>();
  }
  SECTION("GPU")
  {
    check_map_points<double, GPU_exec>();
    check_map_points<autodiff::real, GPU_exec>();
  }
}
