#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/common/types.hh>
#include <DiFfRG/physics/interpolation.hh>

using namespace DiFfRG;

// (S0, S1, SPhi): bounded S0 and S1, periodic shape angle
using Coordinates3D = LogLinLinPeriodicCoordinates;
// cubic along S0 and SPhi, linear along S1
using Interp = CubicInterpolator3D<double, Coordinates3D, 5u>;

namespace
{
  struct Grid {
    int n0, n1, n2;
    Coordinates3D coords;
    Grid(int n0, int n1, int n2)
        : n0(n0), n1(n1), n2(n2),
          coords(LogarithmicCoordinates1D<double>(n0, 1e-3, 10., 4.), LinearCoordinates1D<double>(n1, 0., 1.),
                 LinearPeriodicCoordinates1D<double>(n2, -M_PI, M_PI))
    {
    }

    // f(i, j, phi): i, j are the grid indices along S0 and S1, phi the angle
    template <unsigned axes = 5u, typename F> CubicInterpolator3D<double, Coordinates3D, axes> fill(const F &f) const
    {
      std::vector<double> in(n0 * n1 * n2);
      for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
          for (int l = 0; l < n2; ++l)
            in[(i * n1 + j) * n2 + l] = f(double(i), double(j), coords.forward(i, j, l)[2]);
      CubicInterpolator3D<double, Coordinates3D, axes> ip(coords);
      ip.update(in.data());
      return ip;
    }
  };
} // namespace

TEST_CASE("CubicInterpolator3D is an interpolator", "[interpolator][cubic]")
{
  STATIC_REQUIRE(is_interpolator<Interp>);
  STATIC_REQUIRE(has_kernel_handle<Interp>);
  // cubic along the periodic axes only is PeriodicCubicInterpolator3D, the same type
  STATIC_REQUIRE(std::is_same_v<CubicInterpolator3D<double, Coordinates3D, 4u>,
                                PeriodicCubicInterpolator3D<double, Coordinates3D>>);
  STATIC_REQUIRE(std::is_same_v<CubicInterpolator3D<double, Coordinates3D, 0u>,
                                LinearInterpolator3D<double, Coordinates3D>>);
}

TEST_CASE("CubicInterpolator3D: nodes, quadratics, ends, clamping", "[3D][interpolation][cubic]")
{
  DiFfRG::Init();

  const Grid g(10, 4, 12);
  const auto at_index = [&](const auto &ip, double i0, double i1, double phi) {
    return ip(g.coords.get_coordinates<0>().forward(i0), g.coords.get_coordinates<1>().forward(i1), phi);
  };
  // quadratic in the S0 index, linear in the S1 index, smooth in the angle
  const auto f = [](double i, double j, double phi) {
    return (1. + 0.3 * i - 0.05 * i * i) * (2. + j) * (1. + 0.3 * std::sin(phi));
  };
  const auto ip = g.fill(f);

  for (int i = 0; i < g.n0; ++i)
    for (int j = 0; j < g.n1; ++j)
      for (int l = 0; l < g.n2; ++l) {
        const auto pt = g.coords.forward(i, j, l);
        CHECK(is_close(ip(pt[0], pt[1], pt[2]), f(i, j, pt[2]), 1e-12));
      }

  // interior S0 cells reproduce the quadratic exactly, which a linear stencil does not
  const double phi = g.coords.forward(0, 0, 5)[2];
  for (const double i0 : {1.25, 3.5, 4.9, 7.7})
    for (const double i1 : {0.4, 2.75})
      CHECK(is_close(at_index(ip, i0, i1, phi), f(i0, i1, phi), 1e-11));

  // the first and last cells use one-sided slopes: exact for linear data, not for the quadratic
  const auto lin = g.fill([](double i, double j, double) { return 1. + 0.7 * i - 0.2 * j; });
  for (const double i0 : {0.3, 0.8, 8.2, 8.9})
    CHECK(is_close(at_index(lin, i0, 1.5, 0.4), 1. + 0.7 * i0 - 0.2 * 1.5, 1e-12));

  // outside the grid the boundary value is used, as for the linear stencil
  const double s0_min = g.coords.get_coordinates<0>().forward(0.), s0_max = g.coords.get_coordinates<0>().forward(9.);
  CHECK(is_close(ip(0.1 * s0_min, 0.5, phi), ip(s0_min, 0.5, phi), 1e-12));
  CHECK(is_close(ip(10. * s0_max, 0.5, phi), ip(s0_max, 0.5, phi), 1e-12));

  // a bounded cubic axis with only two points interpolates linearly
  const Grid g2(2, 2, 12);
  const auto two = g2.fill([](double i, double j, double) { return 1. + 3. * i + j; });
  const double i0 = 0.37;
  CHECK(is_close(two(g2.coords.get_coordinates<0>().forward(i0), 0.5, 0.1), 1. + 3. * i0 + 0.5, 1e-12));
}

TEST_CASE("CubicInterpolator3D: third-order convergence along a bounded axis", "[3D][interpolation][cubic]")
{
  DiFfRG::Init();

  // smooth in the physical coordinate S0, sampled where the biased grid resolves it (its first cells span decades)
  const auto max_error = [](int n0, unsigned cubic) {
    const Grid g(n0, 2, 4);
    const auto &c0 = g.coords.get_coordinates<0>();
    const auto F = [](double s0) { return std::exp(-s0) + std::log(s0); };
    const auto f = [&](double i, double, double) { return F(c0.forward(i)); };
    const auto lin = g.fill<0u>(f);
    const auto cub = g.fill<1u>(f);
    double err = 0.;
    for (int s = 0; s < 1000; ++s) {
      const double s0 = std::exp(std::log(0.3) + (std::log(5.) - std::log(0.3)) * (s + 0.5) / 1000);
      err = std::max(err, std::abs((cubic ? cub(s0, 0.3, 0.) : lin(s0, 0.3, 0.)) - F(s0)));
    }
    return err;
  };
  const double e16 = max_error(16, 1), e32 = max_error(32, 1), e64 = max_error(64, 1);
  // h^3 would be a ratio of 8 per halving
  CHECK(e16 / e32 > 6.);
  CHECK(e32 / e64 > 6.);
  // and far below the linear stencil on the same grid
  CHECK(e32 < 0.1 * max_error(32, 0));
}

TEST_CASE("CubicInterpolator3D: host, device and handles agree", "[3D][interpolation][cubic][gpu]")
{
  DiFfRG::Init();

  const Grid g(8, 4, 12);
  const auto ip =
      g.fill([](double i, double j, double phi) { return std::cos(phi) + 0.1 * j + 0.01 * i * i * std::sin(2 * phi); });

  const auto ref = g.coords.forward(size_t(3), size_t(1), size_t(0));
  // near both ends of S0 too, where the stencil is one-sided
  const double pts[3][3] = {{1.3 * ref[0], 0.4, 2.9}, {1.2e-3, 0.7, -1.0}, {9.0, 0.1, 0.5}};
  for (const auto &p : pts) {
    const double x = p[0], y = p[1], z = p[2];
    const double res_host = ip(x, y, z);
    double res_gpu = 0.;
    Kokkos::parallel_reduce(
        "cubic 3D", Kokkos::RangePolicy(0, 1), KOKKOS_LAMBDA(const uint, double &update) { update += ip(x, y, z); },
        res_gpu);
    CHECK(is_close(res_host, res_gpu, 1e-12));
    CHECK(ip.handle<double>()(x, y, z) == Catch::Approx(res_host).epsilon(1e-14));
    CHECK(ip.handle<float>()(float(x), float(y), float(z)) == Catch::Approx(res_host).epsilon(1e-5));
  }
}
