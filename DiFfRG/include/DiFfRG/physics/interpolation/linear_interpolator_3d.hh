#pragma once

// DiFfRG
#include "DiFfRG/common/utils.hh"
#include <DiFfRG/common/kokkos.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/physics/interpolation/data_epoch.hh>
#include <DiFfRG/physics/interpolation/interpolation_stencil.hh>
#include <DiFfRG/physics/interpolation/interpolator_handle.hh>

// std
#include <optional>
#include <stdexcept>

namespace DiFfRG
{
  namespace internal
  {
    /// The trilinear evaluation at fractional grid indices, shared by LinearInterpolator3D and its handle.
    template <typename NT, typename Coordinates, typename CT, typename View>
    KOKKOS_FORCEINLINE_FUNCTION NT linear_3d_at(const View &data, const device::array<size_t, 3> &sizes,
                                                const device::array<CT, 3> &idx)
    {
      // Clamped [i, i+1] stencil on bounded axes, wrapping [i, (i+1) % n] on periodic ones
      const auto sx = make_interpolation_stencil<is_periodic_axis_v<Coordinates, 0>>(idx[0], sizes[0]);
      const auto sy = make_interpolation_stencil<is_periodic_axis_v<Coordinates, 1>>(idx[1], sizes[1]);
      const auto sz = make_interpolation_stencil<is_periodic_axis_v<Coordinates, 2>>(idx[2], sizes[2]);

      const size_t x0 = sx.lower, x1 = sx.upper;
      const size_t y0 = sy.lower, y1 = sy.upper;
      const size_t z0 = sz.lower, z1 = sz.upper;

      const NT corner000 = data(x0, y0, z0);
      const NT corner010 = data(x0, y1, z0);
      const NT corner100 = data(x1, y0, z0);
      const NT corner110 = data(x1, y1, z0);
      const NT corner001 = data(x0, y0, z1);
      const NT corner011 = data(x0, y1, z1);
      const NT corner101 = data(x1, y0, z1);
      const NT corner111 = data(x1, y1, z1);

      const auto tx = sx.t;
      const auto ty = sy.t;
      const auto tz = sz.t;

      if constexpr (std::is_arithmetic_v<NT>)
        return Kokkos::fma(
            tx,
            Kokkos::fma(ty, Kokkos::fma(tz, corner111, Kokkos::fma(-tz, corner110, corner110)),
                        (1 - ty) * Kokkos::fma(tz, corner101, Kokkos::fma(-tz, corner100, corner100))),
            (1 - tx) * Kokkos::fma(ty, Kokkos::fma(tz, corner011, Kokkos::fma(-tz, corner010, corner010)),
                                   (1 - ty) * Kokkos::fma(tz, corner001, Kokkos::fma(-tz, corner000, corner000))));
      else
        return corner000 * (1 - tx) * (1 - ty) * (1 - tz) + corner001 * (1 - tx) * (1 - ty) * tz +
               corner010 * (1 - tx) * ty * (1 - tz) + corner011 * (1 - tx) * ty * tz +
               corner100 * tx * (1 - ty) * (1 - tz) + corner101 * tx * (1 - ty) * tz +
               corner110 * tx * ty * (1 - tz) + corner111 * tx * ty * tz;
    }

    /// Bit a set if axis a of the 3D coordinates is periodic: the cubic axes of PeriodicCubicInterpolator3D.
    template <typename Coordinates>
    inline constexpr unsigned periodic_axes_v = (is_periodic_axis_v<Coordinates, 0> ? 1u : 0u) |
                                                (is_periodic_axis_v<Coordinates, 1> ? 2u : 0u) |
                                                (is_periodic_axis_v<Coordinates, 2> ? 4u : 0u);

    /// The stencil of one axis of cubic_3d_at: two points with linear weights, or four with Catmull-Rom weights.
    template <bool cubic, typename CT> struct AxisStencil {
      static constexpr int n = cubic ? 4 : 2;
      size_t idx[n];
      CT w[n];
    };

    template <bool cubic, bool periodic, typename CT>
    KOKKOS_FORCEINLINE_FUNCTION AxisStencil<cubic, CT> make_axis_stencil(CT idx, const size_t n)
    {
      const auto s = make_interpolation_stencil<periodic>(idx, n);
      AxisStencil<cubic, CT> a;
      if constexpr (cubic) {
        // Cubic Hermite with central-difference node slopes (f[i+1] - f[i-1]) / 2: C^1 across nodes
        const CT t = s.t, t2 = t * t, t3 = t2 * t;
        a.w[0] = CT(0.5) * (-t + 2 * t2 - t3);
        a.w[1] = CT(0.5) * (2 - 5 * t2 + 3 * t3);
        a.w[2] = CT(0.5) * (t + 4 * t2 - 3 * t3);
        a.w[3] = CT(0.5) * (t3 - t2);
        a.idx[1] = s.lower;
        a.idx[2] = s.upper;
        if constexpr (periodic) {
          a.idx[0] = (s.lower + n - 1) % n;
          a.idx[3] = (s.upper + 1) % n;
        } else {
          // A missing outer node is the linear extrapolation of the two inner ones, f[-1] = 2 f[0] - f[1] and
          // f[n] = 2 f[n-1] - f[n-2]: one-sided slopes in the first and last cell.
          a.idx[0] = s.lower == 0 ? s.lower : s.lower - 1;
          a.idx[3] = s.upper == n - 1 ? s.upper : s.upper + 1;
          if (s.lower == 0) {
            a.w[1] += 2 * a.w[0];
            a.w[2] -= a.w[0];
            a.w[0] = 0;
          }
          if (s.upper == n - 1) {
            a.w[2] += 2 * a.w[3];
            a.w[1] -= a.w[3];
            a.w[3] = 0;
          }
        }
      } else {
        a.idx[0] = s.lower;
        a.idx[1] = s.upper;
        a.w[0] = 1 - s.t;
        a.w[1] = s.t;
      }
      return a;
    }

    /// Catmull-Rom along the axes in cubic_axes (bit a = axis a), linear along the others.
    template <unsigned cubic_axes, typename NT, typename Coordinates, typename CT, typename View>
    KOKKOS_FORCEINLINE_FUNCTION NT cubic_3d_at(const View &data, const device::array<size_t, 3> &sizes,
                                               const device::array<CT, 3> &idx)
    {
      const auto sx = make_axis_stencil<bool(cubic_axes & 1u), is_periodic_axis_v<Coordinates, 0>>(idx[0], sizes[0]);
      const auto sy = make_axis_stencil<bool(cubic_axes & 2u), is_periodic_axis_v<Coordinates, 1>>(idx[1], sizes[1]);
      const auto sz = make_axis_stencil<bool(cubic_axes & 4u), is_periodic_axis_v<Coordinates, 2>>(idx[2], sizes[2]);

      NT res = NT(0);
      for (int a = 0; a < sx.n; ++a)
        for (int b = 0; b < sy.n; ++b) {
          NT line = NT(0);
          for (int c = 0; c < sz.n; ++c)
            line += sz.w[c] * data(sx.idx[a], sy.idx[b], sz.idx[c]);
          res += (sx.w[a] * sy.w[b]) * line;
        }
      return res;
    }

    template <unsigned cubic_axes, typename NT, typename Coordinates, typename CT, typename View>
    KOKKOS_FORCEINLINE_FUNCTION NT interpolate_3d_at(const View &data, const device::array<size_t, 3> &sizes,
                                                     const device::array<CT, 3> &idx)
    {
      if constexpr (cubic_axes != 0u)
        return cubic_3d_at<cubic_axes, NT, Coordinates>(data, sizes, idx);
      else
        return linear_3d_at<NT, Coordinates>(data, sizes, idx);
    }
  } // namespace internal

  /**
   * @brief Read-only view of a LinearInterpolator3D, as passed to integration kernels.
   *
   * Obtained from LinearInterpolator3D::handle(); offers the same index(), at() and operator(). See has_kernel_handle.
   */
  template <typename NT, typename Coordinates, typename Layout, unsigned cubic_axes = 0u>
  class LinearInterpolator3DHandle
  {
  public:
    using ctype = typename Coordinates::ctype;
    using value_type = NT;
    static constexpr size_t dim = 3;

    LinearInterpolator3DHandle(const NT *device_data, const NT *host_data, const device::array<size_t, 3> &sizes,
                               const Coordinates &coordinates)
        : device_data(device_data), host_data(host_data), sizes(sizes), coordinates(coordinates)
    {
    }

    device::array<ctype, 3> KOKKOS_FUNCTION index(const ctype &x, const ctype &y, const ctype &z) const
    {
      return coordinates.backward(x, y, z);
    }

    NT KOKKOS_FUNCTION at(const device::array<ctype, 3> &idx) const
    {
      KOKKOS_IF_ON_DEVICE(
          (return internal::interpolate_3d_at<cubic_axes, NT, Coordinates>(View{device_data, sizes}, sizes, idx);))
      KOKKOS_IF_ON_HOST(
          (return internal::interpolate_3d_at<cubic_axes, NT, Coordinates>(View{host_data, sizes}, sizes, idx);))
    }

    NT KOKKOS_FUNCTION operator()(const ctype &x, const ctype &y, const ctype &z) const { return at(index(x, y, z)); }

    KOKKOS_FORCEINLINE_FUNCTION const Coordinates &get_coordinates() const { return coordinates; }
    /**
     * @brief Fractional grid index of @p x along axis @p a alone, i.e. index(...)[a]. Lookups that share one
     * coordinate on an axis can share this part of the coordinate transform; combine with at(). Needs coordinates
     * with per-axis access (CoordinatePackND).
     */
    template <size_t a>
    KOKKOS_FORCEINLINE_FUNCTION typename Coordinates::ctype index_axis(const typename Coordinates::ctype x) const
    {
      return coordinates.template get_coordinates<a>().backward(x);
    }

  private:
    using View = internal::RawView3D<NT, Layout>;
    const NT *device_data, *host_data;
    device::array<size_t, 3> sizes;
    Coordinates coordinates;
  };

  /**
   * @brief Trilinear interpolation of data given on a 3D grid, usable in host and device code.
   *
   * Each axis is interpolated linearly in its fractional grid index (Coordinates::backward). Outside the grid the
   * value at the nearest boundary point is used (constant extrapolation); periodic axes wrap around instead. Every
   * bounded axis needs at least 2 points.
   *
   * The data is zero after construction; set it with update(). Host and device copies are kept in sync. A
   * double-precision interpolator also keeps a single-precision copy for single-precision kernels (see handle()).
   *
   * @tparam NT value type of the data (real, complex or autodiff)
   * @tparam Coordinates 3D coordinate system of the grid
   * @tparam cubic_axes axes interpolated cubically instead of linearly (bit a = axis a), see
   * PeriodicCubicInterpolator3D and CubicInterpolator3D
   */
  template <typename NT, typename Coordinates, unsigned cubic_axes = 0u> class LinearInterpolator3D
  {
    static_assert(Coordinates::dim == 3, "LinearInterpolator3D requires 3D coordinates");

    using ViewType = Kokkos::View<NT ***, GPU_memory, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
    using HostViewType = typename ViewType::host_mirror_type;

    static constexpr bool has_separate_device =
        !std::is_same_v<typename ViewType::memory_space, typename HostViewType::memory_space>;

    using Twin = SinglePrecisionTwin<NT, Coordinates>;
    using NT32 = typename Twin::value_type;
    using Coordinates32 = typename Twin::coordinates_type;
    using ViewType32 = Kokkos::View<NT32 ***, GPU_memory>;
    using HostViewType32 = typename ViewType32::host_mirror_type;

  public:
    using ctype = typename Coordinates::ctype;
    using value_type = NT;
    static constexpr size_t dim = 3;

    /**
     * @brief Allocate zeroed data on the grid of `coordinates`.
     *
     * @param coordinates coordinate system of the data
     */
    LinearInterpolator3D(const Coordinates &coordinates)
        : coordinates(coordinates), sizes(coordinates.sizes()),
          device_data("LinearInterpolator3D_data", coordinates.sizes()[0], coordinates.sizes()[1],
                      coordinates.sizes()[2]),
          host_data(Kokkos::create_mirror_view(device_data))
    {
      // the handles index the buffers by hand, which needs them unpadded
      if (device_data.span() != sizes[0] * sizes[1] * sizes[2] || host_data.span() != device_data.span())
        throw std::runtime_error("LinearInterpolator3D: padded data buffer");
      if constexpr (Twin::exists) {
        // SequentialHostInit: Single holds device views, which must not be created or destroyed
        // inside a host parallel region (the default for a view's element), or teardown deadlocks.
        single = Kokkos::View<Single, Kokkos::HostSpace>(
            Kokkos::view_alloc("LinearInterpolator3D_single", Kokkos::SequentialHostInit));
        auto &s = single();
        s.coordinates.emplace(coordinates);
        s.device_data = ViewType32("LinearInterpolator3D_data32", sizes[0], sizes[1], sizes[2]);
        s.host_data = Kokkos::create_mirror_view(s.device_data);
        if (s.device_data.span() != device_data.span() || s.host_data.span() != device_data.span())
          throw std::runtime_error("LinearInterpolator3D: padded data buffer");
      }
    }

    /// Shallow copy: the copy shares the data, so later update() calls are seen by both.
    KOKKOS_DEFAULTED_FUNCTION LinearInterpolator3D(const LinearInterpolator3D &) = default;

    /**
     * @brief Replace the data. Host and device copies are both current when this returns.
     *
     * @param in_data values at the grid points in row-major order, `in_data[(i * n1 + j) * n2 + k]` for grid point
     * (i, j, k), with `{n0, n1, n2} = get_coordinates().sizes()`; converted to NT
     */
    template <typename NT2> void update(const NT2 *in_data)
    {
      internal::bump_interpolator_data_epoch();
      // Filled element-wise: the views' storage layout need not be row-major. See
      // LinearInterpolator1D::update() for the copy and fence.
      for (size_t i = 0; i < sizes[0]; ++i)
        for (size_t j = 0; j < sizes[1]; ++j)
          for (size_t k = 0; k < sizes[2]; ++k)
            host_data(i, j, k) = in_data[(i * sizes[1] + j) * sizes[2] + k];

      if constexpr (Twin::exists) {
        auto &s = single();
        for (size_t i = 0; i < sizes[0]; ++i)
          for (size_t j = 0; j < sizes[1]; ++j)
            for (size_t k = 0; k < sizes[2]; ++k)
              s.host_data(i, j, k) = static_cast<NT32>(host_data(i, j, k));
      }

      if constexpr (has_separate_device) {
        typename ViewType::execution_space exec;
        Kokkos::deep_copy(exec, device_data, host_data);
        if constexpr (Twin::exists) Kokkos::deep_copy(exec, single().device_data, single().host_data);
        exec.fence();
      }
    }

    /**
     * @brief The read-only view a kernel computing in precision CT receives (see has_kernel_handle).
     *
     * For CT = float and double data this reads the single-precision copy, otherwise the data itself.
     */
    template <typename CT> auto handle() const
    {
      if constexpr (Twin::exists && std::is_same_v<CT, float>) {
        const auto &s = single();
        return LinearInterpolator3DHandle<NT32, Coordinates32, typename ViewType32::array_layout, cubic_axes>(
            s.device_data.data(), s.host_data.data(), sizes, *s.coordinates);
      } else
        return LinearInterpolator3DHandle<NT, Coordinates, typename ViewType::array_layout, cubic_axes>(
            device_data.data(), host_data.data(), sizes, coordinates);
    }

    /**
     * @brief Value at flat row-major index i, the order update() takes (host only).
     */
    NT operator[](size_t i) const
    {
      return host_data(i / (sizes[1] * sizes[2]), (i / sizes[2]) % sizes[1], i % sizes[2]);
    }

    /**
     * @brief Fractional grid indices of the point (x, y, z), i.e. Coordinates::backward(x, y, z).
     *
     * `f(x, y, z) == f.at(f.index(x, y, z))`. Several interpolators on the same coordinate system can share one index()
     * call, which saves the (possibly expensive) coordinate transform.
     *
     * @param x first physical coordinate
     * @param y second physical coordinate
     * @param z third physical coordinate
     */
    // Return type spelled out: nvcc loses decltype(var) of a deduced return type inside a class-template member.
    device::array<ctype, 3> KOKKOS_FUNCTION index(const ctype &x, const ctype &y, const ctype &z) const
    {
      return coordinates.backward(x, y, z);
    }

    /**
     * @brief Interpolate at fractional grid indices, as returned by index().
     *
     * @param idx fractional grid indices; out-of-range values are clamped (or wrapped, on periodic axes)
     */
    NT KOKKOS_FUNCTION at(const device::array<ctype, 3> &idx) const
    {
      KOKKOS_IF_ON_DEVICE(
          (return internal::interpolate_3d_at<cubic_axes, NT, Coordinates>(device_data, sizes, idx);))
      KOKKOS_IF_ON_HOST((return internal::interpolate_3d_at<cubic_axes, NT, Coordinates>(host_data, sizes, idx);))
    }

    /**
     * @brief Interpolate the data at the point (x, y, z).
     *
     * @param x first physical coordinate
     * @param y second physical coordinate
     * @param z third physical coordinate
     */
    NT KOKKOS_FUNCTION operator()(const ctype &x, const ctype &y, const ctype &z) const
    {
      return at(index(x, y, z));
    }

    /**
     * @brief Get the coordinate system of the data.
     *
     * @return const Coordinates& the coordinate system
     */
    KOKKOS_FORCEINLINE_FUNCTION const Coordinates &get_coordinates() const { return coordinates; }
    /**
     * @brief Fractional grid index of @p x along axis @p a alone, i.e. index(...)[a]. Lookups that share one
     * coordinate on an axis can share this part of the coordinate transform; combine with at(). Needs coordinates
     * with per-axis access (CoordinatePackND).
     */
    template <size_t a>
    KOKKOS_FORCEINLINE_FUNCTION typename Coordinates::ctype index_axis(const typename Coordinates::ctype x) const
    {
      return coordinates.template get_coordinates<a>().backward(x);
    }

    /**
     * @brief Pointer to the host copy of the values (read-only).
     *
     * The storage order depends on the backend and need not be row-major; use operator[] for row-major access.
     */
    const NT *data() const { return host_data.data(); }

  private:
    const Coordinates coordinates;
    const device::array<size_t, 3> sizes;

    ViewType device_data;
    HostViewType host_data;

    // The single-precision copy, allocated only if Twin::exists. Behind one host-side handle, so it
    // adds 24 B to this object, which kernels naming the interpolator type still receive in full.
    struct Single {
      std::optional<Coordinates32> coordinates;
      ViewType32 device_data;
      HostViewType32 host_data;
    };
    Kokkos::View<Single, Kokkos::HostSpace> single;
  };

  /**
   * @brief LinearInterpolator3D with a cubic instead of a linear stencil along its periodic axes.
   *
   * Along periodic axes, a cubic Hermite (Catmull-Rom) interpolation with node slopes
   * \f$(f_{i+1} - f_{i-1})/2\f$ (in grid-index units) is used. The result is continuously differentiable, exact for
   * quadratics in the grid index, and has zero slope at a node about which the data is symmetric. A linear
   * interpolant instead has a kink at every node, which loop integrals can turn into spurious terms
   * \f$\propto |p|\f$. Bounded axes stay linear.
   */
  template <typename NT, typename Coordinates>
  using PeriodicCubicInterpolator3D = LinearInterpolator3D<NT, Coordinates, internal::periodic_axes_v<Coordinates>>;

  /**
   * @brief LinearInterpolator3D with a cubic stencil along the axes in @p cubic_axes (bit a = axis a, default: all).
   *
   * Each cubic axis uses the Catmull-Rom interpolation of PeriodicCubicInterpolator3D, periodic or not. On a bounded
   * axis the node beyond either end is the linear extrapolation of the two nodes inside, so the first and last cells
   * use one-sided slopes and reproduce linear functions; outside the grid the boundary value is used, as for the linear
   * stencil. Interior cells are exact for quadratics in the grid index, and the error falls like h^3 instead of h^2.
   * The cubic is not monotonicity-preserving: where the data changes by a large factor between neighbouring nodes it
   * can overshoot, so keep such axes linear.
   */
  template <typename NT, typename Coordinates, unsigned cubic_axes = 7u>
  using CubicInterpolator3D = LinearInterpolator3D<NT, Coordinates, cubic_axes>;
} // namespace DiFfRG
