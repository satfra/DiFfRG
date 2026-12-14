#pragma once

// DiFfRG
#include <DiFfRG/common/kokkos.hh>
#include <DiFfRG/common/math.hh>
#include <DiFfRG/discretization/coordinates/coordinates.hh>
#include <DiFfRG/physics/interpolation/data_epoch.hh>
#include <DiFfRG/physics/interpolation/interpolator_handle.hh>

// std
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace DiFfRG
{
  namespace internal
  {
    /// The spline evaluation at a fractional grid index, shared by SplineInterpolator1D and its handle.
    template <typename NT, typename CT, typename View>
    KOKKOS_FORCEINLINE_FUNCTION NT spline_at(const View &values, const View &coeffs, const size_t size, const CT raw_idx)
    {
      // Clamp the index to the range [0, size - 1]
      const CT idx = Kokkos::max(static_cast<CT>(0), Kokkos::min(raw_idx, static_cast<CT>(size - 1)));
      const size_t lidx = Kokkos::min(size_t(Kokkos::floor(idx)), size - 2);
      const size_t uidx = lidx + 1;
      // t is the fractional part of the index
      const CT t = idx - lidx;

      const NT lower = values(lidx);
      const NT upper = values(uidx);
      const NT cl = coeffs(lidx);
      const NT cu = coeffs(uidx);

      const CT tm1 = t - 1;
      const NT cubic = t * tm1 * ((t + 1) * cu - (t - 2) * cl);

      if constexpr (std::is_arithmetic_v<NT>)
        return Kokkos::fma(t, upper, Kokkos::fma(-t, lower, lower)) + cubic; // linear + cubic
      else
        return t * upper + (1 - t) * lower + cubic; // linear + cubic
    }

    template <typename CT> KOKKOS_FORCEINLINE_FUNCTION CT inverse_power(const CT x, const int n)
    {
      const CT ix = CT(1) / x;
      CT w = 1;
      for (int i = 0; i < n; ++i)
        w *= ix;
      return w;
    }

    /// The upper tail a + b x^{-n} (SplineInterpolator1D::set_upper_tail); a and b are stored behind the grid values.
    template <typename NT, typename CT, typename View>
    KOKKOS_FORCEINLINE_FUNCTION NT spline_tail(const View &values, const size_t size, const int n, const CT x)
    {
      return values(size) + values(size + 1) * inverse_power(x, n);
    }
  } // namespace internal

  /**
   * @brief Read-only view of a SplineInterpolator1D, as passed to integration kernels.
   *
   * Obtained from SplineInterpolator1D::handle(); offers the same index(), at() and operator(). See has_kernel_handle.
   */
  template <typename NT, typename Coordinates> class SplineInterpolator1DHandle
  {
  public:
    using ctype = typename Coordinates::ctype;
    using value_type = NT;
    static constexpr size_t dim = 1;

    SplineInterpolator1DHandle(const NT *device_values, const NT *device_coeffs, const NT *host_values,
                               const NT *host_coeffs, const int *device_tail_power, const int *host_tail_power,
                               const size_t size, const Coordinates &coordinates, const ctype x_max)
        : device_values(device_values), device_coeffs(device_coeffs), host_values(host_values),
          host_coeffs(host_coeffs), device_tail_power(device_tail_power), host_tail_power(host_tail_power), size(size),
          coordinates(coordinates), x_max(x_max)
    {
    }

    ctype KOKKOS_FUNCTION index(const ctype x) const { return coordinates.backward(x); }

    NT KOKKOS_FUNCTION at(const ctype raw_idx) const
    {
      KOKKOS_IF_ON_DEVICE(
          (return internal::spline_at<NT>(View{device_values}, View{device_coeffs}, size, raw_idx);))
      KOKKOS_IF_ON_HOST((return internal::spline_at<NT>(View{host_values}, View{host_coeffs}, size, raw_idx);))
    }

    NT KOKKOS_FUNCTION operator()(const ctype x) const
    {
      if (x > x_max) {
        KOKKOS_IF_ON_DEVICE((return internal::spline_tail<NT>(View{device_values}, size, *device_tail_power, x);))
        KOKKOS_IF_ON_HOST((return internal::spline_tail<NT>(View{host_values}, size, *host_tail_power, x);))
      }
      return at(index(x));
    }

    KOKKOS_FORCEINLINE_FUNCTION const Coordinates &get_coordinates() const { return coordinates; }

  private:
    using View = internal::RawView1D<NT>;
    const NT *device_values, *device_coeffs, *host_values, *host_coeffs;
    const int *device_tail_power, *host_tail_power;
    size_t size;
    Coordinates coordinates;
    ctype x_max;
  };

  /**
   * @brief Cubic-spline interpolation of data given on a 1D grid, usable in host and device code.
   *
   * The spline is cubic in the fractional grid index \f$i(x)\f$ (Coordinates::backward), with the grid points at
   * integer \f$i\f$. It is therefore a cubic in \f$x\f$ only for linear coordinates; on e.g. logarithmic coordinates
   * it is a cubic in the logarithmic grid variable. The boundary conditions are set in update().
   *
   * Outside the grid the boundary value is returned (constant extrapolation), or above it a power-law tail, see
   * set_upper_tail(). The grid needs at least 2 points; periodic coordinate systems are not supported (use
   * LinearInterpolator1D).
   *
   * The data is zero after construction; set it with update(). Host and device copies are kept in sync. A
   * double-precision interpolator also keeps a single-precision copy (spline solved in double) for single-precision
   * kernels, see handle().
   *
   * @tparam NT value type of the data (real, complex or autodiff)
   * @tparam Coordinates 1D, non-periodic coordinate system of the grid
   */
  template <typename NT, typename Coordinates> class SplineInterpolator1D
  {
    static_assert(Coordinates::dim == 1, "SplineInterpolator1D requires 1D coordinates");
    // The spline coefficients come from a non-cyclic tridiagonal solve with boundary conditions at the grid edges,
    // which cannot close a periodic axis. Use LinearInterpolator1D there instead.
    static_assert(!is_periodic_coordinate_v<Coordinates>,
                  "SplineInterpolator1D does not support periodic coordinates; use LinearInterpolator1D.");

    // SoA layout: separate views for values and spline coefficients, for coalesced GPU access
    using ValueViewType = Kokkos::View<NT *, GPU_memory, Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
    using CoeffViewType = ValueViewType;
    using HostValueViewType = typename ValueViewType::host_mirror_type;
    using HostCoeffViewType = typename CoeffViewType::host_mirror_type;

    static constexpr bool has_separate_device =
        !std::is_same_v<typename ValueViewType::memory_space, typename HostValueViewType::memory_space>;

    using Twin = SinglePrecisionTwin<NT, Coordinates>;
    using NT32 = typename Twin::value_type;
    using Coordinates32 = typename Twin::coordinates_type;
    using ValueViewType32 = Kokkos::View<NT32 *, GPU_memory>;
    using HostValueViewType32 = typename ValueViewType32::host_mirror_type;
    using PowerViewType = Kokkos::View<int, GPU_memory>;

  public:
    using ctype = typename Coordinates::ctype;
    using value_type = NT;
    static constexpr size_t dim = 1;

    /**
     * @brief Allocate zeroed data on the grid of `coordinates`.
     *
     * @param coordinates coordinate system of the data; its size() is the number of grid points
     */
    SplineInterpolator1D(const Coordinates &coordinates)
        : coordinates(coordinates), size(coordinates.size()),
          device_values("SplineInterpolator1D_values", coordinates.size() + 2),
          device_coeffs("SplineInterpolator1D_coeffs", coordinates.size()),
          host_values(Kokkos::create_mirror_view(device_values)),
          host_coeffs(Kokkos::create_mirror_view(device_coeffs)), x_max(coordinates.forward(coordinates.size() - 1)),
          device_tail_power("SplineInterpolator1D_tail_power"),
          host_tail_power(Kokkos::create_mirror_view(device_tail_power))
    {
      if constexpr (Twin::exists) {
        // SequentialHostInit: Single holds device views, which must not be created or destroyed
        // inside a host parallel region (the default for a view's element), or teardown deadlocks.
        single = Kokkos::View<Single, Kokkos::HostSpace>(
            Kokkos::view_alloc("SplineInterpolator1D_single", Kokkos::SequentialHostInit));
        auto &s = single();
        s.coordinates.emplace(coordinates);
        s.device_values = ValueViewType32("SplineInterpolator1D_values32", size + 2);
        s.device_coeffs = ValueViewType32("SplineInterpolator1D_coeffs32", size);
        s.host_values = Kokkos::create_mirror_view(s.device_values);
        s.host_coeffs = Kokkos::create_mirror_view(s.device_coeffs);
      }
    }

    /// Shallow copy: the copy shares the data, so later update() calls are seen by both.
    KOKKOS_DEFAULTED_FUNCTION SplineInterpolator1D(const SplineInterpolator1D &) = default;

    /**
     * @brief Replace the data and recompute the spline. Host and device copies are both current when this returns.
     *
     * The end conditions are given as first derivatives \f$df/di\f$ with respect to the grid index (not to x). If a
     * value is left at its default (or is not finite), that end gets a natural boundary condition, \f$f'' = 0\f$.
     *
     * @param in_data values at the grid points, `get_coordinates().size()` entries, converted to NT
     * @param lower_y1 derivative \f$df/di\f$ at the first grid point
     * @param upper_y1 derivative \f$df/di\f$ at the last grid point
     */
    // See LinearInterpolator1D::update() for the copy and fence.
    template <typename NT2>
    void update(const NT2 *in_data, const ctype lower_y1 = std::numeric_limits<ctype>::max(),
                const ctype upper_y1 = std::numeric_limits<ctype>::max())
    {
      // Identical data and end conditions leave the spline as it is: no rebuild, no copy to the device, and caches
      // built from it (see data_epoch.hh) stay valid.
      // Only for plain numbers: == on an autodiff value ignores its derivatives.
      if (std::is_arithmetic_v<NT> && has_data && lower_y1 == last_y1[0] && upper_y1 == last_y1[1]) {
        bool same = true;
        for (size_t i = 0; i < size && same; ++i)
          same = host_values(i) == NT(in_data[i]);
        if (same) return;
      }
      has_data = true;
      last_y1 = {lower_y1, upper_y1};
      internal::bump_interpolator_data_epoch();

      // Copy values from input data
      for (size_t i = 0; i < size; ++i)
        host_values(i) = in_data[i];

      // Build the spline coefficients and the upper tail
      build_y2(lower_y1, upper_y1);
      build_tail();

      if constexpr (Twin::exists) {
        auto &s = single();
        for (size_t i = 0; i < size; ++i) {
          s.host_values(i) = static_cast<NT32>(host_values(i));
          s.host_coeffs(i) = static_cast<NT32>(host_coeffs(i));
        }
      }
      copy_to_device();
    }

    /**
     * @brief Continue the data above the last grid point \f$x_N\f$ by \f$a + b\,x^{-n}\f$ instead of the boundary value.
     *
     * \f$a\f$ and \f$b\f$ are matched to the last two grid points, at every update(). \f$n = 2\f$ continues a dressing
     * with a mass term, e.g. \f$Z(p) = Z_0 + m^2/p^2\f$ of a two-point function \f$p^2 Z(p)\f$; \f$n = 0\f$ restores
     * constant extrapolation (the default). Applies to operator() (also in kernel handles); at() keeps clamping its
     * index, and below the grid the boundary value stays. Like update(), this changes copies and handles as well.
     *
     * @param n power of the tail, \f$n \geq 0\f$
     */
    void set_upper_tail(const int n)
    {
      if (n < 0) throw std::invalid_argument("SplineInterpolator1D::set_upper_tail: n must be >= 0");
      host_tail_power() = n;
      internal::bump_interpolator_data_epoch();
      build_tail();
      copy_to_device();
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
        return SplineInterpolator1DHandle<NT32, Coordinates32>(
            s.device_values.data(), s.device_coeffs.data(), s.host_values.data(), s.host_coeffs.data(),
            device_tail_power.data(), host_tail_power.data(), size, *s.coordinates, static_cast<float>(x_max));
      } else
        return SplineInterpolator1DHandle<NT, Coordinates>(
            device_values.data(), device_coeffs.data(), host_values.data(), host_coeffs.data(),
            device_tail_power.data(), host_tail_power.data(), size, coordinates, x_max);
    }

    /**
     * @brief Value at grid point i (host only).
     */
    NT operator[](size_t i) const { return host_values(i); }

    /**
     * @brief Fractional grid index of the point x, i.e. Coordinates::backward(x).
     *
     * `f(x) == f.at(f.index(x))`. Several interpolators on the same coordinate system can share one index() call,
     * which saves the (possibly expensive) coordinate transform.
     *
     * @param x physical coordinate
     */
    ctype KOKKOS_FUNCTION index(const typename Coordinates::ctype x) const { return coordinates.backward(x); }

    /**
     * @brief Interpolate at a fractional grid index, as returned by index().
     *
     * @param raw_idx fractional grid index; values outside [0, size-1] are clamped
     */
    NT KOKKOS_FUNCTION at(const ctype raw_idx) const
    {
      KOKKOS_IF_ON_DEVICE((return internal::spline_at<NT>(device_values, device_coeffs, size, raw_idx);))
      KOKKOS_IF_ON_HOST((return internal::spline_at<NT>(host_values, host_coeffs, size, raw_idx);))
    }

    /**
     * @brief Interpolate the data at the point x.
     *
     * @param x physical coordinate
     */
    NT KOKKOS_FUNCTION operator()(const typename Coordinates::ctype x) const
    {
      if (x > x_max) {
        KOKKOS_IF_ON_DEVICE((return internal::spline_tail<NT>(device_values, size, device_tail_power(), x);))
        KOKKOS_IF_ON_HOST((return internal::spline_tail<NT>(host_values, size, host_tail_power(), x);))
      }
      return at(index(x));
    }

    /**
     * @brief Get the coordinate system of the data.
     *
     * @return const Coordinates& the coordinate system
     */
    KOKKOS_FORCEINLINE_FUNCTION const Coordinates &get_coordinates() const { return coordinates; }

    /**
     * @brief Pointer to the host copy of the values (read-only; change the data with update()).
     */
    const NT *data() const { return host_values.data(); }

  private:
    const Coordinates coordinates;
    const size_t size;

    ValueViewType device_values;
    CoeffViewType device_coeffs;
    HostValueViewType host_values;
    HostCoeffViewType host_coeffs;

    // The upper tail a + b x^{-n} above the last grid point x_max (set_upper_tail): a and b sit behind the grid values,
    // at indices size and size + 1, and n in tail_power, so that copies sharing the data see them change. n = 0 is
    // the constant extrapolation, a = f(x_max) and b = 0.
    ctype x_max;
    PowerViewType device_tail_power;
    typename PowerViewType::host_mirror_type host_tail_power;

    // What the last update() was given, so that an identical update can be skipped.
    bool has_data = false;
    device::array<ctype, 2> last_y1{};

    // The single-precision copy, allocated only if Twin::exists. Behind one host-side handle, so it
    // adds 24 B to this object, which kernels naming the interpolator type still receive in full.
    struct Single {
      std::optional<Coordinates32> coordinates;
      ValueViewType32 device_values, device_coeffs;
      HostValueViewType32 host_values, host_coeffs;
    };
    Kokkos::View<Single, Kokkos::HostSpace> single;

    // Mirror the tail coefficients into the single-precision copy, then everything to the device.
    void copy_to_device()
    {
      if constexpr (Twin::exists) {
        auto &s = single();
        for (size_t i = size; i < size + 2; ++i)
          s.host_values(i) = static_cast<NT32>(host_values(i));
      }

      if constexpr (has_separate_device) {
        typename ValueViewType::execution_space exec;
        Kokkos::deep_copy(exec, device_values, host_values);
        Kokkos::deep_copy(exec, device_coeffs, host_coeffs);
        Kokkos::deep_copy(exec, device_tail_power, host_tail_power);
        if constexpr (Twin::exists) {
          auto &s = single();
          Kokkos::deep_copy(exec, s.device_values, s.host_values);
          Kokkos::deep_copy(exec, s.device_coeffs, s.host_coeffs);
        }
        exec.fence();
      }
    }

    void build_tail()
    {
      const int n = host_tail_power();
      if (n == 0) {
        host_values(size) = host_values(size - 1);
        host_values(size + 1) = NT(0);
        return;
      }
      const auto w = [&](const size_t i) { return internal::inverse_power(ctype(coordinates.forward(i)), n); };
      host_values(size + 1) = (host_values(size - 1) - host_values(size - 2)) / (w(size - 1) - w(size - 2));
      host_values(size) = host_values(size - 1) - host_values(size + 1) * w(size - 1);
    }

    void build_y2(const ctype lower_y1, const ctype upper_y1)
    {
      NT p, qn, sig, un;
      std::vector<NT> u(size - 1);

      if (!std::isfinite(lower_y1) || lower_y1 >= std::numeric_limits<ctype>::max() / 2)
        host_coeffs(0) = u[0] = 0.0;
      else {
        host_coeffs(0) = -0.5;
        u[0] = 3.0 * ((host_values(1) - host_values(0)) - lower_y1);
      }
      for (size_t i = 1; i < size - 1; i++) {
        sig = 0.5;
        p = sig * host_coeffs(i - 1) + 2.0;
        host_coeffs(i) = (sig - 1.0) / p;
        u[i] = (host_values(i + 1) - host_values(i)) - (host_values(i) - host_values(i - 1));
        u[i] = (6.0 * u[i] / 2. - sig * u[i - 1]) / p;
      }
      if (!std::isfinite(upper_y1) || upper_y1 >= std::numeric_limits<ctype>::max() / 2)
        qn = un = 0.0;
      else {
        qn = 0.5;
        un = 3.0 * (upper_y1 - (host_values(size - 1) - host_values(size - 2)));
      }
      host_coeffs(size - 1) = (un - qn * u[size - 2]) / (qn * host_coeffs(size - 2) + 1);
      for (int k = size - 2; k >= 0; k--)
        host_coeffs(k) = host_coeffs(k) * host_coeffs(k + 1) + u[k];

      // Precompute division by 6 so operator() avoids per-call divides
      for (size_t k = 0; k < size; ++k)
        host_coeffs(k) /= (ctype)6;
    }
  };
} // namespace DiFfRG
