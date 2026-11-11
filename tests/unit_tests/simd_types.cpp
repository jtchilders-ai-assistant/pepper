// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/cvec4.h"
#include "src/simd_complex.h"
#include "src/simd_vec4.h"
#include "src/vec4.h"
#ifdef PEPPER_SIMD_ENABLED
#include "src/event_handle.h"
#include "src/event_table_placement.h"
#include "src/simd_event_data.h"
#endif

#include <Kokkos_SIMD.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

// The scalar instantiations Basic_complex<double>, Basic_vec4<double> and
// Basic_cvec4<double> are checked against C, Vec4 and CVec4.
// Arithmetic operations are checked for agreement up to rounding where they
// fuse products into FMAs.
// The vector instantiations are checked lane by lane against the scalar path,
// with different values in each lane so that lane mix-ups show up.

namespace {

using Pepper_simd::Basic_complex;
using Pepper_simd::Basic_cvec4;
using Pepper_simd::Basic_vec4;

using Simd = Kokkos::Experimental::simd<double>;
using Sc = Basic_complex<double>;
using Vc = Basic_complex<Simd>;

constexpr std::size_t kW {Simd::size()};

// Same size and alignment as Kokkos::complex<double> (2 x 8 bytes). A
// vector complex holds its parts in two aligned SIMD registers.
static_assert(alignof(Sc) == 16);
static_assert(sizeof(Sc) == sizeof(C));
static_assert(alignof(Vc) == 2 * alignof(Simd));

// Whether pred holds for all four components of two 4-vectors.
template <typename T, typename R, typename Pred>
bool componentwise(const T& a, const R& b, Pred pred)
{
  for (int i {0}; i < 4; ++i)
    if (!pred(a[i], b[i]))
      return false;
  return true;
}

// Helper for exact comparisons. Match NaN and the sign of zero.
bool same(double a, double b)
{
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  if (a == 0.0 && b == 0.0)
    return std::signbit(a) == std::signbit(b);
  return a == b;
}

bool same(const Sc& a, const C& b)
{
  return same(a.real(), b.real()) && same(a.imag(), b.imag());
}

bool same(const Basic_vec4<double>& a, const Vec4& b)
{
  return componentwise(a, b, [](double x, double y) { return same(x, y); });
}

bool same(const Basic_cvec4<double>& a, const CVec4& b)
{
  return componentwise(a, b,
                       [](const Sc& x, const C& y) { return same(x, y); });
}

// Agreement up to rounding, as the SIMD types use FMA instructions.
// doctest::Approx fails for NaN and inf, added here. `scale` is the magnitude
// of the summed terms, as they can cancel. If they overflow, any result is
// accepted.
bool close(double a, double b, double scale)
{
  if (!std::isfinite(scale))
    return true;
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  if (a == b)
    return true;
  // A complex dot product rounds about 8 times with FMAs and 15 times
  // without, each by at most epsilon/2 of the term magnitude. 8 epsilon is
  // ten times the largest difference observed (0.82 epsilon), though not a
  // strict worst-case bound.
  return a == doctest::Approx(b)
                  .epsilon(8.0 * std::numeric_limits<double>::epsilon())
                  .scale(scale);
}

bool close(const Sc& a, const C& b, double scale)
{
  return close(a.real(), b.real(), scale) && close(a.imag(), b.imag(), scale);
}

bool close(const Basic_cvec4<double>& a, const CVec4& b, double scale)
{
  return componentwise(
      a, b, [&](const Sc& x, const C& y) { return close(x, y, scale); });
}

// 1-norm of a real or complex number, and the largest one among the
// components of a complex 4-vector.
double norm1(double x) { return std::fabs(x); }
double norm1(const C& z) { return std::fabs(z.real()) + std::fabs(z.imag()); }
double norm1(const CVec4& v)
{
  return std::max({norm1(v[0]), norm1(v[1]), norm1(v[2]), norm1(v[3])});
}

// Term magnitudes of a product and a quotient.
template <typename X, typename Y> double product_scale(const X& x, const Y& y)
{
  return norm1(x) * norm1(y);
}
template <typename X, typename Y> double quotient_scale(const X& x, const Y& y)
{
  return 2.0 * norm1(x) / norm1(y);
}

// Term magnitudes of the Minkowski dot products.
double dot_scale(const Vec4& a, const Vec4& b)
{
  double scale {0.0};
  for (int i {0}; i < 4; ++i)
    scale += std::fabs(a[i] * b[i]);
  return scale;
}

double dot_scale(const CVec4& a, const CVec4& b)
{
  double scale {0.0};
  for (int i {0}; i < 4; ++i)
    scale += product_scale(a[i], b[i]);
  return scale;
}

double dot_scale(const CVec4& a, const Vec4& b)
{
  double scale {0.0};
  for (int i {0}; i < 4; ++i)
    scale += norm1(a[i]) * std::fabs(b[i]);
  return scale;
}

// Lane-vs-scalar agreement. Both evaluate the same expressions, including the
// same FMAs, so the results agree exactly, except that Kokkos' AVX2 simd
// negates as 0 - x, so the sign of a zero can differ.
// Exact comparison that also matches NaN with NaN, but treats +0 and -0 as
// equal.
bool equal(double a, double b)
{
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  return a == b;
}

bool equal(const Sc& a, const Sc& b)
{
  return equal(a.re, b.re) && equal(a.im, b.im);
}

bool equal(const Basic_vec4<double>& a, const Basic_vec4<double>& b)
{
  return componentwise(a, b, [](double x, double y) { return equal(x, y); });
}

bool equal(const Basic_cvec4<double>& a, const Basic_cvec4<double>& b)
{
  return componentwise(a, b,
                       [](const Sc& x, const Sc& y) { return equal(x, y); });
}

// Lane l of a vector type, as the matching scalar type.
double lane(const Simd& v, std::size_t l) { return v[l]; }
Sc lane(const Vc& v, std::size_t l) { return {v.re[l], v.im[l]}; }
Basic_vec4<double> lane(const Basic_vec4<Simd>& v, std::size_t l)
{
  return {{v[0][l], v[1][l], v[2][l], v[3][l]}};
}
Basic_cvec4<double> lane(const Basic_cvec4<Simd>& v, std::size_t l)
{
  return {{lane(v[0], l), lane(v[1], l), lane(v[2], l), lane(v[3], l)}};
}

// The Basic_ counterpart of a reference type. Reals stay as they are.
double to_basic(double x) { return x; }
Sc to_basic(const C& c) { return {c.real(), c.imag()}; }
Basic_vec4<double> to_basic(const Vec4& v)
{
  return {{v[0], v[1], v[2], v[3]}};
}
Basic_cvec4<double> to_basic(const CVec4& v)
{
  return {{to_basic(v[0]), to_basic(v[1]), to_basic(v[2]), to_basic(v[3])}};
}

// Evaluate f on the inputs in the tuple `in`: once on the reference types and
// once on their Basic_ counterparts, or once on the vectors and once per lane
// on that lane's scalars.
template <typename F, typename... T>
bool matches_reference(F f, const std::tuple<T...>& in)
{
  return std::apply(
      [&](const T&... x) { return same(f(to_basic(x)...), f(x...)); }, in);
}

template <typename F, typename... T>
bool close_to_reference(F f, const std::tuple<T...>& in, double scale)
{
  return std::apply(
      [&](const T&... x) { return close(f(to_basic(x)...), f(x...), scale); },
      in);
}

template <typename F, typename... T>
bool lanes_match_scalars(F f, const std::tuple<T...>& in)
{
  return std::apply(
      [&](const T&... x) {
        const auto vec {f(x...)};
        for (std::size_t l {0}; l < kW; ++l)
          if (!equal(lane(vec, l), f(lane(x, l)...)))
            return false;
        return true;
      },
      in);
}

// Checks expr, written in terms of a, b and r, with a, b and r bound to the
// elements of the tuple `in` in the enclosing scope.
#define EXPR_LAMBDA(expr)                                                      \
  [&]([[maybe_unused]] auto a, [[maybe_unused]] auto b,                        \
      [[maybe_unused]] auto r) { return expr; }
#define CHECK_SAME(expr)                                                       \
  DOCTEST_CHECK_MESSAGE(matches_reference(EXPR_LAMBDA(expr), in), #expr)
#define CHECK_CLOSE(expr, scale)                                               \
  DOCTEST_CHECK_MESSAGE(close_to_reference(EXPR_LAMBDA(expr), in, scale), #expr)
#define CHECK_LANES(expr)                                                      \
  DOCTEST_CHECK_MESSAGE(lanes_match_scalars(EXPR_LAMBDA(expr), in), #expr)

// A vector whose lane l holds f(l).
template <typename F> Simd simd_from(F f)
{
  double buf[kW];
  for (std::size_t l {0}; l < kW; ++l)
    buf[l] = f(l);
  return Pepper_simd::load_unaligned<Simd>(buf);
}

// A vector complex whose lane l holds f(l).
template <typename F> Vc vc_from(F f)
{
  return {simd_from([&](std::size_t l) { return f(l).re; }),
          simd_from([&](std::size_t l) { return f(l).im; })};
}

// Signed, zero, tiny and huge values, including the overflow-prone regime
// that operator/'s 1-norm scaling exists for.
const C samples[] {
    C {0.0, 0.0},
    C {1.0, 0.0},
    C {0.0, 1.0},
    C {-1.0, 0.0},
    C {0.0, -1.0},
    C {3.0, -4.0},
    C {-2.5, 7.25},
    C {1e-300, 2e-300},
    C {1e300, -2e300},
    C {std::numeric_limits<double>::min(), 0.0},
    C {std::numeric_limits<double>::max(), 1.0},
    C {-0.0, 0.0},
};
constexpr std::size_t n_samples {sizeof(samples) / sizeof(samples[0])};

const double reals[] {0.0, 1.0, -1.0, 2.5, -1e300, 1e-300};
constexpr std::size_t n_reals {sizeof(reals) / sizeof(reals[0])};

} // namespace

DOCTEST_TEST_CASE("Simd width")
{
  // Always printed, to show which width the SIMD types were tested with.
  DOCTEST_MESSAGE("SIMD width: " << kW << " lane(s) of double");
#ifdef PEPPER_SIMD_ENABLED
  // Without a Kokkos_ARCH option that enables vector instructions, Kokkos
  // falls back to the scalar SIMD ABI, and a SIMD build silently gets W = 1.
  DOCTEST_CHECK(kW > 1);
#endif
}

DOCTEST_TEST_CASE("Basic_complex scalar arithmetic matches Kokkos::complex")
{
  for (const C& x : samples) {
    for (const C& y : samples) {
      for (double s : reals) {
        const std::tuple in {x, y, s};
        // A lane-uniform complex, which stays C on both sides.
        const C& k {y};
        const double prod {product_scale(x, y)};
        const double quot {quotient_scale(x, y)};

        CHECK_SAME(-a);
        CHECK_SAME(+a);
        CHECK_SAME(conj(a));
        CHECK_SAME(a.real());
        CHECK_SAME(a.imag());

        CHECK_SAME(a + b);
        CHECK_SAME(a - b);
        CHECK_CLOSE(a * b, prod);
        CHECK_CLOSE(a / b, quot);
        CHECK_SAME(a += b);
        CHECK_SAME(a -= b);
        CHECK_CLOSE(a *= b, prod);
        CHECK_CLOSE(a /= b, quot);

        CHECK_SAME(a + k);
        CHECK_SAME(k + a);
        CHECK_SAME(a - k);
        CHECK_SAME(k - a);
        CHECK_CLOSE(a * k, prod);
        CHECK_CLOSE(k * a, prod);
        CHECK_CLOSE(a / k, quot);
        CHECK_CLOSE(k / a, quotient_scale(y, x));
        CHECK_SAME(a += k);
        CHECK_SAME(a -= k);
        CHECK_CLOSE(a *= k, prod);
        CHECK_CLOSE(a /= k, quot);

        // A double argument must select the component-wise overloads, not a
        // conversion to C. For a = (1, 0) and r = -1 the two differ in the
        // sign of the imaginary zero.
        CHECK_SAME(a + r);
        CHECK_SAME(r + a);
        CHECK_SAME(a - r);
        CHECK_SAME(r - a);
        CHECK_SAME(a * r);
        CHECK_SAME(r * a);
        CHECK_SAME(a / r);
        CHECK_CLOSE(r / a, quotient_scale(s, x));
        CHECK_SAME(a += r);
        CHECK_SAME(a -= r);
        CHECK_SAME(a *= r);
        CHECK_SAME(a /= r);

        // C's fmadd is the unfused x * y + z.
        CHECK_CLOSE(fmadd(a, b, a), prod + norm1(x));
        CHECK_CLOSE(fmadd(a, k, b), prod + norm1(y));
        CHECK_CLOSE(fmadd(a, r, b), product_scale(x, s) + norm1(y));
      }
    }
  }
}

DOCTEST_TEST_CASE("fmadd fuses where the hardware has FMA")
{
  // x * x = 1 + 2^-29 + 2^-60 is not a double, so the rounded product p
  // misses it by 2^-60. A fused x * x - p keeps that difference, a separate
  // multiply and add rounds it away.
  const double x {1.0 + std::ldexp(1.0, -30)};
  const double p {x * x};
  const double expected {Pepper_simd::host_has_fma ? std::ldexp(1.0, -60)
                                                   : 0.0};
  DOCTEST_CHECK(Pepper_simd::fmadd(x, x, -p) == expected);
#if defined(KOKKOS_ARCH_AVX2) || defined(KOKKOS_ARCH_AVX512XEON)
  // Both architectures have FMA instructions.
  DOCTEST_CHECK(Pepper_simd::host_has_fma);
#endif

  const Simd vx {x};
  const Simd vfused {Pepper_simd::fmadd(vx, vx, Simd {-p})};
  for (std::size_t l {0}; l < kW; ++l)
    DOCTEST_CHECK(vfused[l] == expected);
}

DOCTEST_TEST_CASE("Basic_complex construction")
{
  const Sc zero;
  DOCTEST_CHECK(same(zero, C {}));
  DOCTEST_CHECK(same(zero, C {0.0, 0.0}));

  for (double r : reals) {
    // Implicit conversion from a real, as for C.
    const Sc x = r;
    DOCTEST_CHECK(same(x, C {r}));
    DOCTEST_CHECK(same([](const Sc& v) { return v; }(r), C {r}));
  }

  const Vc vzero;
  for (std::size_t l {0}; l < kW; ++l)
    DOCTEST_CHECK(same(lane(vzero, l), C {}));

  // A real converts implicitly, a per-lane real only explicitly.
  static_assert(std::is_convertible_v<double, Vc>);
  static_assert(std::is_constructible_v<Vc, Simd>);
  static_assert(!std::is_convertible_v<Simd, Vc>);

  const Simd r {simd_from([](std::size_t l) { return 0.5 - double(l); })};
  const Vc vbroadcast = 2.5;
  const Vc vreal {r};
  for (std::size_t l {0}; l < kW; ++l) {
    DOCTEST_CHECK(same(lane(vbroadcast, l), C {2.5}));
    DOCTEST_CHECK(same(lane(vreal, l), C {r[l]}));
  }
}

DOCTEST_TEST_CASE("Simd load_unaligned and store_unaligned round trip")
{
  // Offset by one element so that the pointer is not vector-aligned.
  double in[kW + 1];
  double out[kW + 1];
  for (std::size_t l {0}; l < kW + 1; ++l) {
    in[l] = 0.5 + double(l);
    out[l] = -1.0;
  }
  const Simd v {Pepper_simd::load_unaligned<Simd>(in + 1)};
  Pepper_simd::store_unaligned(v, out + 1);
  DOCTEST_CHECK(out[0] == -1.0);
  for (std::size_t l {0}; l < kW; ++l) {
    DOCTEST_CHECK(v[l] == in[l + 1]);
    DOCTEST_CHECK(out[l + 1] == in[l + 1]);
  }
}

DOCTEST_TEST_CASE("Basic_complex operator/ overflow guard")
{
  // |re| + |im| == 0 takes the special-cased arm: Kokkos returns
  // real(x)/0 + i*imag(x)/0 rather than the scaled quotient.
  const C zero {0.0, 0.0};
  for (const C& x : samples) {
    const std::tuple in {x, zero, 0.0};
    CHECK_SAME(a / b);
  }

  // Without the 1-norm scaling, re*re + im*im of these denominators would
  // overflow or underflow.
  const C big {1e300, 1e300};
  const C small {1e-300, 1e-300};
  const C one {1.0, 1.0};
  for (const auto& [x, y] : {std::pair {big, big}, std::pair {big, small},
                             std::pair {small, big}, std::pair {one, big}}) {
    const std::tuple in {x, y, 0.0};
    CHECK_CLOSE(a / b, quotient_scale(x, y));
  }

  const Sc q {to_basic(big) / to_basic(big)};
  DOCTEST_CHECK(std::isfinite(q.re));
  DOCTEST_CHECK(std::isfinite(q.im));
}

DOCTEST_TEST_CASE("Basic_complex vector lanes match the scalar path")
{
  const C k {0.5, -1.5};
  const double d {2.5};

  for (std::size_t off {0}; off < n_samples; ++off) {
    const std::tuple in {
        vc_from([&](std::size_t l) {
          return to_basic(samples[(off + l) % n_samples]);
        }),
        vc_from([&](std::size_t l) {
          return to_basic(samples[(off + 2 * l + 1) % n_samples]);
        }),
        simd_from([&](std::size_t l) { return reals[(off + l) % n_reals]; })};

    CHECK_LANES(+a);
    CHECK_LANES(-a);
    CHECK_LANES(conj(a));

    CHECK_LANES(a + b);
    CHECK_LANES(a - b);
    CHECK_LANES(a * b);
    // Some lanes take the zero-denominator arm and some the regular one,
    // within a single vector.
    CHECK_LANES(a / b);
    CHECK_LANES(a += b);
    CHECK_LANES(a -= b);
    CHECK_LANES(a *= b);
    CHECK_LANES(a /= b);

    // Mixed with a lane-uniform complex.
    CHECK_LANES(a + k);
    CHECK_LANES(k + a);
    CHECK_LANES(a - k);
    CHECK_LANES(k - a);
    CHECK_LANES(a * k);
    CHECK_LANES(k * a);
    CHECK_LANES(a / k);
    CHECK_LANES(k / a);
    CHECK_LANES(a += k);
    CHECK_LANES(a -= k);
    CHECK_LANES(a *= k);
    CHECK_LANES(a /= k);

    // Mixed with a lane-uniform real.
    CHECK_LANES(a + d);
    CHECK_LANES(d + a);
    CHECK_LANES(a - d);
    CHECK_LANES(d - a);
    CHECK_LANES(a * d);
    CHECK_LANES(d * a);
    CHECK_LANES(a / d);
    CHECK_LANES(d / a);
    CHECK_LANES(a += d);
    CHECK_LANES(a -= d);
    CHECK_LANES(a *= d);
    CHECK_LANES(a /= d);

    // Mixed with a per-lane real.
    CHECK_LANES(a + r);
    CHECK_LANES(r + a);
    CHECK_LANES(a - r);
    CHECK_LANES(r - a);
    CHECK_LANES(a * r);
    CHECK_LANES(r * a);
    CHECK_LANES(a / r);

    CHECK_LANES(fmadd(a, b, a));
    CHECK_LANES(fmadd(a, k, b));
    CHECK_LANES(fmadd(a, r, b));
  }
}

DOCTEST_TEST_CASE("Basic_vec4 reproduces Vec4 arithmetic")
{
  const Vec4 x {5.0, 1.0, 2.0, 3.0};
  const Vec4 y {7.0, -1.5, 0.5, 2.0};
  const std::tuple in {x, y, 2.5};

  CHECK_CLOSE(a * b, dot_scale(x, y));
  CHECK_CLOSE(a.abs2(), dot_scale(x, x));
  CHECK_SAME(a.p_plus());
  CHECK_SAME(a.p_minus());
  CHECK_SAME(-a);
  CHECK_SAME(a + b);
  CHECK_SAME(a - b);
  CHECK_SAME(a * r);
  CHECK_SAME(r * a);
  CHECK_SAME(a += b);
  CHECK_SAME(a -= b);
  CHECK_SAME(a *= r);

  // Vec4 has no unary + and no division.
  const Vec4 x_over_r {x[0] / 2.5, x[1] / 2.5, x[2] / 2.5, x[3] / 2.5};
  Basic_vec4<double> v {to_basic(x)};
  v /= 2.5;
  DOCTEST_CHECK(same(+to_basic(x), x));
  DOCTEST_CHECK(same(to_basic(x) / 2.5, x_over_r));
  DOCTEST_CHECK(same(v, x_over_r));
}

DOCTEST_TEST_CASE("Basic_vec4 vector lanes match the scalar path")
{
  Basic_vec4<Simd> va, vb;
  for (int i {0}; i < 4; ++i) {
    va[i] = simd_from([&](std::size_t l) {
      return 10.0 + double(l) - 1.5 * double(i) * double(l + 1);
    });
    vb[i] = simd_from(
        [&](std::size_t l) { return 0.25 * double(i + 1) - double(l * l); });
  }
  const std::tuple in {
      va, vb, simd_from([](std::size_t l) { return 0.5 + double(l); })};

  CHECK_LANES(a * b);
  CHECK_LANES(a.abs2());
  CHECK_LANES(a.p_plus());
  CHECK_LANES(a.p_minus());
  CHECK_LANES(+a);
  CHECK_LANES(-a);
  CHECK_LANES(a + b);
  CHECK_LANES(a - b);
  CHECK_LANES(a += b);
  CHECK_LANES(a -= b);

  // A lane-uniform real, and a per-lane one.
  CHECK_LANES(a * 2.5);
  CHECK_LANES(2.5 * a);
  CHECK_LANES(a / 2.5);
  CHECK_LANES(a *= 2.5);
  CHECK_LANES(a /= 2.5);
  CHECK_LANES(a * r);
  CHECK_LANES(r * a);
  CHECK_LANES(a / r);
  CHECK_LANES(a *= r);
  CHECK_LANES(a /= r);
}

DOCTEST_TEST_CASE("Basic_cvec4 reproduces CVec4 arithmetic")
{
  const CVec4 x {C {1.0, 2.0}, C {3.0, -1.0}, C {-0.5, 0.25}, C {2.0, 2.0}};
  const CVec4 y {C {0.5, -1.0}, C {1.5, 2.5}, C {-2.0, 0.0}, C {1.0, -3.0}};
  const Vec4 v {7.0, -1.5, 0.5, 2.0};
  const C k {0.5, -1.5};
  {
    const std::tuple in {x, y, v};
    CHECK_CLOSE(a * b, dot_scale(x, y));
    CHECK_CLOSE(a * r, dot_scale(x, v));
    CHECK_CLOSE(r * a, dot_scale(x, v));
    CHECK_CLOSE(a.abs2(), dot_scale(x, x));
    CHECK_SAME(a.p_plus());
    CHECK_SAME(a.p_minus());
    CHECK_SAME(a + b);
    CHECK_SAME(a - b);
    CHECK_SAME(a += b);
    CHECK_SAME(a -= b);

    // A lane-uniform complex, which stays C on both sides, and a double,
    // which converts to C.
    CHECK_CLOSE(a * k, product_scale(x, k));
    CHECK_CLOSE(k * a, product_scale(x, k));
    CHECK_CLOSE(a *= k, product_scale(x, k));
    CHECK_CLOSE(a / k, quotient_scale(x, k));
    CHECK_CLOSE(a /= k, quotient_scale(x, k));
    CHECK_CLOSE(a * 2.5, product_scale(x, 2.5));
    CHECK_CLOSE(2.5 * a, product_scale(x, 2.5));
  }
  {
    // b is C for CVec4 and Basic_complex for Basic_cvec4.
    const std::tuple in {x, k, v};
    CHECK_CLOSE(a * b, product_scale(x, k));
    CHECK_CLOSE(b * a, product_scale(x, k));
    CHECK_CLOSE(a *= b, product_scale(x, k));
    CHECK_CLOSE(a / b, quotient_scale(x, k));
    CHECK_CLOSE(a /= b, quotient_scale(x, k));
    CHECK_SAME(r * b);
    CHECK_SAME(b * r);
  }

  // CVec4 has no unary + and -, and promotes a Vec4 with its constructor.
  DOCTEST_CHECK(same(+to_basic(x), x));
  DOCTEST_CHECK(same(-to_basic(x), CVec4 {-x[0], -x[1], -x[2], -x[3]}));
  DOCTEST_CHECK(same(Pepper_simd::to_complex(to_basic(v)), CVec4 {v}));

  // operator*= and operator/= have no double overload, so a double converts
  // to C and gets the full complex multiply or divide, as for CVec4. For a
  // zero imaginary part that gives +0 where a component-wise scaling would
  // give -0.
  {
    const CVec4 z {C {1.0, 0.0}, C {0.0, 1.0}, C {-2.0, 0.0}, C {0.0, 0.0}};
    const std::tuple in {z, y, v};
    CHECK_SAME(a *= -1.0);
    CHECK_SAME(a /= -2.0);
  }
}

DOCTEST_TEST_CASE("Basic_cvec4 vector lanes match the scalar path")
{
  const C k {0.5, -1.5};
  Basic_cvec4<Simd> va, vb;
  Basic_vec4<Simd> vr;
  for (int i {0}; i < 4; ++i) {
    va[i] = vc_from([&](std::size_t l) {
      return Sc {1.0 + double(l) - 0.5 * double(i),
                 double(i) - 2.0 * double(l)};
    });
    vb[i] = vc_from([&](std::size_t l) {
      return Sc {0.25 * double(i + 1) - double(l), 1.5 + double(l * i)};
    });
    vr[i] = simd_from(
        [&](std::size_t l) { return 8.0 - double(i) + 0.75 * double(l); });
  }
  const Simd s {simd_from([](std::size_t l) { return 0.5 + double(l); })};
  const Vc vk {vc_from([&](std::size_t l) { return Sc {s[l], -double(l)}; })};
  {
    const std::tuple in {va, vb, vr};
    CHECK_LANES(a * b);
    CHECK_LANES(a * r);
    CHECK_LANES(r * a);
    CHECK_LANES(a.abs2());
    CHECK_LANES(a.p_plus());
    CHECK_LANES(a.p_minus());
    CHECK_LANES(+a);
    CHECK_LANES(-a);
    CHECK_LANES(a + b);
    CHECK_LANES(a - b);
    CHECK_LANES(a += b);
    CHECK_LANES(a -= b);
    CHECK_LANES(Pepper_simd::to_complex(r));

    // A lane-uniform complex, and a double, which converts to C.
    CHECK_LANES(a * k);
    CHECK_LANES(k * a);
    CHECK_LANES(a / k);
    CHECK_LANES(a *= k);
    CHECK_LANES(a /= k);
    CHECK_LANES(a * 2.5);
    CHECK_LANES(2.5 * a);
    CHECK_LANES(a *= 2.5);
    CHECK_LANES(a /= -2.0);
  }
  {
    // b is a per-lane complex.
    const std::tuple in {va, vk, vr};
    CHECK_LANES(a * b);
    CHECK_LANES(b * a);
    CHECK_LANES(a / b);
    CHECK_LANES(a *= b);
    CHECK_LANES(a /= b);
    CHECK_LANES(r * b);
    CHECK_LANES(b * r);
  }
  {
    // b is a per-lane real.
    const std::tuple in {va, s, vr};
    CHECK_LANES(a * b);
    CHECK_LANES(b * a);
    CHECK_LANES(a / b);
    CHECK_LANES(a *= b);
    CHECK_LANES(a /= b);
  }
}

// ---------------------------------------------------------------------------
// The cross-event view of the event data, Simd_event_data. It requires the
// split current storage and the stride-1 event index of PEPPER_SIMD_ENABLED
// builds.
#ifdef PEPPER_SIMD_ENABLED

// Type-checks every member, not just the ones the tests below call. Only the
// host instantiation: in a host-only build, the default memory space is
// HostSpace.
template class Pepper_simd::Simd_event_data<Event_data<Kokkos::HostSpace>>;

namespace {

using Host_data = Event_data<Kokkos::HostSpace>;
using Simd_view = Pepper_simd::Simd_event_data<Host_data>;

// A small batch with a partial last group, five particles with summed
// helicities, i.e. external currents in both helicities.
Host_data make_event_data()
{
  Host_data data;
  data.batch_size = 3 * int(kW) + 1;
  data.n_phase_space_random_numbers = 4;
  data.helicity_treatment = Pepper::Helicity_treatment::summed;
  data.n_helicity_blocks = 1;
  data.n_ptcl = 5;
  data.n_external_states = data.n_ptcl;
  data.n_internal_states = (data.n_ptcl * (data.n_ptcl - 1)) / 2;
  data.n_perm = 2;
  data.n_me = 2 * data.n_perm;
  detail::configure_helicity_state_counts(data);
  detail::configure_storage(data);
  detail::configure_weight_and_me2_storage(data);
  return data;
}

// A different value for every element of every table, such that reading the
// wrong event, column or table is detected.
double pattern(int table, int evt, int col)
{
  return 1000.0 * table + 10.0 * col + 0.01 * evt;
}

void fill_with_pattern(const Host_data& data)
{
  const int n_cur {data.n_internal_states + data.n_external_helicity_states};
  const int n_mom {data.n_internal_states + data.n_external_states};
  for (int evt {0}; evt < data.batch_size; ++evt) {
    for (int col {0}; col < n_cur; ++col) {
      data._c0.set(evt, col, C {pattern(0, evt, col), -pattern(1, evt, col)});
      data._c1.set(evt, col, C {pattern(2, evt, col), -pattern(3, evt, col)});
      data._c2.set(evt, col, C {pattern(4, evt, col), -pattern(5, evt, col)});
      data._c3.set(evt, col, C {pattern(6, evt, col), -pattern(7, evt, col)});
    }
    for (int col {0}; col < n_mom; ++col) {
      data.e(evt, col) = pattern(8, evt, col);
      data.px(evt, col) = pattern(9, evt, col);
      data.py(evt, col) = pattern(10, evt, col);
      data.pz(evt, col) = pattern(11, evt, col);
    }
    for (int col {0}; col < data.n_me; ++col) {
      data.me_real(evt, col) = pattern(12, evt, col);
      data.me_imag(evt, col) = pattern(13, evt, col);
    }
  }
}

} // namespace

DOCTEST_TEST_CASE("Simd_event_data group geometry")
{
  DOCTEST_CHECK(Pepper_simd::W == kW);
  DOCTEST_CHECK(HELICITY_BLOCK_SIZE % Pepper_simd::W == 0);
  DOCTEST_CHECK(Pepper_simd::n_groups(0) == 0);
  DOCTEST_CHECK(Pepper_simd::n_groups(1) == 1);
  DOCTEST_CHECK(Pepper_simd::n_groups(int(kW)) == 1);
  DOCTEST_CHECK(Pepper_simd::n_groups(int(kW) + 1) == 2);
  DOCTEST_CHECK(Pepper_simd::n_groups(32) == 32 / int(kW));
}

DOCTEST_TEST_CASE("Event tables follow the placement plan")
{
  const Host_data data {make_event_data()};
  std::vector<int> n_columns(4, int(data.e.extent(1)));
  n_columns.insert(n_columns.end(), 8, int(data._c0.re().extent(1)));
  const L1_data_cache cache {host_l1_data_cache()};
  const Event_table_placement plan {
      plan_event_table_placement(data.batch_size, n_columns, cache)};

  const std::size_t n_rows {std::size_t(plan.n_rows)};
  DOCTEST_CHECK(data.n_event_rows == plan.n_rows);
  DOCTEST_CHECK(data.n_event_rows % int(kW) == 0);
  DOCTEST_CHECK(data.n_event_rows >= Pepper_simd::n_groups(data.batch_size) *
                                         int(kW));
  DOCTEST_CHECK(data.e.extent(0) == n_rows);
  DOCTEST_CHECK(data._c3.im().extent(0) == n_rows);
  DOCTEST_CHECK(data.me_imag.extent(0) == n_rows);
  DOCTEST_CHECK(data.w.extent(0) == std::size_t(data.batch_size));

  // Each table starts in the L1 set the plan gives it, and lies inside the
  // owning allocation.
  const double* const tables[] {
      data.e.data(),        data.px.data(),       data.py.data(),
      data.pz.data(),       data._c0.re().data(), data._c0.im().data(),
      data._c1.re().data(), data._c1.im().data(), data._c2.re().data(),
      data._c2.im().data(), data._c3.re().data(), data._c3.im().data()};
  const double* const begin {data.placed_tables.data()};
  const double* const end {begin + data.placed_tables.extent(0)};
  for (std::size_t t {0}; t < n_columns.size(); ++t) {
    DOCTEST_INFO("table ", t);
    const std::size_t line {std::size_t(cache.line_size)};
    const auto set {reinterpret_cast<std::uintptr_t>(tables[t]) / line %
                    cache.n_sets};
    DOCTEST_CHECK(set == plan.offsets[t] * 8 / line % cache.n_sets);
    DOCTEST_CHECK(tables[t] >= begin);
    DOCTEST_CHECK(tables[t] + n_rows * n_columns[t] <= end);
  }

  // The padding rows behind the weights are cut-away events.
  for (int evt {data.batch_size}; evt < data.n_event_rows; ++evt)
    DOCTEST_CHECK(data.w.data()[evt] == 0.0);
}

DOCTEST_TEST_CASE("Simd_event_data loads match the scalar accessors")
{
  const Host_data data {make_event_data()};
  fill_with_pattern(data);
  const Simd_view simd {data};

  for (int g {0}; g + int(kW) <= data.batch_size; g += int(kW)) {
    for (std::size_t l {0}; l < kW; ++l) {
      const int evt {g + int(l)};
      for (int p {0}; p < data.n_ptcl; ++p) {
        for (Helicity h : {Helicity::plus, Helicity::minus}) {
          const auto c {simd.c(g, p, h)};
          const CVec4 ref {data.c(evt, p, h)};
          for (int mu {0}; mu < 4; ++mu) {
            DOCTEST_CHECK(c[mu].re[l] == ref[mu].real());
            DOCTEST_CHECK(c[mu].im[l] == ref[mu].imag());
          }
        }
        const auto mom {simd.p(g, p)};
        DOCTEST_CHECK(mom[0][l] == data.e(evt, p));
        DOCTEST_CHECK(mom[1][l] == data.px(evt, p));
        DOCTEST_CHECK(mom[2][l] == data.py(evt, p));
        DOCTEST_CHECK(mom[3][l] == data.pz(evt, p));
      }
      for (int i {0}; i < data.n_internal_states; ++i) {
        const auto c {simd.internal_c(g, i)};
        const CVec4 ref {data.internal_c(evt, i)};
        for (int mu {0}; mu < 4; ++mu) {
          DOCTEST_CHECK(c[mu].re[l] == ref[mu].real());
          DOCTEST_CHECK(c[mu].im[l] == ref[mu].imag());
        }
        const auto mom {simd.internal_p(g, i)};
        const int col {data.n_external_states + i};
        DOCTEST_CHECK(mom[0][l] == data.e(evt, col));
        DOCTEST_CHECK(mom[1][l] == data.px(evt, col));
        DOCTEST_CHECK(mom[2][l] == data.py(evt, col));
        DOCTEST_CHECK(mom[3][l] == data.pz(evt, col));
      }
    }
  }
}

DOCTEST_TEST_CASE("Simd_event_data stores touch only their own group")
{
  const Host_data data {make_event_data()};
  fill_with_pattern(data);
  const Simd_view simd {data};

  // Write internal current i and internal momentum i of the second group.
  const int g {int(kW)};
  const int i {3};
  double vals[kW];
  Simd_view::CVec c;
  for (int mu {0}; mu < 4; ++mu) {
    for (std::size_t l {0}; l < kW; ++l)
      vals[l] = -1.0 - mu - 0.125 * double(l);
    const Simd re {Pepper_simd::load_unaligned<Simd>(vals)};
    c[mu] = Vc {re, -re};
  }
  simd.set_internal_c(g, i, c);
  simd.internal_e(g, i, c[0].re);
  simd.internal_pz(g, i, c[3].re);

  const int n_cur {data.n_internal_states + data.n_external_helicity_states};
  const int n_mom {data.n_internal_states + data.n_external_states};
  const int cur_col {data.n_external_helicity_states + i};
  const int mom_col {data.n_external_states + i};
  for (int evt {0}; evt < data.batch_size; ++evt) {
    const bool in_group {evt >= g && evt < g + int(kW)};
    const std::size_t l {std::size_t(evt - g)};
    for (int col {0}; col < n_cur; ++col) {
      const C c0 {data._c0.get(evt, col)};
      const C c3 {data._c3.get(evt, col)};
      if (in_group && col == cur_col) {
        DOCTEST_CHECK(c0.real() == c[0].re[l]);
        DOCTEST_CHECK(c0.imag() == c[0].im[l]);
        DOCTEST_CHECK(c3.real() == c[3].re[l]);
        DOCTEST_CHECK(c3.imag() == c[3].im[l]);
      }
      else {
        DOCTEST_CHECK(c0.real() == pattern(0, evt, col));
        DOCTEST_CHECK(c0.imag() == -pattern(1, evt, col));
        DOCTEST_CHECK(c3.real() == pattern(6, evt, col));
        DOCTEST_CHECK(c3.imag() == -pattern(7, evt, col));
      }
    }
    for (int col {0}; col < n_mom; ++col) {
      if (in_group && col == mom_col) {
        DOCTEST_CHECK(data.e(evt, col) == c[0].re[l]);
        DOCTEST_CHECK(data.pz(evt, col) == c[3].re[l]);
      }
      else {
        DOCTEST_CHECK(data.e(evt, col) == pattern(8, evt, col));
        DOCTEST_CHECK(data.pz(evt, col) == pattern(11, evt, col));
      }
      DOCTEST_CHECK(data.px(evt, col) == pattern(9, evt, col));
      DOCTEST_CHECK(data.py(evt, col) == pattern(10, evt, col));
    }
  }
}

DOCTEST_TEST_CASE("Simd_event_data matrix-element updates skip dead lanes")
{
  const Host_data data {make_event_data()};
  fill_with_pattern(data);
  const Simd_view simd {data};

  // Second group: every other lane is cut away. The deltas of the dead lanes
  // are NaN, as garbage from a cut-away event could be.
  const int g {int(kW)};
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  double d[kW];
  for (std::size_t l {0}; l < kW; ++l) {
    const bool live {l % 2 == 0};
    data.w(g + int(l)) = live ? 1.0 : 0.0;
    d[l] = live ? 0.5 + double(l) : nan;
  }
  const Simd delta {Pepper_simd::load_unaligned<Simd>(d)};

  const int perm {1};
  simd.add_me(g, perm, {delta, -delta});
  simd.alt_me_real(g, perm, simd.alt_me_real(g, perm) + delta);
  simd.alt_me_imag(g, perm, simd.alt_me_imag(g, perm) - delta);
  simd.add_alt_me(g, 0, {delta, -delta});

  const int alt {data.n_perm + perm};
  const int alt0 {data.n_perm};
  for (std::size_t l {0}; l < kW; ++l) {
    const int evt {g + int(l)};
    const bool live {l % 2 == 0};
    const double add {live ? d[l] : 0.0};
    DOCTEST_CHECK(data.me_real(evt, perm) == pattern(12, evt, perm) + add);
    DOCTEST_CHECK(data.me_imag(evt, perm) == pattern(13, evt, perm) - add);
    DOCTEST_CHECK(data.me_real(evt, alt) == pattern(12, evt, alt) + add);
    DOCTEST_CHECK(data.me_imag(evt, alt) == pattern(13, evt, alt) - add);
    DOCTEST_CHECK(data.me_real(evt, alt0) == pattern(12, evt, alt0) + add);
    DOCTEST_CHECK(data.me_imag(evt, alt0) == pattern(13, evt, alt0) - add);
  }

  DOCTEST_CHECK_FALSE(simd.none_live(g));
  for (std::size_t l {0}; l < kW; ++l)
    data.w(2 * int(kW) + int(l)) = 0.0;
  DOCTEST_CHECK(simd.none_live(2 * int(kW)));
  data.w(3 * int(kW) - 1) = 1.0;
  DOCTEST_CHECK_FALSE(simd.none_live(2 * int(kW)));
}

#endif
