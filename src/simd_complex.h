/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIMD_COMPLEX_H
#define PEPPER_SIMD_COMPLEX_H

#include "math.h"

#include <Kokkos_Core.hpp>
#include <Kokkos_SIMD.hpp>

#include <cmath>
#include <type_traits>

// Complex number type for SIMD kernels, generic over its real type T (double,
// or a Kokkos SIMD vector of doubles). It stores the real and imaginary parts
// separately.
// This is needed, as Kokkos::complex cannot hold a SIMD type: it static_asserts
// that its real type is a plain floating-point type.
// Additionally, the interleaved (re, im) storage of Kokkos::complex would
// require de-interleaving the real and imaginary parts of the next W events,
// which is slow in SIMD kernels. Basic_complex keeps the two parts in separate
// members. With T = Kokkos::Experimental::simd<double>, each part is one
// vector register, and complex arithmetic needs no shuffles between them.
//
// The arithmetic follows the implementation of Kokkos::complex.
// For performance reasons, a product summed with another term is fused into
// one FMA (see fmadd below) when the hardware supports FMA instructions.
// Results can then differ from C (Kokkos::complex<double>) in the last digits.

namespace Pepper_simd {

// Whether host code is compiled for an instruction set with an FMA
// instruction, e.g. AVX2 or AVX-512 on x86-64, or AArch64. Without one,
// Kokkos::fma falls back to a slow software emulation.
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(FP_FAST_FMA)
inline constexpr bool host_has_fma {true};
#else
inline constexpr bool host_has_fma {false};
#endif

// a * b + c, as one fused multiply-add where the hardware has an FMA
// instruction (always true on GPUs).
// Fusing saves an instruction and a rounding step.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION T fmadd(const T& a, const T& b, const T& c)
{
  KOKKOS_IF_ON_DEVICE((return Kokkos::fma(a, b, c);))
  KOKKOS_IF_ON_HOST((
      if constexpr (host_has_fma) { return Kokkos::fma(a, b, c); } else {
        return a * b + c;
      }))
}

// Per-lane select, m ? a : b: a ternary for plain doubles, and Kokkos'
// condition() for SIMD types, which has no overload for plain doubles.
KOKKOS_FORCEINLINE_FUNCTION double select(bool m, double a, double b)
{
  return m ? a : b;
}

template <typename M, typename V>
KOKKOS_FORCEINLINE_FUNCTION V select(const M& m, const V& a, const V& b)
{
  return Kokkos::Experimental::condition(m, a, b);
}

// Removes the overload unless T is a SIMD type, i.e. not plain double. Used
// for per-lane (per-event) scalar overloads.
template <typename T, typename R>
using If_simd = std::enable_if_t<!std::is_same_v<T, double>, R>;

// Removes the overload unless U is exactly T. Used as a defaulted template
// parameter, so that an argument of another type is not implicitly converted
// to T to match this overload.
template <typename U, typename T>
using If_same = std::enable_if_t<std::is_same_v<U, T>>;

// Helper for unaligned whole-vector load and store for SIMD types.
// Kokkos 4.7 only has the copy_from and copy_to members, which Kokkos 5.2
// removed. Kokkos 5.0 added simd_unchecked_load and simd_unchecked_store.
template <typename V>
KOKKOS_FORCEINLINE_FUNCTION V load_unaligned(const double* ptr)
{
#if KOKKOS_VERSION >= 50000
  return Kokkos::Experimental::simd_unchecked_load<V>(
      ptr, Kokkos::Experimental::simd_flag_default);
#else
  V v;
  v.copy_from(ptr, Kokkos::Experimental::simd_flag_default);
  return v;
#endif
}

template <typename V>
KOKKOS_FORCEINLINE_FUNCTION void store_unaligned(const V& v, double* ptr)
{
#if KOKKOS_VERSION >= 50000
  Kokkos::Experimental::simd_unchecked_store(
      v, ptr, Kokkos::Experimental::simd_flag_default);
#else
  v.copy_to(ptr, Kokkos::Experimental::simd_flag_default);
#endif
}

template <typename T> struct alignas(2 * alignof(T)) Basic_complex {
  T re {0.0};
  T im {0.0};

  // Zero-initializes, like Kokkos::complex.
  KOKKOS_DEFAULTED_FUNCTION Basic_complex() = default;

  KOKKOS_FORCEINLINE_FUNCTION constexpr Basic_complex(const T& re_,
                                                      const T& im_)
      : re(re_),
        im(im_)
  {
  }

  KOKKOS_FORCEINLINE_FUNCTION constexpr Basic_complex(double v)
      : re(T(v)),
        im(T(0.0))
  {
  }

  // Per-lane (per-event) real; vanishes for T = double.
  template <typename U, typename = If_same<U, T>, typename = If_simd<U, void>>
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit Basic_complex(const U& re_)
      : re(re_),
        im(T(0.0))
  {
  }

  KOKKOS_FORCEINLINE_FUNCTION T real() const { return re; }
  KOKKOS_FORCEINLINE_FUNCTION T imag() const { return im; }

  // In place arithmetic operators forward to the standard binary operators.
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator+=(const Basic_complex& y)
  {
    return *this = *this + y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator+=(const C& y)
  {
    return *this = *this + y;
  }
  // Real part only, like Kokkos::complex::operator+=(RealType).
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator+=(double y)
  {
    return *this = *this + y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator-=(const Basic_complex& y)
  {
    return *this = *this - y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator-=(const C& y)
  {
    return *this = *this - y;
  }
  // Real part only, like Kokkos::complex::operator-=(RealType).
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator-=(double y)
  {
    return *this = *this - y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator*=(const Basic_complex& y)
  {
    return *this = *this * y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator*=(const C& y)
  {
    return *this = *this * y;
  }
  // Component-wise, like Kokkos::complex::operator*=(RealType).
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator*=(double y)
  {
    return *this = *this * y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator/=(const Basic_complex& y)
  {
    return *this = *this / y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator/=(const C& y)
  {
    return *this = *this / y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex& operator/=(double y)
  {
    return *this = *this / y;
  }
};

// ----------------------------------------------------------------- unary +/-

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(const Basic_complex<T>& x)
{
  return x;
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(const Basic_complex<T>& x)
{
  return {-x.re, -x.im};
}

// ------------------------------------------------------------- addition

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(const Basic_complex<T>& x, const Basic_complex<T>& y)
{
  return {x.re + y.re, x.im + y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(const Basic_complex<T>& x, const C& y)
{
  return {x.re + y.real(), x.im + y.imag()};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(const C& x, const Basic_complex<T>& y)
{
  return {x.real() + y.re, x.imag() + y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(const Basic_complex<T>& x, double y)
{
  return {x.re + y, x.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator+(double x, const Basic_complex<T>& y)
{
  return {x + y.re, y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator+(const Basic_complex<T>& x, const T& y)
{
  return {x.re + y, x.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator+(const T& x, const Basic_complex<T>& y)
{
  return {x + y.re, y.im};
}

// ---------------------------------------------------------- subtraction

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(const Basic_complex<T>& x, const Basic_complex<T>& y)
{
  return {x.re - y.re, x.im - y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(const Basic_complex<T>& x, const C& y)
{
  return {x.re - y.real(), x.im - y.imag()};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(const C& x, const Basic_complex<T>& y)
{
  return {x.real() - y.re, x.imag() - y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(const Basic_complex<T>& x, double y)
{
  return {x.re - y, x.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator-(double x, const Basic_complex<T>& y)
{
  return {x - y.re, -y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator-(const Basic_complex<T>& x, const T& y)
{
  return {x.re - y, x.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator-(const T& x, const Basic_complex<T>& y)
{
  return {x - y.re, -y.im};
}

// ------------------------------------------------------- multiplication

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator*(const Basic_complex<T>& x, const Basic_complex<T>& y)
{
  return {fmadd(x.re, y.re, -(x.im * y.im)), fmadd(x.re, y.im, x.im * y.re)};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator*(const Basic_complex<T>& x, const C& y)
{
  return x * Basic_complex<T>(T(y.real()), T(y.imag()));
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator*(const C& x, const Basic_complex<T>& y)
{
  return Basic_complex<T>(T(x.real()), T(x.imag())) * y;
}

// Kokkos' operator*(RealType, complex) and operator*(complex, RealType) both
// multiply the real from the left, so both orders give x * re and x * im.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator*(const Basic_complex<T>& y, double x)
{
  return {x * y.re, x * y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator*(double x, const Basic_complex<T>& y)
{
  return {x * y.re, x * y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator*(const Basic_complex<T>& y, const T& x)
{
  return {x * y.re, x * y.im};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator*(const T& x, const Basic_complex<T>& y)
{
  return {x * y.re, x * y.im};
}

// --------------------------------------------------- fused multiply-add

// x * y + z, with each part a chain of two FMAs (see fmadd above). Without
// FMA hardware unfused, rounding like the same expression on C.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T> fmadd(const Basic_complex<T>& x,
                                                   const Basic_complex<T>& y,
                                                   const Basic_complex<T>& z)
{
  KOKKOS_IF_ON_HOST((if constexpr (!host_has_fma) { return x * y + z; }))
  return {fmadd(x.re, y.re, fmadd(-x.im, y.im, z.re)),
          fmadd(x.re, y.im, fmadd(x.im, y.re, z.im))};
}

// Mixed with a lane-uniform C, which is broadcast to all lanes.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
fmadd(const Basic_complex<T>& x, const C& y, const Basic_complex<T>& z)
{
  return fmadd(x, Basic_complex<T>(T(y.real()), T(y.imag())), z);
}

// Real y, one FMA per part.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
fmadd(const Basic_complex<T>& x, const T& y, const Basic_complex<T>& z)
{
  return {fmadd(x.re, y, z.re), fmadd(x.im, y, z.im)};
}

// ------------------------------------------------------------- division

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator/(const Basic_complex<T>& x, double y)
{
  return {x.re / y, x.im / y};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_complex<T>>
operator/(const Basic_complex<T>& x, const T& y)
{
  return {x.re / y, x.im / y};
}

// As Kokkos' operator/(RealType, complex), which is complex(x) / y.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator/(double x, const Basic_complex<T>& y)
{
  return Basic_complex<T>(T(x), T(0.0)) / y;
}

// Similar to Kokkos' operator/(complex, complex).
// Scale by the 1-norm of the denominator to avoid overflows.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator/(const Basic_complex<T>& x, const Basic_complex<T>& y)
{
  const T s {Kokkos::abs(y.re) + Kokkos::abs(y.im)};
  const Basic_complex<T> x_scaled {x.re / s, x.im / s};

  // If s is zero, then y is zero and y/s is NaN. Return the scaled numerator
  // instead, i.e. x/0, same as Kokkos::complex. Both results are computed
  // and selected per lane.
  const auto is_zero = (s == T(0));
  const Basic_complex<T> y_conj_scaled {y.re / s, -(y.im) / s};
  const T y_scaled_abs {fmadd(y_conj_scaled.re, y_conj_scaled.re,
                              y_conj_scaled.im * y_conj_scaled.im)};
  const Basic_complex<T> result {x_scaled * y_conj_scaled};
  return {select(is_zero, x_scaled.re, result.re / y_scaled_abs),
          select(is_zero, x_scaled.im, result.im / y_scaled_abs)};
}

// Mixed with a lane-uniform C, which is broadcast to all lanes.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator/(const Basic_complex<T>& x, const C& y)
{
  return x / Basic_complex<T>(T(y.real()), T(y.imag()));
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T>
operator/(const C& x, const Basic_complex<T>& y)
{
  return Basic_complex<T>(T(x.real()), T(x.imag())) / y;
}

// As Kokkos::conj. Call it unqualified, so that ADL picks this overload for
// a Basic_complex and Kokkos::conj for a C.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<T> conj(const Basic_complex<T>& x)
{
  return {x.re, -x.im};
}

} // namespace Pepper_simd

#endif
