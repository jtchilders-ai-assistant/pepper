/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SIMD_VEC4_H
#define PEPPER_SIMD_VEC4_H

#include "simd_complex.h"

#include <Kokkos_Core.hpp>

// Real and complex Lorentz 4-vectors, generic over their scalar type.
// The metric is (+,-,-,-) and the component order (E, px, py, pz), as for
// Vec4 and CVec4.
//
// These are separate types rather than templated versions of Vec4 and CVec4,
// and are intended for use in SIMD kernels, where the scalar type is a Kokkos
// SIMD vector of doubles.

namespace Pepper_simd {

// ------------------------------------------------------------- real 4-vector

template <typename T> struct Basic_vec4 {
  T p[4] {};

  KOKKOS_FORCEINLINE_FUNCTION T& operator[](int i) { return p[i]; }
  KOKKOS_FORCEINLINE_FUNCTION const T& operator[](int i) const { return p[i]; }

  KOKKOS_FORCEINLINE_FUNCTION T abs2() const { return (*this) * (*this); }
  KOKKOS_FORCEINLINE_FUNCTION T p_plus() const { return p[0] + p[3]; }
  KOKKOS_FORCEINLINE_FUNCTION T p_minus() const { return p[0] - p[3]; }

  // In place arithmetic operators forward to the standard binary operators.
  KOKKOS_FORCEINLINE_FUNCTION Basic_vec4& operator+=(const Basic_vec4& y)
  {
    return *this = *this + y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_vec4& operator-=(const Basic_vec4& y)
  {
    return *this = *this - y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_vec4& operator*=(double s)
  {
    return *this = *this * s;
  }
  template <typename U, typename = If_same<U, T>>
  KOKKOS_FORCEINLINE_FUNCTION If_simd<U, Basic_vec4&> operator*=(const U& s)
  {
    return *this = *this * s;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_vec4& operator/=(double s)
  {
    return *this = *this / s;
  }
  template <typename U, typename = If_same<U, T>>
  KOKKOS_FORCEINLINE_FUNCTION If_simd<U, Basic_vec4&> operator/=(const U& s)
  {
    return *this = *this / s;
  }
};

// ----------------------------------------------------------------- unary +/-

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator+(const Basic_vec4<T>& a)
{
  return a;
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator-(const Basic_vec4<T>& a)
{
  return {{-a[0], -a[1], -a[2], -a[3]}};
}

// ---------------------------------------------------- addition, subtraction

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator+(const Basic_vec4<T>& a,
                                                    const Basic_vec4<T>& b)
{
  return {{a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator-(const Basic_vec4<T>& a,
                                                    const Basic_vec4<T>& b)
{
  return {{a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]}};
}

// ------------------------------------------------------- multiplication

// Minkowski dot product, (+,-,-,-), same term order as Vec4's operator*.
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION T operator*(const Basic_vec4<T>& a,
                                        const Basic_vec4<T>& b)
{
  T sum {a[0] * b[0]};
  for (int i {1}; i < 4; ++i)
    sum = fmadd(-a[i], b[i], sum);
  return sum;
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator*(const Basic_vec4<T>& a,
                                                    double s)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator*(double s,
                                                    const Basic_vec4<T>& a)
{
  return {{s * a[0], s * a[1], s * a[2], s * a[3]}};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_vec4<T>>
operator*(const Basic_vec4<T>& a, const T& s)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_vec4<T>>
operator*(const T& s, const Basic_vec4<T>& a)
{
  return {{s * a[0], s * a[1], s * a[2], s * a[3]}};
}

// ------------------------------------------------------------- division

template <typename T>
KOKKOS_FORCEINLINE_FUNCTION Basic_vec4<T> operator/(const Basic_vec4<T>& a,
                                                    double s)
{
  return {{a[0] / s, a[1] / s, a[2] / s, a[3] / s}};
}

// Per-lane (per-event) real scalar
template <typename T>
KOKKOS_FORCEINLINE_FUNCTION If_simd<T, Basic_vec4<T>>
operator/(const Basic_vec4<T>& a, const T& s)
{
  return {{a[0] / s, a[1] / s, a[2] / s, a[3] / s}};
}

// ---------------------------------------------------------- complex 4-vector

template <typename S> struct Basic_cvec4 {
  Basic_complex<S> c[4];

  KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S>& operator[](int i)
  {
    return c[i];
  }
  KOKKOS_FORCEINLINE_FUNCTION const Basic_complex<S>& operator[](int i) const
  {
    return c[i];
  }

  KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> abs2() const
  {
    return (*this) * (*this);
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> p_plus() const
  {
    return c[0] + c[3];
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> p_minus() const
  {
    return c[0] - c[3];
  }

  // In place arithmetic operators forward to the standard binary operators.
  //
  // Deliberately no double overloads: CVec4::operator*=(C) and
  // CVec4::operator/=(C) convert a double argument to C and do a full complex
  // multiply or divide, which differs from a component-wise scaling for
  // signed zeros and inf/NaN components.
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator+=(const Basic_cvec4& y)
  {
    return *this = *this + y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator-=(const Basic_cvec4& y)
  {
    return *this = *this - y;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator*=(const C& s)
  {
    return *this = *this * s;
  }
  template <typename U, typename = If_same<U, S>>
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator*=(const Basic_complex<U>& s)
  {
    return *this = *this * s;
  }
  // Per-lane (per-event) real scalar; vanishes for S = double.
  template <typename U, typename = If_same<U, S>>
  KOKKOS_FORCEINLINE_FUNCTION If_simd<U, Basic_cvec4&> operator*=(const U& s)
  {
    return *this = *this * s;
  }
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator/=(const C& s)
  {
    return *this = *this / s;
  }
  template <typename U, typename = If_same<U, S>>
  KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4& operator/=(const Basic_complex<U>& s)
  {
    return *this = *this / s;
  }
  // Per-lane (per-event) real scalar; vanishes for S = double.
  template <typename U, typename = If_same<U, S>>
  KOKKOS_FORCEINLINE_FUNCTION If_simd<U, Basic_cvec4&> operator/=(const U& s)
  {
    return *this = *this / s;
  }
};

// ----------------------------------------------------------------- unary +/-

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator+(const Basic_cvec4<S>& a)
{
  return a;
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator-(const Basic_cvec4<S>& a)
{
  return {{-a[0], -a[1], -a[2], -a[3]}};
}

// ---------------------------------------------------- addition, subtraction

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator+(const Basic_cvec4<S>& a,
                                                     const Basic_cvec4<S>& b)
{
  return {{a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator-(const Basic_cvec4<S>& a,
                                                     const Basic_cvec4<S>& b)
{
  return {{a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]}};
}

// ------------------------------------------------------- multiplication

// Complex-complex Minkowski dot product (no conjugation), as CVec4's
// operator*(CVec4, CVec4), using metric (+,-,-,-).
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> operator*(const Basic_cvec4<S>& a,
                                                       const Basic_cvec4<S>& b)
{
  Basic_complex<S> sum {a[0] * b[0]};
  for (int i {1}; i < 4; ++i) {
    sum.re = fmadd(-a[i].re, b[i].re, fmadd(a[i].im, b[i].im, sum.re));
    sum.im = fmadd(-a[i].re, b[i].im, fmadd(-a[i].im, b[i].re, sum.im));
  }
  return sum;
}

// Complex-real Minkowski dot product, as CVec4's operator*(CVec4, Vec4) and
// operator*(Vec4, CVec4), using metric (+,-,-,-).
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> operator*(const Basic_cvec4<S>& a,
                                                       const Basic_vec4<S>& b)
{
  Basic_complex<S> sum {a[0].re * b[0], a[0].im * b[0]};
  for (int i {1}; i < 4; ++i) {
    sum.re = fmadd(-a[i].re, b[i], sum.re);
    sum.im = fmadd(-a[i].im, b[i], sum.im);
  }
  return sum;
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_complex<S> operator*(const Basic_vec4<S>& a,
                                                       const Basic_cvec4<S>& b)
{
  return b * a;
}

// Scale a real 4-vector by a complex scalar, as operator*(Vec4, C) and
// operator*(C, Vec4) in cvec4.h.
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const Basic_vec4<S>& vec,
                                                     const Basic_complex<S>& s)
{
  return {{s * vec[0], s * vec[1], s * vec[2], s * vec[3]}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const Basic_complex<S>& s,
                                                     const Basic_vec4<S>& vec)
{
  return {{s * vec[0], s * vec[1], s * vec[2], s * vec[3]}};
}

// Complex vector multiplied by a complex scalar, as CVec4's
// operator*(CVec4, C) and operator*(C, CVec4).
// No double overloads: CVec4 converts a double argument to C and does a full
// complex multiply, which differs from a component-wise scaling for signed
// zeros and inf/NaN components.
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const Basic_cvec4<S>& a,
                                                     const Basic_complex<S>& s)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const Basic_complex<S>& s,
                                                     const Basic_cvec4<S>& a)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const Basic_cvec4<S>& a,
                                                     const C& s)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator*(const C& s,
                                                     const Basic_cvec4<S>& a)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION If_simd<S, Basic_cvec4<S>>
operator*(const Basic_cvec4<S>& a, const S& s)
{
  return {{a[0] * s, a[1] * s, a[2] * s, a[3] * s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION If_simd<S, Basic_cvec4<S>>
operator*(const S& s, const Basic_cvec4<S>& a)
{
  return {{s * a[0], s * a[1], s * a[2], s * a[3]}};
}

// ------------------------------------------------------------- division

// Component-wise complex division, as CVec4's operator/(CVec4, C). As for
// the products, there is no double overload.
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator/(const Basic_cvec4<S>& a,
                                                     const Basic_complex<S>& s)
{
  return {{a[0] / s, a[1] / s, a[2] / s, a[3] / s}};
}

template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> operator/(const Basic_cvec4<S>& a,
                                                     const C& s)
{
  return {{a[0] / s, a[1] / s, a[2] / s, a[3] / s}};
}

// Per-lane (per-event) real scalar, component-wise as Basic_complex's
// operator/(Basic_complex, T).
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION If_simd<S, Basic_cvec4<S>>
operator/(const Basic_cvec4<S>& a, const S& s)
{
  return {{a[0] / s, a[1] / s, a[2] / s, a[3] / s}};
}

// ------------------------------------------------------------- conversion

// Promote a real 4-vector to a complex one with zero imaginary parts, as
// CVec4's constructor from Vec4.
template <typename S>
KOKKOS_FORCEINLINE_FUNCTION Basic_cvec4<S> to_complex(const Basic_vec4<S>& v)
{
  const S zero {0.0};
  return {{Basic_complex<S> {v[0], zero}, Basic_complex<S> {v[1], zero},
           Basic_complex<S> {v[2], zero}, Basic_complex<S> {v[3], zero}}};
}

} // namespace Pepper_simd

#endif
