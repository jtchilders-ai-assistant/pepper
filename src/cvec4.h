/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CVEC4_H
#define PEPPER_CVEC4_H

#include "pepper/config.h"
#include "pepper/vec4.h"

#include "math.h"
#include "vec4.h"
#include "weyl.h"
#include <array>
#include <cmath>
#include <ostream>

struct CVec4 : std::array<C, 4> {

  // Make base class constructors available
  using std::array<C, 4>::array;

  explicit operator Pepper::CVec4() const
  {
    return {(*this)[0], (*this)[1], (*this)[2], (*this)[3]};
  }

  inline CVec4(const Vec4& v)
      : std::array<C, 4> {v[0], v[1], v[2], v[3]} {};

  inline CVec4(const Pepper::Vec4& v)
      : std::array<C, 4> {v[0], v[1], v[2], v[3]} {};

  inline CVec4(const Pepper::CVec4& v)
      : std::array<C, 4> {v[0], v[1], v[2], v[3]} {};

  inline CVec4(const C& i0, const C& i1, const C& i2, const C& i3)
      : std::array<C, 4> {i0, i1, i2, i3}
  {
  }

  // Construct a complex (contravariant Lorentz) 4-vector from two Weyl spinors,
  // using the construction in
  // https://de.m.wikipedia.org/wiki/Spinor-Helizitäts-Formalismus .  This
  // corresponds to SHERPA::Polarization_Vector::VT.
  inline CVec4(const Weyl& a, const Weyl& b)
  {
    (*this)[0] = a[0] * b[0] + a[1] * b[1];
    (*this)[1] = a[0] * b[1] + a[1] * b[0];
    (*this)[2] = C(0,1) * (a[0] * b[1] - a[1] * b[0]);
    (*this)[3] = a[0] * b[0] - a[1] * b[1];
  }

  inline C abs() const { return Complex::sqrt(abs2()); };
  inline C abs2() const { return (*this) * (*this); };
  inline C p_plus() const { return (*this)[0] + (*this)[3]; }
  inline C p_minus() const { return (*this)[0] - (*this)[3]; }
  inline CVec4& operator+=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] += rhs[i];
    return *this;
  }
  inline CVec4& operator-=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] -= rhs[i];
    return *this;
  }
  inline CVec4& operator*=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] *= rhs;
    return *this;
  }
  inline CVec4& operator/=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] /= rhs;
    return *this;
  }
  inline void conjugate()
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] = Complex::conj((*this)[i]);
  }
  inline friend CVec4 operator*(CVec4 lhs, C rhs) { return lhs *= rhs; }
  inline friend CVec4 operator*(C lhs, CVec4 rhs) { return rhs *= lhs; }
  inline friend CVec4 operator/(CVec4 lhs, C rhs) { return lhs /= rhs; }
  inline friend CVec4 operator+(CVec4 lhs, const CVec4& rhs)
  {
    return lhs += rhs;
  }
  inline friend CVec4 operator-(CVec4 lhs, const CVec4& rhs)
  {
    return lhs -= rhs;
  }
  inline friend C operator*(const CVec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  inline friend C operator*(const CVec4& lhs, const Vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  inline friend C operator*(const Vec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };

  friend std::ostream& operator<<(std::ostream& o, const CVec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }

  inline void print() const{
    printf("( {%10.3g,%10.3g}, {%10.3g,%10.3g}, {%10.3g,%10.3g}, {%10.3g,%10.3g} )",
      (*this)[0].real(),(*this)[0].imag(),
      (*this)[1].real(),(*this)[1].imag(),
      (*this)[2].real(),(*this)[2].imag(),
      (*this)[3].real(),(*this)[3].imag()
    );
  }
  
};

inline CVec4 operator*(const Vec4& vec, const C& scalar)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

inline CVec4 operator*(const C& scalar, const Vec4& vec)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

#endif
