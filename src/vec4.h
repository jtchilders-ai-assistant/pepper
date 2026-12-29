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

#ifndef PEPPER_VEC4_H
#define PEPPER_VEC4_H

#include "pepper/config.h"
#include "pepper/vec4.h"

#include "vec3.h"
#include <array>
#include <cmath>
#include <ostream>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#ifndef KOKKOS_FUNCTION
#define KOKKOS_FUNCTION inline
#endif

struct Vec4 : std::array<double, 4> {
  KOKKOS_INLINE_FUNCTION 
  Vec3 vec3() const { return {(*this)[1], (*this)[2], (*this)[3]}; }

  explicit operator Pepper::Vec4() const
  {
    return {(*this)[0], (*this)[1], (*this)[2], (*this)[3]};
  }

  KOKKOS_INLINE_FUNCTION Vec4(const Pepper::Vec4& v)
      : std::array<double, 4> {v[0], v[1], v[2], v[3]} {};
  KOKKOS_INLINE_FUNCTION Vec4() : std::array<double, 4> {} {};
  KOKKOS_INLINE_FUNCTION Vec4(double e, double px, double py, double pz) {
    (*this)[0] = e;(*this)[1]=px;(*this)[2]=py;(*this)[3]=pz;
  };
  // NOTE: The following signed_abs member function is not physical, but can be
  // used to print the invariant mass of four vectors. Negative values then
  // mean that the invariant mass squared is negative (which is usually due to
  // numerics).
  KOKKOS_FUNCTION
  double signed_abs() const
  {
    const double _abs2 {abs2()};
    return (_abs2 < 0.0 ? -1.0 : 1.0) * std::sqrt(std::abs(_abs2));
  };
  KOKKOS_INLINE_FUNCTION 
  double abs() const { return std::sqrt(abs2()); };
  KOKKOS_INLINE_FUNCTION 
  double abs2() const { return (*this) * (*this); };
  KOKKOS_INLINE_FUNCTION 
  double p_plus() const { return (*this)[0] + (*this)[3]; }
  KOKKOS_INLINE_FUNCTION 
  double p_minus() const { return (*this)[0] - (*this)[3]; }
  KOKKOS_INLINE_FUNCTION 
  double p_perp() const { return std::sqrt(p_perp2()); };
  KOKKOS_INLINE_FUNCTION 
  double p_perp2() const {
    return (*this)[1] * (*this)[1] + (*this)[2] * (*this)[2];
  }
  KOKKOS_INLINE_FUNCTION 
  double m_perp() const { return std::sqrt(m_perp2()); };
  KOKKOS_INLINE_FUNCTION 
  double m_perp2() const {
    return p_plus() * p_minus();
  }
  KOKKOS_INLINE_FUNCTION
  double y() const {
    return 0.5*std::log(p_plus()/p_minus());
  }
  KOKKOS_INLINE_FUNCTION
  double cosPhi() const {
    if(p_perp()==0) return 0.;
    return std::max(std::min((*this)[1]/p_perp(),1.0),-1.0);
  }
  KOKKOS_INLINE_FUNCTION
  double phi() const {
    if((*this)[2]>0.) return std::acos(cosPhi());
    else return -std::acos(cosPhi());
  }
  KOKKOS_INLINE_FUNCTION
  double vec3_abs() const {
    return std::sqrt(vec3_abs2());
  }
  KOKKOS_INLINE_FUNCTION
  double vec3_abs2() const {
    return (*this)[1]*(*this)[1]+(*this)[2]*(*this)[2]+(*this)[3]*(*this)[3];
  }

  KOKKOS_INLINE_FUNCTION
  Vec4 operator-() const
  {
    return {-(*this)[0], -(*this)[1], -(*this)[2], -(*this)[3]};
  }
  KOKKOS_INLINE_FUNCTION 
  Vec4& operator+=(const Vec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] += rhs[i];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION 
  Vec4& operator-=(const Vec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] -= rhs[i];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION 
  Vec4& operator*=(double rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] *= rhs;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION 
  friend Vec4 operator*(Vec4 lhs, double rhs) { return lhs *= rhs; }
  KOKKOS_INLINE_FUNCTION 
  friend Vec4 operator*(double lhs, Vec4 rhs) { return rhs *= lhs; }
  KOKKOS_INLINE_FUNCTION 
  friend Vec4 operator+(Vec4 lhs, const Vec4& rhs) { return lhs += rhs; }
  KOKKOS_INLINE_FUNCTION 
  friend Vec4 operator-(Vec4 lhs, const Vec4& rhs) { return lhs -= rhs; }
  KOKKOS_INLINE_FUNCTION 
  friend double operator*(const Vec4& lhs, const Vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };

  friend std::ostream& operator<<(std::ostream& o, const Vec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }

};

#endif
