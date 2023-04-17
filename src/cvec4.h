#ifndef PEPPER_CVEC4_H
#define PEPPER_CVEC4_H

#include "cuda_utilities.h"
#include "math.h"
#include "vec4.h"
#include "weyl.h"
#include <array>
#include <cmath>


struct CVec4 : std::array<C, 4> {

  // Make base class constructors available
  using std::array<C, 4>::array;

  KOKKOS_INLINE_FUNCTION CVec4(const C& i0, const C& i1, const C& i2, const C& i3)
      : std::array<C, 4> {i0, i1, i2, i3}
  {
  }

  // Construct a complex (contravariant Lorentz) 4-vector from two Weyl spinors,
  // using the construction in
  // https://de.m.wikipedia.org/wiki/Spinor-Helizitäts-Formalismus .  This
  // corresponds to SHERPA::Polarization_Vector::VT.
  KOKKOS_INLINE_FUNCTION CVec4(const Weyl& a, const Weyl& b)
  {
    (*this)[0] = a[0] * b[0] + a[1] * b[1];
    (*this)[1] = a[0] * b[1] + a[1] * b[0];
    (*this)[2] = Complex::complex<double>(0,1) * (a[0] * b[1] - a[1] * b[0]);
    (*this)[3] = a[0] * b[0] - a[1] * b[1];
  }

  KOKKOS_INLINE_FUNCTION C abs() const { return Complex::sqrt(abs2()); };
  KOKKOS_INLINE_FUNCTION C abs2() const { return (*this) * (*this); };
  KOKKOS_INLINE_FUNCTION C p_plus() const { return (*this)[0] + (*this)[3]; }
  KOKKOS_INLINE_FUNCTION C p_minus() const { return (*this)[0] - (*this)[3]; }
  KOKKOS_INLINE_FUNCTION CVec4& operator+=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] += rhs[i];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION CVec4& operator-=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] -= rhs[i];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION CVec4& operator*=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] *= rhs;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION CVec4& operator/=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] /= rhs;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION void conjugate()
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] = Complex::conj((*this)[i]);
  }
  KOKKOS_INLINE_FUNCTION friend CVec4 operator*(CVec4 lhs, C rhs) { return lhs *= rhs; }
  KOKKOS_INLINE_FUNCTION friend CVec4 operator*(C lhs, CVec4 rhs) { return rhs *= lhs; }
  KOKKOS_INLINE_FUNCTION friend CVec4 operator/(CVec4 lhs, C rhs) { return lhs /= rhs; }
  KOKKOS_INLINE_FUNCTION friend CVec4 operator+(CVec4 lhs, const CVec4& rhs)
  {
    return lhs += rhs;
  }
  KOKKOS_INLINE_FUNCTION friend CVec4 operator-(CVec4 lhs, const CVec4& rhs)
  {
    return lhs -= rhs;
  }
  KOKKOS_INLINE_FUNCTION friend C operator*(const CVec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  KOKKOS_INLINE_FUNCTION friend C operator*(const CVec4& lhs, const Vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  KOKKOS_INLINE_FUNCTION friend C operator*(const Vec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
};

KOKKOS_INLINE_FUNCTION CVec4 operator*(const Vec4& vec, const C& scalar)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

KOKKOS_INLINE_FUNCTION CVec4 operator*(const C& scalar, const Vec4& vec)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

#endif
