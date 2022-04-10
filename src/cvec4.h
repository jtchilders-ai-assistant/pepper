#ifndef CVEC4_H
#define CVEC4_H

#include "math.h"
#include "vec4.h"
#include <array>
#include <cmath>

struct Weyl;

struct CVec4 : std::array<C, 4> {

  // Make base class constructors available
  using std::array<C, 4>::array;

  CVec4(const C& i0, const C& i1, const C& i2, const C& i3)
      : std::array<C, 4> {i0, i1, i2, i3}
  {
  }

  // Construct a complex (contravariant Lorentz) 4-vector from two Weyl spinors,
  // using the construction in
  // https://de.m.wikipedia.org/wiki/Spinor-Helizitäts-Formalismus .  This
  // corresponds to SHERPA::Polarization_Vector::VT.
  CVec4(const Weyl&, const Weyl&);

  C abs() const { return std::sqrt(abs2()); };
  C abs2() const { return (*this) * (*this); };
  C p_plus() const { return (*this)[0] + (*this)[3]; }
  C p_minus() const { return (*this)[0] - (*this)[3]; }
  CVec4& operator+=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] += rhs[i];
    return *this;
  }
  CVec4& operator-=(const CVec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] -= rhs[i];
    return *this;
  }
  CVec4& operator*=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] *= rhs;
    return *this;
  }
  CVec4& operator/=(C rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] /= rhs;
    return *this;
  }
  void conjugate() {
    for (int i {0}; i < 4; ++i)
      (*this)[i] = std::conj((*this)[i]);
  }
  friend CVec4 operator*(CVec4 lhs, C rhs) { return lhs *= rhs; }
  friend CVec4 operator*(C lhs, CVec4 rhs) { return rhs *= lhs; }
  friend CVec4 operator/(CVec4 lhs, C rhs) { return lhs /= rhs; }
  friend CVec4 operator-(CVec4 lhs, const CVec4& rhs) { return lhs -= rhs; }
  friend C operator*(const CVec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  friend C operator*(const CVec4& lhs, const Vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
  friend C operator*(const Vec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
};

CVec4 operator*(const Vec4&, const C&);
CVec4 operator*(const C&, const Vec4&);

// Scalar product with a trivial metric, e.g. for the product of two spinors.
// For the Lorentz product, use the `*'-operator.
inline C sp(const CVec4& a, const CVec4& b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

#endif
