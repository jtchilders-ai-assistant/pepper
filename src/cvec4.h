#ifndef CVEC4_H
#define CVEC4_H

#include "math.h"
#include <array>
#include <cmath>

struct Weyl;

struct CVec4 : std::array<C, 4> {

  // Make base class constructors available
  using std::array<C, 4>::array;

  // Construct a complex (contravariant Lorentz) 4-vector from two Weyl spinors,
  // using the construction in
  // https://de.m.wikipedia.org/wiki/Spinor-Helizitäts-Formalismus .  This
  // corresponds to SHERPA::Polarization_Vector::VT.
  CVec4(const Weyl&, const Weyl&);

  C abs() const { return std::sqrt(abs2()); };
  C abs2() const { return (*this) * (*this); };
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
  friend CVec4 operator*(CVec4 lhs, C rhs) { return lhs *= rhs; }
  friend CVec4 operator*(C lhs, CVec4 rhs) { return rhs *= lhs; }
  friend CVec4 operator/(CVec4 lhs, C rhs) { return lhs /= rhs; }
  friend CVec4 operator-(CVec4 lhs, const CVec4& rhs) { return lhs -= rhs; }
  friend C operator*(const CVec4& lhs, const CVec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
};

#endif
