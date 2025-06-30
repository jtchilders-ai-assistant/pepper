// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PUBLIC_VEC4_H
#define PEPPER_PUBLIC_VEC4_H

#include <array>
#include <complex>
#include <ostream>

namespace Pepper {

struct Vec4 : std::array<double, 4> {
  Vec4() : array {} {} // LCOV_EXCL_LINE
  Vec4(double e, double px, double py, double pz)
      : std::array<double, 4> {e, px, py, pz}
  {
  }
  friend std::ostream& operator<<(std::ostream& o, const Vec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }
  Vec4 operator-() const
  {
    return {-(*this)[0], -(*this)[1], -(*this)[2], -(*this)[3]};
  }
};

struct CVec4 : std::array<std::complex<double>, 4> {
  friend std::ostream& operator<<(std::ostream& o, const CVec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }
  CVec4 operator-() const
  {
    return {-(*this)[0], -(*this)[1], -(*this)[2], -(*this)[3]};
  }
};

}

#endif
