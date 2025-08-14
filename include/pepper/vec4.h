/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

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
