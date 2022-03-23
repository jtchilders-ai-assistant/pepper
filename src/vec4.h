#ifndef VEC4_H
#define VEC4_H

#include "vec3.h"
#include <array>
#include <cmath>

struct Vec4 : std::array<double, 4> {
  Vec3 vec3() { return {(*this)[1], (*this)[2], (*this)[3]}; }
  double abs() { return std::sqrt(abs2()); };
  double abs2() { return (*this) * (*this); };
  friend double operator*(const Vec4& lhs, const Vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
};

#endif
