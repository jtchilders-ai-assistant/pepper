#ifndef PEPPER_VEC3_H
#define PEPPER_VEC3_H

#include "Kokkos_Core.hpp"
#include "cuda_utilities.h"
#include <array>
#include <cmath>

struct Vec3 : std::array<double, 3> {
  KOKKOS_INLINE_FUNCTION
  double abs() const { return sqrt(Vec3::abs2()); };
  KOKKOS_INLINE_FUNCTION 
  double abs2() const { return (*this) * (*this); };
  KOKKOS_INLINE_FUNCTION 
  Vec3& operator/=(double rhs)
  {
    (*this)[0] /= rhs;
    (*this)[1] /= rhs;
    (*this)[2] /= rhs;
    return *this;
  };
  KOKKOS_INLINE_FUNCTION 
  friend Vec3 operator/(Vec3 lhs, double rhs) { return lhs /= rhs; }
  KOKKOS_INLINE_FUNCTION 
  friend double operator*(const Vec3& lhs, const Vec3& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  };
};

#endif
