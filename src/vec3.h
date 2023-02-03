#ifndef PEPPER_VEC3_H
#define PEPPER_VEC3_H

#include "cuda_utilities.h"
#include <array>
#include <cmath>

struct Vec3 : std::array<double, 3> {
  CUDA_CALLABLE 
  double abs() const { return std::sqrt(abs2()); };
  CUDA_CALLABLE 
  double abs2() const { return (*this) * (*this); };
  CUDA_CALLABLE 
  Vec3& operator/=(double rhs)
  {
    (*this)[0] /= rhs;
    (*this)[1] /= rhs;
    (*this)[2] /= rhs;
    return *this;
  };
  CUDA_CALLABLE 
  friend Vec3 operator/(Vec3 lhs, double rhs) { return lhs /= rhs; }
  CUDA_CALLABLE 
  friend double operator*(const Vec3& lhs, const Vec3& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  };
};

#endif
