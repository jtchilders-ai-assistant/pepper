#ifndef VEC3_H
#define VEC3_H

#include <array>
#include <cmath>

struct Vec3 : std::array<double, 3> {
  double abs() const { return std::sqrt(abs2()); };
  double abs2() const { return (*this) * (*this); };
  Vec3& operator/=(double rhs)
  {
    (*this)[0] /= rhs;
    (*this)[1] /= rhs;
    (*this)[2] /= rhs;
    return *this;
  };
  friend Vec3 operator/(Vec3 lhs, double rhs) { return lhs /= rhs; }
  friend double operator*(const Vec3& lhs, const Vec3& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  };
};

#endif
