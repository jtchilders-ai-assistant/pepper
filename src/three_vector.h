#ifndef THREE_VECTOR_H
#define THREE_VECTOR_H

#include <array>
#include <cmath>

struct Vec3 : std::array<double, 3> {
  double abs() { return std::sqrt(abs2()); };
  double abs2() { return (*this) * (*this); };
  Vec3& operator/=(double rhs)
  {
    (*this)[0] /= rhs;
    (*this)[1] /= rhs;
    (*this)[2] /= rhs;
    return *this;
  };
  friend Vec3 operator/(Vec3 lhs, double rhs)
  {
    return lhs /= rhs;
  }
  friend double operator*(const Vec3& lhs, const Vec3& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  };
};

#endif
