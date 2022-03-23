#ifndef FOUR_VECTOR_H
#define FOUR_VECTOR_H

#include <array>
#include <cmath>

struct Three_vector : std::array<double, 3> {
  double abs() { return std::sqrt(abs2()); };
  double abs2() { return (*this) * (*this); };
  Three_vector& operator/=(double rhs)
  {
    (*this)[0] /= rhs;
    (*this)[1] /= rhs;
    (*this)[2] /= rhs;
    return *this;
  };
  friend Three_vector operator/(Three_vector lhs, double rhs)
  {
    return lhs /= rhs;
  }
  friend double operator*(const Three_vector& lhs, const Three_vector& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  };
};

struct Four_vector : std::array<double, 4> {
  Three_vector three_vector() { return {(*this)[1], (*this)[2], (*this)[3]}; }
  double abs() { return std::sqrt(abs2()); };
  double abs2() { return (*this) * (*this); };
  friend double operator*(const Four_vector& lhs, const Four_vector& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };
};

#endif
