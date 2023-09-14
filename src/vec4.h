#ifndef PEPPER_VEC4_H
#define PEPPER_VEC4_H

#include "config.h"

#if VCL_ENABLED

#include "vcl_vec4.h"
using Vec4 = Vcl_vec4;

#else

struct Scl_vec4;
using Vec4 = Scl_vec4;

#endif

#include "cuda_utilities.h"
#include "vec3.h"
#include <array>
#include <cmath>
#include <ostream>

struct Scl_vec4 : std::array<double, 4> {
  CUDA_CALLABLE
  Vec3 vec3() const { return {(*this)[1], (*this)[2], (*this)[3]}; }
  // NOTE: The following signed_abs member function is not physical, but can be
  // used to print the invariant mass of four vectors. Negative values then
  // mean that the invariant mass squared is negative (which is usually due to
  // numerics).
  CUDA_CALLABLE
  double signed_abs() const
  {
    const double _abs2 {abs2()};
    return (_abs2 < 0.0 ? -1.0 : 1.0) * std::sqrt(std::abs(_abs2));
  };
  CUDA_CALLABLE
  double abs() const { return std::sqrt(abs2()); };
  CUDA_CALLABLE
  double abs2() const { return (*this) * (*this); };
  CUDA_CALLABLE
  double p_plus() const { return (*this)[0] + (*this)[3]; }
  CUDA_CALLABLE
  double p_minus() const { return (*this)[0] - (*this)[3]; }
  CUDA_CALLABLE
  double p_perp() const { return std::sqrt(p_perp2()); };
  CUDA_CALLABLE
  double p_perp2() const {
    return (*this)[1] * (*this)[1] + (*this)[2] * (*this)[2];
  }
  CUDA_CALLABLE
  double m_perp() const { return std::sqrt(m_perp2()); };
  CUDA_CALLABLE
  double m_perp2() const {
    return p_plus() * p_minus();
  }
  CUDA_CALLABLE
  double y() const {
    return 0.5*log(p_plus()/p_minus());
  }
  CUDA_CALLABLE
  double vec3_abs() const {
    return sqrt(vec3_abs2());
  }
  CUDA_CALLABLE
  double vec3_abs2() const {
    return (*this)[1]*(*this)[1]+(*this)[2]*(*this)[2]+(*this)[3]*(*this)[3];
  }
  CUDA_CALLABLE
  double SmallOMCT(const Scl_vec4& v) const {
    double mag(sqrt(this->P2()*v.P2()));
    double pq(this->P2());
    double ct(std::min(std::max(pq/mag,-1.),1.));
    if (ct<0.) return 1.-ct;
    double st(this->vec3().Cross(v.vec3()).P()/mag);
    double st2(st/(2.*sqrt((ct+1)/2.)));
    return 2.*st2*st2;
  }

  CUDA_CALLABLE
  double SmallMLDP(const Scl_vec4& v) const {
    return (*this)[0]*v[0]*SmallOMCT(v);
  }

  CUDA_CALLABLE
  Scl_vec4 operator-()
  {
    return {-(*this)[0], -(*this)[1], -(*this)[2], -(*this)[3]};
  }
  CUDA_CALLABLE
  Scl_vec4& operator+=(const Scl_vec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] += rhs[i];
    return *this;
  }
  CUDA_CALLABLE
  Scl_vec4& operator-=(const Scl_vec4& rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] -= rhs[i];
    return *this;
  }
  CUDA_CALLABLE
  Scl_vec4& operator*=(double rhs)
  {
    for (int i {0}; i < 4; ++i)
      (*this)[i] *= rhs;
    return *this;
  }
  CUDA_CALLABLE
  friend Scl_vec4 operator*(Scl_vec4 lhs, double rhs) { return lhs *= rhs; }
  CUDA_CALLABLE
  friend Scl_vec4 operator*(double lhs, Scl_vec4 rhs) { return rhs *= lhs; }
  CUDA_CALLABLE
  friend Scl_vec4 operator+(Scl_vec4 lhs, const Scl_vec4& rhs) { return lhs += rhs; }
  CUDA_CALLABLE
  friend Scl_vec4 operator-(Scl_vec4 lhs, const Scl_vec4& rhs) { return lhs -= rhs; }
  CUDA_CALLABLE
  friend double operator*(const Scl_vec4& lhs, const Scl_vec4& rhs)
  {
    return lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] -
           lhs[3] * rhs[3];
  };

  friend std::ostream& operator<<(std::ostream& o, const Scl_vec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }

};

#endif
