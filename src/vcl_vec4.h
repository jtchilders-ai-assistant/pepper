#ifndef VCL_VEC4_H
#define VCL_VEC4_H

#define VCL_NAMESPACE Vcl
#include "VCL/vectorclass.h"

#include "math.h"

static const Vcl::Vec4d mu {1.0, -1.0, -1.0, -1.0};

class Vcl_cvec4;

class Vcl_vec4 {

public:
  Vcl_vec4(double e, double px, double py, double pz) : data {e, px, py, pz} {};

  double operator[](int i) const
  {
    return data[i];
  }

  Vcl_vec4& operator+=(const Vcl_vec4& rhs)
  {
    data += rhs.data;
    return *this;
  }

  Vcl_vec4& operator-=(const Vcl_vec4& rhs)
  {
    data -= rhs.data;
    return *this;
  }

  Vcl_vec4& operator*=(double rhs)
  {
    data *= rhs;
    return *this;
  }

  friend Vcl_vec4 operator+(Vcl_vec4 lhs, const Vcl_vec4& rhs)
  {
    return lhs += rhs;
  }

  friend Vcl_vec4 operator-(Vcl_vec4 lhs, const Vcl_vec4& rhs)
  {
    return lhs -= rhs;
  }

  friend Vcl_vec4 operator*(Vcl_vec4 lhs, double rhs)
  {
    return lhs *= rhs;
  }

  friend Vcl_vec4 operator*(double lhs, Vcl_vec4 rhs)
  {
    return rhs *= lhs;
  }

  friend double operator*(const Vcl_vec4& lhs, const Vcl_vec4& rhs)
  {
    return horizontal_add(mu*lhs.data*rhs.data);
  }

  friend C operator*(const Vcl_cvec4& lhs, const Vcl_vec4& rhs);

  friend std::ostream& operator<<(std::ostream& o, const Vcl_vec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }
  
  friend Vcl_cvec4;

private:
  Vcl::Vec4d data;
};

class Vcl_cvec4 {

public:
  Vcl_cvec4(const C& c1, const C& c2, const C& c3, const C& c4)
      : data {c1.real(), c2.real(), c3.real(), c4.real(),
              c1.imag(), c2.imag(), c3.imag(), c4.imag()} {}

  Vcl_cvec4(const Vcl_vec4& reals, const Vcl_vec4& imags)
      : data {reals.data, imags.data} {}

  C operator[](int i) const
  {
    return {data[i], data[i + 4]};
  }

  Vcl_cvec4& operator+=(const Vcl_cvec4& rhs)
  {
    data += rhs.data;
    return *this;
  }

  Vcl_cvec4& operator-=(const Vcl_cvec4& rhs)
  {
    data -= rhs.data;
    return *this;
  }

  friend Vcl_cvec4 operator+(Vcl_cvec4 lhs, const Vcl_cvec4& rhs)
  {
    return lhs += rhs;
  }

  friend Vcl_cvec4 operator-(Vcl_cvec4 lhs, const Vcl_cvec4& rhs)
  {
    return lhs -= rhs;
  }

  friend C operator*(const Vcl_cvec4& lhs, const Vcl_vec4& rhs);

  friend C operator*(const Vcl_cvec4& lhs, const Vcl_cvec4& rhs)
  {
    return {horizontal_add(mu * (lhs.data.get_low() * rhs.data.get_low() -
                                 lhs.data.get_high() * rhs.data.get_high())),
            horizontal_add(mu * (lhs.data.get_low() * rhs.data.get_high() +
                                 lhs.data.get_high() * rhs.data.get_low()))};
  }

  Vcl_cvec4& operator*=(const C& rhs)
  {
    Vcl::Vec4d reals {data.get_low() * rhs.real() - data.get_high() * rhs.imag()};
    Vcl::Vec4d imags {data.get_low() * rhs.imag() + data.get_high() * rhs.real()};
    data =  Vcl::Vec8d{reals, imags};
    return *this;
  }

  friend Vcl_cvec4 operator*(Vcl_cvec4 lhs, const C& rhs)
  {
    return lhs *= rhs;
  }

  friend Vcl_cvec4 operator*(const C& lhs, Vcl_cvec4 rhs)
  {
    return rhs *= lhs;
  }

  friend std::ostream& operator<<(std::ostream& o, const Vcl_cvec4& v)
  {
    return o << "(" << v[0] << ", " << v[1] << ", " << v[2] << ", " << v[3] << ")";
  }
  
private:
  Vcl::Vec8d data;
};

inline C operator*(const Vcl_cvec4& lhs, const Vcl_vec4& rhs)
{
  return {
    horizontal_add(mu * lhs.data.get_low() * rhs.data),
    horizontal_add(mu * lhs.data.get_high() * rhs.data)
  };
}

inline Vcl_cvec4 operator*(const C& lhs, const Vcl_vec4& rhs)
{
  return {lhs.real() * rhs, lhs.imag() * rhs};
}

#endif
