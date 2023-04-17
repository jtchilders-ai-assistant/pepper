#include "cvec4.h"
#include "weyl.h"

KOKKOS_FUNCTION Scl_cvec4::Scl_cvec4(const Weyl& a, const Weyl& b)
{
  (*this)[0] = a[0] * b[0] + a[1] * b[1];
  (*this)[1] = a[0] * b[1] + a[1] * b[0];
  (*this)[2] = Complex::complex<double>(0,1) * (a[0] * b[1] - a[1] * b[0]);
  (*this)[3] = a[0] * b[0] - a[1] * b[1];
}

KOKKOS_FUNCTION Scl_cvec4 operator*(const Scl_vec4& vec, const C& scalar)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

KOKKOS_FUNCTION Scl_cvec4 operator*(const C& scalar, const Scl_vec4& vec)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};
