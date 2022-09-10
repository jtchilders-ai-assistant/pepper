#include "cvec4.h"
#include "weyl.h"

CUDA_CALLABLE CVec4::CVec4(const Weyl& a, const Weyl& b)
{
  (*this)[0] = a[0] * b[0] + a[1] * b[1];
  (*this)[1] = a[0] * b[1] + a[1] * b[0];
  (*this)[2] = 1i * (a[0] * b[1] - a[1] * b[0]);
  (*this)[3] = a[0] * b[0] - a[1] * b[1];
}

CVec4 operator*(const Vec4& vec, const C& scalar)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};

CVec4 operator*(const C& scalar, const Vec4& vec)
{
  return {scalar * vec[0], scalar * vec[1], scalar * vec[2], scalar * vec[3]};
};
