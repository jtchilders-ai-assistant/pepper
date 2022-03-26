#include "cvec4.h"
#include "weyl.h"

CVec4::CVec4(const Weyl& a, const Weyl& b)
{
  (*this)[0] = a[0] * b[0] + a[1] * b[1];
  (*this)[1] = a[0] * b[1] + a[1] * b[0];
  (*this)[2] = 1i * (a[0] * b[1] - a[1] * b[0]);
  (*this)[3] = a[0] * b[0] - a[1] * b[1];
}
