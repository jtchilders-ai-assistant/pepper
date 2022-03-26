#ifndef WEYL_H
#define WEYL_H

#include "helicity.h"
#include "vec4.h"

struct Weyl : std::array<C, 2> {
  Weyl(Helicity h, const Vec4& p);
  Helicity representation;
  friend C operator*(const Weyl& a, const Weyl& b)
  {
    assert(a.representation == b.representation);
    return a[0] * b[1] - a[1] * b[0];
  }
};

#endif
