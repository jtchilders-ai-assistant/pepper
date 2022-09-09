#ifndef WEYL_H
#define WEYL_H

#include "helicity.h"
#include "vec4.h"
#include <cassert>

struct Weyl : std::array<C, 2> {
  Weyl() {};
  Weyl(Helicity h, const Vec4& p);
  Helicity representation {Helicity::unset};
  friend C operator*(const Weyl& a, const Weyl& b)
  {
    assert(a.representation == b.representation);
    return a[0] * b[1] - a[1] * b[0];
  }
  void conjugate() {
    for (int i {0}; i < 2; ++i)
      (*this)[i] = Complex::conj((*this)[i]);
  }
};

#endif
