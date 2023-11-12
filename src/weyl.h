// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_WEYL_H
#define PEPPER_WEYL_H

#include "cuda_utilities.h"
#include "helicity.h"
#include "vec4.h"
#include <cassert>

struct Weyl : std::array<C, 2> {

  CUDA_CALLABLE Weyl() {};
  CUDA_CALLABLE Weyl(Helicity h, const Vec4& p);

  CUDA_CALLABLE friend C operator*(const Weyl& a, const Weyl& b)
  {
    assert(a.representation == b.representation);
    return a[0] * b[1] - a[1] * b[0];
  }

  CUDA_CALLABLE void conjugate()
  {
    for (int i {0}; i < 2; ++i)
      (*this)[i] = Complex::conj((*this)[i]);
  }

  Helicity representation {Helicity::unset};
};

#endif
