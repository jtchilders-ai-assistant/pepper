#ifndef HELICITY_H
#define HELICITY_H

#include "cvec4.h"
#include "vec4.h"
#include <iostream>

// This uses the COLOR_SUMMED_MELIA convention; for the Sherpa convention,
// simply remove the "= 1" and the "= 0". The special value "unset" can be
// used in cases where the caller of a method does not prescribe a certain
// helicity (perhaps because it is chosen randomly or fixed anyway).
enum class Helicity { unset = -1, plus = 1, minus = 0};
Helicity flip_helicity(Helicity);
std::ostream& operator<<(std::ostream& os, Helicity);

CVec4 build_massless_polarisation_vector(const Vec4&, Helicity);
Weyl build_massless_spinor(const Vec4&, Helicity, int particle);
CVec4 build_massive_spinor(const Vec4&, Helicity, int particle);

#endif
