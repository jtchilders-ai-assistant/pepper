#ifndef HELICITY_H
#define HELICITY_H

#include "cvec4.h"
#include "vec4.h"
#include <iostream>

enum class Helicity { random = -1, plus, minus };
Helicity flip_helicity(Helicity);
std::ostream& operator<<(std::ostream& os, Helicity);

CVec4 build_massless_polarisation_vector(const Vec4& p, Helicity);

#endif
