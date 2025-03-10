#include "pepper/helicity_treatment.h"
#include <cassert>

using namespace Pepper;

std::string to_string(Helicity_treatment h)
{
  switch (h) {
  case Helicity_treatment::sampled:
    return "Sampling";
  case Helicity_treatment::summed:
    return "Summing";
  case Helicity_treatment::fixed:
    return "Constant";
  }
  assert(false);
  return "Unknown";
}

