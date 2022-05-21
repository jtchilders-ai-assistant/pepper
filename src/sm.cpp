#include "src/sm.h"

std::vector<double> detail::make_masses()
{
  std::vector<double> masses(LAST_PTCL + 1, 0.0);
  masses[TOP_QUARK] = 173.21;
  return masses;
}
