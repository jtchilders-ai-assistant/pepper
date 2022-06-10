#include "src/sm.h"

std::vector<double> detail::make_masses()
{
  std::vector<double> masses(LAST_PTCL + 1, 0.0);
  masses[BOTTOM_QUARK] = 4.8;
  masses[TOP_QUARK] = 173.21;
  return masses;
}

std::vector<double> detail::make_widths()
{
  std::vector<double> widths(LAST_PTCL + 1, 0.0);
  // NOTE: This choice has been made for testing purposes, where top quarks
  // appear as external states. Reconsider if this makes sense as a default.
  widths[TOP_QUARK] = 0.0;
  return widths;
}
