#include "src/sm.h"

#include <iostream>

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

Ptcl_num antiparticle(Ptcl_num p) noexcept
{
  if (p == GLUON)
    return GLUON;
  return -p;
}

bool is_antiparticle(Ptcl_num p) noexcept
{
  if (p == GLUON)
    return true;
  return (p < 0);
}

Ptcl_num particle_from_string(const std::string& s)
{
  Ptcl_num p;
  switch (s[0]) {
  case 'g':
    p = GLUON;
    break;
  case 'd':
    p = DOWN_QUARK;
    break;
  case 'u':
    p = UP_QUARK;
    break;
  case 's':
    p = STRANGE_QUARK;
    break;
  case 'c':
    p = CHARM_QUARK;
    break;
  case 'b':
    p = BOTTOM_QUARK;
    break;
  case 't':
    p = TOP_QUARK;
    break;
  default:
    std::cout << "Error parsing particle '" << s[0] << "'\n";
    abort();
  }
  if (s.size() > 1) {
    switch (s[1]) {
    case '*':
    case 'b':
      p = antiparticle(p);
      break;
    default:
      std::cout << "Error parsing modifier '" << s[1] << "'\n";
      abort();
    }
  }
  return p;
}

std::string string_from_particle(Ptcl_num i)
{
  std::string s;
  switch (std::abs(i)) {
  case GLUON:
    s = "g";
    break;
  case DOWN_QUARK:
    s = "d";
    break;
  case UP_QUARK:
    s = "u";
    break;
  case STRANGE_QUARK:
    s = "s";
    break;
  case CHARM_QUARK:
    s = "c";
    break;
  case BOTTOM_QUARK:
    s = "b";
    break;
  case TOP_QUARK:
    s = "t";
    break;
  default:
    std::cout << "Error parsing particle integer '" << i << "'\n";
    abort();
  }
  if (i < 0) {
    s += "b";
  }
  return s;
}
